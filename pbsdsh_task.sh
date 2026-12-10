#!/usr/bin/env bash
# Per-node task for multi-node jobs, spawned by pbsdsh from
# submit_asyn_aa.pbs.
#
# Two hard-won facts about pbsdsh/TM on this site:
#   1. Tasks inherit ONLY the qsub -v job environment -- variables the job
#      script computes and exports at runtime (CONDA_BASE, NODES, NTOMP...)
#      do NOT cross over. Hence .pbsdsh_task_env, written by the job head
#      next to this script and sourced below.
#   2. pbsdsh exits 0 even when every task failed, so the head node counts
#      .task_<N>.ok sentinels instead of trusting the exit code.
# Also: pbsdsh's stdout relay is lossy on some PBS Pro builds, so
# everything is logged per node to pbsdsh_node<N>.log.
TASK_DIR="${0%/*}"
set -euo pipefail
# Job-scoped env file: concurrent jobs each write their own (a job-A task
# used to source job-B's REPLICAS from the single shared path). TM tasks see
# PBS_JOBID, so reader and writer agree on the tag without another channel.
JOB_TAG="${PBS_JOBID:-}"       # unset when the task script is run by hand
JOB_TAG="${JOB_TAG%%.*}"       # strip the server suffix: 1234.server -> 1234
JOB_TAG="${JOB_TAG:-manual}"
ENV_FILE="$TASK_DIR/.pbsdsh_task_env.$JOB_TAG"
if [ ! -s "$ENV_FILE" ]; then
    # the old fixed-name file is never read: it may belong to another job
    echo "[task] FATAL: $ENV_FILE missing or empty -- the job head node did" \
         "not write it (job tag mismatch? started outside PBS?)" >&2
    exit 5
fi
source "$ENV_FILE"
# The sourced file also carries JOB_TAG -- but THIS task's PBS_JOBID is
# authoritative (the file was chosen BY that tag). A mismatch means the env
# file belongs to another job: the task would silently adopt the other
# job's hostlocks, logs and sentinels (reproduced 2026-12-10).
TASK_TAG="${PBS_JOBID:-}"
TASK_TAG="${TASK_TAG%%.*}"
TASK_TAG="${TASK_TAG:-manual}"
if [ "$TASK_TAG" != "$JOB_TAG" ]; then
    echo "[task] FATAL: env file is for job '$JOB_TAG' but this task is " \
         "job '$TASK_TAG' -- stale or foreign .pbsdsh_task_env file" >&2
    exit 5
fi

# Chunk-packing guard: if the scheduler ever places several chunks of this
# job on ONE host (place=scatter should prevent it), every chunk spawns a
# task here -- with the SAME PBS_NODENUM (host ordinal on this site).
# Only the first task on each physical host may proceed; duplicates exit.
# Without this, concurrent setups raced and tripled a topol.top (2026-10-20).
# Job-scoped: another job's task on this host is NOT a duplicate (it used to
# be, because the lock path carried no job tag).
HOST_LOCK="$REPO/.hostlock-${JOB_TAG}-$(hostname)"
if ! mkdir "$HOST_LOCK" 2>/dev/null; then
    echo "[task] duplicate task on $(hostname) (hostlock held) -- exiting"
    exit 0
fi
exec > "$TASK_DIR/pbsdsh_node${PBS_NODENUM:-x}.${JOB_TAG}.log" 2>&1

# TM strips the environment: replay the head node's binary AND library
# paths. Without LD_LIBRARY_PATH the gmx binary exists but exits 127
# (dynamic loader cannot find its shared libraries).
[ -n "${PATH_SAVE:-}" ] && export PATH="${PATH_SAVE}:$PATH"
[ -n "${LD_LIBRARY_PATH_SAVE:-}" ] && \
    export LD_LIBRARY_PATH="${LD_LIBRARY_PATH_SAVE}${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

source "${CONDA_BASE}/etc/profile.d/conda.sh"
conda activate "$ENV_PREFIX"
# gmx MUST resolve inside this task. TM hands us a scrubbed environment, so
# the module system may not work here; the authoritative fallback is the
# install bin the head node resolved at submit time (GMX_BIN). And we
# HARD-FAIL loudly if gmx is still missing -- a silent `|| true` here cost
# us a full 4-node job to a bare-'gmx' FileNotFoundError (job 1562xx).
source /etc/profile.d/modules.sh 2>/dev/null || true
module load "$GMX_MODULE" 2>/dev/null || true
if ! command -v gmx >/dev/null 2>&1 && [ -n "${GMX_BIN:-}" ]; then
    export PATH="${GMX_BIN}:$PATH"
fi
command -v gmx >/dev/null 2>&1 || {
    echo "[task] FATAL: gmx not found (GMX_MODULE=$GMX_MODULE, " >&2
    echo "       GMX_BIN=${GMX_BIN:-unset}, PATH=$PATH)" >&2
    exit 3; }
echo "[task] gmx resolved: $(command -v gmx)"
gmx --version 2>&1 | grep -m1 -i 'gromacs version' || true
cd "$REPO"

# '|| true' inside the substitution is load-bearing: under pipefail a bare
# 'grep -c' that counts zero fails the assignment and set -e exits silently.
GPUS=$(nvidia-smi -L 2>/dev/null | grep -c "^GPU" || true)
GPUS="${GPUS:-0}"
[ "$GPUS" -lt 1 ] && GPUS=1
# Which GPUs may this job use, in priority order:
#   1. CUDA_VISIBLE_DEVICES, when the scheduler's hook/cgroup set it: it
#      lists exactly the allocated devices;
#   2. GPUS_PER_NODE from the qsub -v knobs (first N devices);
#   3. every GPU on the node.
# nvidia-smi lists ALL node GPUs, which silently mapped replicas onto GPUs
# the job does not own when a node has more GPUs than the allocation.
if [ -n "${CUDA_VISIBLE_DEVICES:-}" ]; then
    GPU_LIST="$CUDA_VISIBLE_DEVICES"
    GPU_SRC="CUDA_VISIBLE_DEVICES (set by the scheduler)"
else
    if [ "${GPUS_PER_NODE:-0}" -gt 0 ] 2>/dev/null && [ "$GPUS_PER_NODE" -lt "$GPUS" ]; then
        GPUS="$GPUS_PER_NODE"
    fi
    GPU_LIST=$(seq -s, 0 $((GPUS - 1)))
    GPU_SRC="nvidia-smi (every GPU on the node)"
fi
echo "== GPUs for this job: $GPU_LIST   [source: $GPU_SRC] =="

# Node ordinal: PBS_NODENUM is 0-based and contiguous on this site, but some
# sites number vnodes 1..N or non-contiguously -- then --node-index N was out
# of range and this node ran NOTHING (the head node's sentinel count then
# failed the whole job, loudly but wastefully). Fall back to this host's
# position in the sorted unique nodefile; exit loud if both routes fail.
NODE_INDEX="${PBS_NODENUM:-}"
case "$NODE_INDEX" in ''|*[!0-9]*) NODE_INDEX='' ;; esac
if [ -z "$NODE_INDEX" ] || [ "$NODE_INDEX" -ge "${NODES:-1}" ]; then
    NODE_INDEX=''
    if [ -n "${PBS_NODEFILE:-}" ]; then
        # '|| true' is load-bearing: grep exits 1 when this host is not in
        # the nodefile, and pipefail + set -e would kill the task on the
        # assignment below with NO message, before the FATAL check.
        NODE_INDEX=$(sort -u "$PBS_NODEFILE" \
            | grep -nxF -e "$(hostname)" -e "$(hostname -s)" \
            | head -1 | cut -d: -f1 || true)
        [ -n "$NODE_INDEX" ] && NODE_INDEX=$((NODE_INDEX - 1))
    fi
fi
if [ -z "$NODE_INDEX" ]; then
    if [ "${CLAIM_QUEUE:-0}" = "1" ]; then
        NODE_INDEX="x"   # claim queue needs no ordinal: log/sentinel name only
    else
        echo "[task] FATAL: cannot determine this node's index " \
             "(PBS_NODENUM=${PBS_NODENUM:-unset}, no nodefile match)" >&2
        exit 4
    fi
fi

echo "== node $(hostname)  index ${NODE_INDEX}/${NODES}  gpus ${GPU_LIST} =="

# Launcher args shared by setup and run: job-scoped log file and claims dir
# (concurrent jobs must not interleave logs or steal each other's claims).
# --node-index is numeric-only: in claim-queue mode a non-numeric index ('x')
# is fine for log/sentinel names but argparse would reject it.
LARGS=(--log-file "$REPO/launcher_${JOB_TAG}_node${NODE_INDEX}.log"
       --claim-dir "$REPO/.claims-$JOB_TAG")
case "$NODE_INDEX" in
    ''|*[!0-9]*) ;;
    *) LARGS+=(--node-index "$NODE_INDEX" --node-count "$NODES") ;;
esac
[ "${CLAIM_QUEUE:-0}" = "1" ] && LARGS+=(--claim-queue)

case "$PHASE" in
    setup)  python3 launch_asyn_aa.py --replicas "$REPLICAS" --gpus "$GPU_LIST" \
                --us "$US" --setup-only --ff-dir "$FF_DIR" "${LARGS[@]}" ;;
    run)    python3 launch_asyn_aa.py --replicas "$REPLICAS" --gpus "$GPU_LIST" \
                --us "$US" --maxh "$MAXH" --ntomp "$NTOMP" \
                --retries "$RETRIES" --ff-dir "$FF_DIR" "${LARGS[@]}" ;;
    *)      echo "unknown PHASE=$PHASE" >&2; exit 2 ;;
esac

touch "$TASK_DIR/.task_${JOB_TAG}_${NODE_INDEX}.ok"
