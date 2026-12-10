#!/usr/bin/env python3
"""
launch_asyn_aa.py -- multi-GPU launcher for alpha-synuclein all-atom replicas.

One replica per GPU (GROMACS single-GPU offload is near-optimal at this
system size; replicas-per-GPU beats multi-GPU-per-replica for ensemble
generation). Maintains a queue: each free GPU picks up the next replica;
each replica runs with CUDA_VISIBLE_DEVICES pinned to its GPU.

Failure policy (the zgpu01 lesson): a failed replica is retried in place
up to --retries times -- the runner resumes from its last checkpoint, so
a retry costs at most one chunk. Replicas that still fail are listed at
the end and the launcher exits nonzero, so a surrounding shell loop can
stop instead of marching through 30 broken runs.

Usage:
  python3 launch_asyn_aa.py --replicas 8 --gpus 0,1,2,3
  python3 launch_asyn_aa.py --replicas 1-12 --gpus 0,1 --us 2.5 --maxh 23.5
  python3 launch_asyn_aa.py --replicas 4 --gpus 0 --setup-only
  python3 launch_asyn_aa.py --replicas 1-8 --gpus 0,1 --claim-queue \
      --claim-dir /share/runs/.claims-J1562xx   # multi-node work stealing
"""
import argparse, datetime, json, os, subprocess, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))


def logline(msg):
    print(f'[{datetime.datetime.now():%Y-%m-%d %H:%M:%S}] {msg}', flush=True)


def parse_replicas(spec):
    if '-' in spec:
        a, b = spec.split('-')
        return list(range(int(a), int(b) + 1))
    return list(range(1, int(spec) + 1))


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--replicas', required=True, help='N (=> 1..N) or A-B')
    ap.add_argument('--gpus', required=True, help='comma list, e.g. 0,1,2,3')
    ap.add_argument('--us', type=float, default=2.5)
    ap.add_argument('--frame-ps', type=float, default=1000.0)
    ap.add_argument('--salt-M', type=float, default=0.15)
    ap.add_argument('--ff-dir', default=os.path.join(HERE, 'a99SBdisp.ff'))
    ap.add_argument('--maxh', type=float, default=23.5)
    ap.add_argument('--ntomp', type=int, default=8)
    ap.add_argument('--retries', type=int, default=2)
    ap.add_argument('--poll-s', type=int, default=60)
    ap.add_argument('--setup-only', action='store_true',
                    help='only build systems, do not run production')
    ap.add_argument('--cpu', action='store_true',
                    help='pass --cpu to run_asyn_aa.py (CPU-only nodes or '
                         'builds without GPU offload)')
    ap.add_argument('--gpu-update', action='store_true',
                    help='pass --gpu-update to run_asyn_aa.py')
    ap.add_argument('--bonded', choices=['auto', 'gpu', 'cpu'], default='auto',
                    help='bonded offload passed to run_asyn_aa.py '
                         '(default auto: -bonded gpu fatals on OpenCL/SYCL '
                         'builds and can lose throughput for small solutes)')
    ap.add_argument('--claim-queue', action='store_true',
                    help='multi-node: claim replicas via atomic mkdir on the '
                         'shared filesystem instead of static per-node blocks '
                         '(nodes rebalance automatically; a dead node loses '
                         'only what it claimed, and the next job re-claims '
                         'and resumes from prod.cpt)')
    ap.add_argument('--claim-dir', default=None,
                    help='shared, JOB-SCOPED claims directory for '
                         '--claim-queue (e.g. runs/.claims-<PBS_JOBID>)')
    ap.add_argument('--log-file', default=os.path.join(HERE, 'launcher.log'),
                    help='launcher log path; job-scope it on multi-node jobs '
                         'so concurrent jobs do not interleave one file')
    ap.add_argument('--node-index', type=int, default=0,
                    help='index of this node within a multi-node job '
                         '(the pbs script passes PBS_NODENUM via pbsdsh)')
    ap.add_argument('--node-count', type=int, default=1,
                    help='number of nodes in the job; the replica list is '
                         'split into contiguous blocks, one per node')
    ap.add_argument('--dry-run', action='store_true')
    args = ap.parse_args()

    replicas = parse_replicas(args.replicas)
    # dedupe + drop empties: '0,1,1' or a trailing comma would otherwise put
    # two replicas on one GPU silently, or hand mdrun an empty
    # CUDA_VISIBLE_DEVICES (which makes it see and pick ALL node GPUs)
    gpus = [g for g in dict.fromkeys(s.strip() for s in args.gpus.split(',')) if g]
    if not gpus:
        sys.exit('[launch] --gpus must list at least one device, e.g. 0,1,2,3')

    logf = open(args.log_file, 'a', buffering=1)

    # Truncated copies (e.g. an interrupted scp leaving a 0-byte script)
    # make Python exit 0 with no output -- indistinguishable from success
    # downstream. Refuse to fly with empty/missing scripts.
    for script in ('setup_asyn_aa.py', 'run_asyn_aa.py', 'build_start.py'):
        p = os.path.join(HERE, script)
        if not os.path.isfile(p) or os.path.getsize(p) == 0:
            sys.exit(f'[launch] {p} is missing or EMPTY (truncated copy?) '
                     f'-- re-copy it and verify with md5sum')

    def log(msg):
        logline(msg); logf.write(f'[{datetime.datetime.now():%H:%M:%S}] {msg}\n')

    if args.claim_queue:
        # Work-stealing across the job's nodes: each launcher claims
        # replicas by atomic mkdir on the shared filesystem (the same
        # primitive the per-host lock relies on). Replaces the static
        # contiguous-block split. The claims dir MUST be job-scoped: two
        # concurrent jobs sharing one would steal each other's replicas
        # (the same shared-path hazard .pbsdsh_task_env had).
        if not args.claim_dir:
            sys.exit('[launch] --claim-queue needs --claim-dir (job-scoped, '
                     'on the shared filesystem, wiped by the job head before '
                     'pbsdsh fan-out)')
        os.makedirs(args.claim_dir, exist_ok=True)
        claimed = []
        for r in replicas:
            try:
                os.makedirs(os.path.join(args.claim_dir, f'rep{r:02d}'))
            except FileExistsError:
                continue
            claimed.append(r)
        replicas = claimed
        log(f'claim queue: claimed replicas {replicas} (from {args.claim_dir})')
    elif args.node_count > 1:
        if not 0 <= args.node_index < args.node_count:
            sys.exit(f'[launch] --node-index {args.node_index} out of range '
                     f'for --node-count {args.node_count}')
        base, rem = divmod(len(replicas), args.node_count)
        lo = args.node_index * base + min(args.node_index, rem)
        hi = lo + base + (1 if args.node_index < rem else 0)
        replicas = replicas[lo:hi]
        log(f'node {args.node_index}/{args.node_count}: replicas {replicas}')
    if not replicas:
        log('nothing to do on this node')
        return

    # ---- setup phase (sequential; fast, CPU-bound) -------------------------
    # Campaign-parameter policy. The original gate skipped setup whenever the
    # ions stage was done, so --us/--frame-ps/--salt-M changes were silently
    # ignored. The naive opposite (re-run setup whenever values differ) is
    # WORSE in the most common mistake: resubmitting a run job without
    # US=2.5 -- the PBS default US=1.0 would rewrite the target DOWN, and
    # every replica already past 1 us would be declared done. So:
    #   * no setup yet                -> set up (normal)
    #   * requested us > stored       -> extension: re-run setup, then the
    #                                    runner re-grompps prod.tpr and
    #                                    resumes from prod.cpt
    #   * requested us < stored       -> REFUSE loudly (a shorter target
    #                                    would silently truncate the campaign)
    #   * frame_ps / salt_M changed   -> REFUSE loudly (they change the
    #                                    science, not just the length)
    for r in replicas:
        marker = os.path.join(HERE, 'runs', f'rep{r:02d}', 'state.json')
        need = True
        if os.path.isfile(marker):
            try:
                st = json.load(open(marker))
            except json.JSONDecodeError:
                # truncated state (kill on the shared FS mid-write) used to
                # abort the launcher for ALL replicas with a raw traceback.
                # Quarantine it; setup rebuilds every stage idempotently.
                os.replace(marker, marker + '.corrupt')
                log(f'state.json corrupt for replica {r} -- quarantined as '
                    f'{marker}.corrupt; setup rebuilds from scratch')
                st = {}
            if st.get('ions'):
                stored_us = st.get('prod_us')
                if stored_us is None:
                    need = True       # pre-gate state.json: refresh it once
                elif args.us > stored_us:
                    log(f'setup replica {r}: campaign extension requested '
                        f'({stored_us} -> {args.us} us) -- re-running setup; '
                        f'prod.tpr is then re-grompp\'d and prod.cpt resumes')
                    need = True
                elif args.us != stored_us:
                    sys.exit(f'[launch] replica {r} targets {stored_us} us but '
                             f'this job passes --us {args.us}. Taking the '
                             f'shorter value would declare every replica past '
                             f'it done -- pass US={stored_us} to continue the '
                             f'campaign as-is, or a larger value to extend it')
                else:
                    need = False      # identical campaign: nothing to do
                for key, label in (('frame_ps', 'frame stride'),
                                   ('salt_M', 'salt concentration')):
                    stored = st.get(key)
                    if stored is not None and stored != getattr(args, key):
                        sys.exit(f'[launch] replica {r} was built with '
                                 f'{label}={stored} but this job passes '
                                 f'{getattr(args, key)} -- a mid-campaign '
                                 f'{label} change would leave one trajectory '
                                 f'internally inconsistent; keep the stored '
                                 f'value, or rebuild the replica from scratch '
                                 f'if you really mean it')
        if need:
            log(f'setup replica {r}')
            rc = subprocess.call(
                [sys.executable, '-u', os.path.join(HERE, 'setup_asyn_aa.py'),
                 '--replica', str(r), '--us', str(args.us),
                 '--frame-ps', str(args.frame_ps), '--salt-M', str(args.salt_M),
                 '--ff-dir', args.ff_dir]
                + (['--dry-run'] if args.dry_run else []))
            if rc != 0:
                sys.exit(f'[launch] setup failed for replica {r} -- fix before '
                         f'running anything (stopping, as requested by || logic)')
        else:
            log(f'setup replica {r}: already done')
    if args.setup_only:
        log('setup-only: done')
        return

    # ---- production queue ---------------------------------------------------
    pending = [{'replica': r, 'attempts': 0} for r in replicas]
    running = {}   # gpu -> (proc, item)
    failed, done = [], []

    def launch(gpu, item):
        env = os.environ.copy()
        env['CUDA_VISIBLE_DEVICES'] = gpu
        # pin-offset = slot * ntomp: each GPU slot gets a disjoint contiguous
        # core block, so co-scheduled replicas never pin the same cores (the
        # default pinoffset 0 made every replica on the node overlap --
        # measured: identical affinity masks, SMT/NUMA contention).
        # slot (not replica number) keeps the mapping compacted when fewer
        # replicas run than there are GPUs.
        slot = gpus.index(gpu)
        cmd = [sys.executable, '-u', os.path.join(HERE, 'run_asyn_aa.py'),
               '--replica', str(item['replica']),
               '--maxh', str(args.maxh), '--ntomp', str(args.ntomp),
               '--pin-offset', str(slot * args.ntomp),
               '--bonded', args.bonded]
        if args.cpu:
            cmd.append('--cpu')
        if args.gpu_update:
            cmd.append('--gpu-update')
        if args.dry_run:
            cmd.append('--dry-run')
        item['attempts'] += 1
        p = subprocess.Popen(cmd, env=env)
        log(f'GPU {gpu} <- replica {item["replica"]} '
            f'(attempt {item["attempts"]})')
        return p

    while pending or running:
        for gpu in gpus:
            if gpu in running:
                p, item = running[gpu]
                rc = p.poll()
                if rc is None:
                    continue
                del running[gpu]
                # rc==0 alone is not proof of completion (a truncated
                # script exits 0 silently): require the prod.done sentinel.
                sentinel = os.path.join(HERE, 'runs',
                                        f'rep{item["replica"]:02d}',
                                        'prod.done')
                really_done = (rc == 0 and
                               (args.dry_run or os.path.isfile(sentinel)))
                if really_done:
                    done.append(item['replica'])
                    log(f'replica {item["replica"]} DONE '
                        f'({len(done)}/{len(replicas)})')
                elif item['attempts'] <= args.retries:
                    why = ('exited 0 but prod.done MISSING -- suspicious'
                           if rc == 0 else f'exited {rc}')
                    log(f'replica {item["replica"]} {why} -- '
                        f'requeuing (resume from checkpoint)')
                    pending.append(item)
                else:
                    failed.append(item['replica'])
                    log(f'replica {item["replica"]} FAILED after '
                        f'{item["attempts"]} attempts')
            if pending and gpu not in running:
                item = pending.pop(0)
                running[gpu] = (launch(gpu, item), item)
        time.sleep(args.poll_s)

    log(f'finished: {len(done)} done, failed={failed}')
    if failed:
        sys.exit(f'[launch] FAILED replicas: {failed} -- inspect their run.log; '
                 f'relaunch to retry')


if __name__ == '__main__':
    main()
