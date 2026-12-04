# Runbook: many GPU workers serving one experiment, and keeping the cluster connection alive

How experiment B ran its episodes on up to 6 GPUs at once, with the method's loop on the Mac.

> **Status (2026-12-03).** ORCD is no longer used (user decision 2026-11-30); the watchdog's launchd job was
> removed the same day. Do **not** submit to ORCD or bath, and do not reinstall the watchdog, without the
> user's explicit OK. bath runs are billed (shared team budget; `ssh bath 'slurm budget'`). Ask before any paid run.

Code: `multibench/mb/evolve/` — `worker.py`, `worker.sbatch`, `race.sh`, `remote.py` (Mailbox), `driver.py`,
`broker.py`. Watchdog: `~/evo_b_runs/watchdog.sh`.

## 1. Architecture

```
Mac (method loop, Claude Code / Opus)          private git repo ("mailbox")           cluster (slurm)
  writes play_requests/<key>/ ── git push ──▶   requests, results, heartbeats   ◀── git pull/push ── worker1..6
  reads  play_results/<key>/  ◀── git pull ──                                         (1 GPU, 1 vLLM, broker)
```

- **Why a mailbox, not ssh.** The cluster only makes *outbound* git connections. Nobody has to stay logged in;
  the workers keep going if the Mac sleeps or the ssh link drops. The Mac only pushes requests and pulls results.
- **Key** = `<run>/<task>/<step>`. A request is `play_requests/<key>/harness.py` + `request.json`
  (`cell`, `split`, `instances` or `n`, `visible_only`). A result is `play_results/<key>/visible/...` (what the
  method may read) + `private.json` (scores for our reports only; the method never reads it).
- **Worker** = one slurm job holding one GPU: it starts a vLLM server (Qwen/Qwen3.5-9B), then loops: pull
  mailbox → claim a request → play its episodes with `broker.py` (`--parallel 8` episodes at once on that
  server) → push the result → heartbeat.
- **Six workers** = six slots (`SLOT=1..6`), each its own job, mailbox clone (`~/mailbox_w$SLOT`) and run dir.
  They all read the same request queue.

## 2. Why several workers never collide

- **Claim = atomic `mkdir`** of `<work>/claim` on the shared filesystem, then the job id is written into it.
  A claim whose owner is no longer RUNNING (`squeue`) is stale and may be taken over. A preempted job is
  requeued *with the same id* but is PENDING, so it counts as dead and another worker takes over.
- **Assist.** An idle worker plays the still-unclaimed *episodes* of another worker's request on its own server
  (`broker run --assist`); the owner waits for them, summarizes and publishes. Scores do not depend on who
  played an episode.
- **Check real load, not log lines** (lesson 2026-11-27): one worker once claimed all 20 episodes at once, so one
  GPU was at 100% and the others idle while the logs said "assist done". Look at each vLLM log's running
  requests / `nvidia-smi`, not at the worker's own summary.

## 3. Starting the workers

On the cluster, per slot:

```bash
source ~/.mb_site.sh                                   # site settings (paths, MB_EXCLUDE); no secrets in this note
source ~/code/multibench/mb/evolve/race.sh
SLOT=1 MAILBOX=~/mailbox_w1 RUNS=~/results/mb/play \
  race_submit mb_worker1 "--requeue -c 16 --mem=96G -t 05:59:00 --export=ALL" \
  ~/code/multibench/mb/evolve/worker.sbatch
```

What `worker.sbatch` does:

1. **Race for any free GPU type.** ORCD rewrites an untyped GPU request to L40S, so `race_submit` submits one
   copy per GPU type (`h200 h100 a100 l40s rtx_a6000`; B200 excluded: flashinfer JIT fails there) under one job
   name. The first copy to start wins `race_claim` and cancels its pending siblings; a later starter exits.
2. **Start vLLM first** (it takes minutes) on a random port, `--max-model-len 65536 --gpu-memory-utilization 0.90
   --max-num-seqs 128 --enable-prefix-caching`, thinking disabled. Health-check `/health` for up to 20 min.
3. **Submit its own successor** with `--dependency=afterany:$SLURM_JOB_ID`, so when this job reaches its time
   limit (5 h 59 m; it stops taking work after 5 h 30 m) the next copy is already queued: continuous service
   without a person resubmitting.
4. Serve the mailbox until the deadline, then kill the server.
5. `--requeue`: if preempted, slurm reruns it with the same id; finished episodes are kept on disk and skipped
   (every job that can be preempted must resume this way: write results incrementally, skip finished ones).

**Stop everything:** `touch ~/mailbox_STOP` (new copies exit at start; a finishing worker cancels its successor),
then `scancel` the remaining job ids. List the jobs and ask the user before any bulk cancel.

## 4. Watchdog (Mac, every 10 min via launchd) — removed 2026-11-30, kept here as reference

`~/evo_b_runs/watchdog.sh`:

1. Relaunches a dead Mac-side loop listed in `watch.tsv` (at most 3 times per run per day, then alerts).
   Mac loops run under `nohup caffeinate -i` so the Mac does not sleep.
2. Reports new Tracebacks in run logs.
3. Cluster side, **only through the existing ssh master connection** (`ssh -O check engaging`; every call uses
   `-o BatchMode=yes`, so it never opens a new login or a Duo prompt):
   - `squeue`; resubmits a missing driver or `mb_workerN`;
   - a failed `squeue` (controller down) is **not** an empty queue: submit nothing that round;
   - home file-count quota (ORCD: 1 M files; when full, workers hang silently): alert at 900 k;
   - jobs that ended abnormally in the last 15 min.
4. Mailbox heartbeats: alerts if a worker's heartbeat is older than 30 min.
5. Writes `STATUS.md` (each run's current step, GPUs in use).

## 5. Staying connected to the server

**ssh master connection** (`~/.ssh/config`):

```
Host engaging
    ServerAliveInterval 60      # keepalive every 60 s
    ServerAliveCountMax 10      # tolerate 10 missed keepalives before dropping
    TCPKeepAlive yes
    ControlMaster auto          # first login becomes the master
    ControlPath ~/.ssh/cm-%r@%h:%p
    ControlPersist yes          # master stays open in the background indefinitely
```

- **Duo cannot be automated.** The user logs in once by hand (`ssh engaging`, approve Duo). Every later
  `ssh engaging ...` reuses that master socket with no prompt.
- **Check before use:** `ssh -O check engaging` → "Master running". If not, ask the user to log in again;
  never loop on new logins (each one is a Duo push).
- Scripts always pass `-o BatchMode=yes -o ConnectTimeout=20` so a dead master fails fast instead of hanging.
- The master dies when the Mac sleeps long enough, changes network, or reboots. Long Mac-side jobs:
  `caffeinate -i`.
- **The mailbox design is what really keeps work going**: workers need no ssh at all. ssh is only for monitoring
  and resubmitting.
- **bath** (`ssh bath`) accepts public keys only (no Duo); the same keepalive settings apply. Keys are managed by
  the cluster admin panel; if keys are refused, the admin must re-add them.

## 6. Pitfalls seen

| Problem | Fix |
|---|---|
| B200 jobs all failed (flashinfer JIT on sm_100a) | B200 removed from `GPU_TYPES` |
| A GPU node fails to start CUDA | add it to `MB_EXCLUDE` in `~/.mb_site.sh` |
| `.git/index.lock` left by a killed worker | `worker.sbatch` removes it at start (each slot has its own clone) |
| Preempted job requeued with the same id overwrote results | resume logic: incremental writes, skip finished episodes |
| Home file-count quota full → silent hang | watchdog alert; clean old runs; back up to bath first |
| One worker took all episodes, others idle | assist mode; verify per-GPU load in vLLM logs |
| Timeouts under heavy load | wall-clock timeout = infrastructure → rerun; token runaway (reply fills 8192) = agent failure, score 0 |
