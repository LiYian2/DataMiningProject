# November 18 redesign execution

Authorized target: `ssh docker-16c2a40`; allocated container has 16 CPU cores and
two NVIDIA A40 48 GiB devices. Formal experiments use this container's tsp
queues. The user additionally authorized Slurm debug jobs submitted through
the hpc2 login node for testing when these GPUs are busy. Both hosts share
the worktree and uv environment. Never run training on a login node.

Remote isolated checkout:
`/hpc2hdd/home/wchen330/jhspoolers/DataMiningProject-redesign-20261118`, branch
`codex/catch-redesign-20261118`. Its canonical storage path is under
`/hpc2ssd/JH_DATA/spooler/wchen330`. The original checkout and its `main` remain
unchanged. The local implementation worktree is managed by the desktop app;
the remote worktree uses Git directly because that tool manages only this host.

The remote worktree uses the repository uv environment at
`../DataMiningProject/.venv`, synchronized against `uv.lock`. Python 3.13.16,
torch 2.13.0+cu126, driver 570.195.03. Both devices are independently addressed
through `CUDA_VISIBLE_DEVICES`, and each process uses logical CUDA device 0.

Dedicated tsp sockets (unrelated queues are not changed):

* `/tmp/catch-redesign-20261118-cpu.sock`: 2 slots.
* `/tmp/catch-redesign-20261118-gpu0.sock`: 4 admission slots for the remaining formal access workload.
* `/tmp/catch-redesign-20261118-gpu1.sock`: 4 admission slots for the remaining formal access workload.

Every compute command runs through `python -m experiments.redesign20261118.job`,
which saves command, commit, device, thread count, timestamps, exit code and logs
under `results/redesign20261118/jobs/`. GPU concurrency is adjusted only after
measured normal-only memory and throughput checks. The existing synthetic idle
load monitors automatically stop their workers when another CUDA process starts.
Each worker has two configured CPU threads. Reducing tsp capacity does not
interrupt existing workers. An initial S4 trial was slower for access than the
then-current one-official/two-study S3 mix, so admission returned toS3. Once two
official fits occupied each card, a fresh natural-access observation gave a
different comparison: two-official/two-access S4 had71.8%/74.6% higher aggregate
study throughput than two-official/one-access S3, with11.9%/10.5% lower aggregate
official throughput. S4 is selected for the substantial remaining access work;
this does not establish a shorter whole-package makespan. The eight-interval
S3 evidence, historical S4 samples and decision are in
`evidence/throughput-s3-formal-v1/access/`.

The respective passive CPU samples used6.343 and8.345 of16 cores with no added
quota throttling. Memory samples came from different epoch/checkpoint states,
so their differences are not attributed to concurrency. Eight GPU workers have
16 configured threads; any overlapping CPU jobs require observed CPU headroom,
not an assumption that configured threads equal active cores. Reassess actual
throughput, quota throttling and memory as the mix changes. Keep published and
study training budgets unchanged, and preserve every existing process.

The acquisition downloader pins official HAI revision
`2a814cebc9a66b06c9e5cd545e2d72e65d383737` and verifies SHA256 and size from its
LFS pointers. The historical official CATCH dataset archive is copied from the
course account, expected SHA256
`e9b55f70c6c196a6464627a8daad1f6d2ed15e5da4c8fb8c98c53752ba59f232`.
Its SWAT.csv identity is expected to be
`a8bad2c5f770dbd04e7ad44f58f565caf1c4fe1a68ab62d2d8625adb4d4cdceb`.

Official SWaT runs retain each published profile. Fit and test evaluation are
separate stages; all six selected checkpoints are frozen before test prediction.
An unchanged numerical attempt is recorded first. Only a nonfinite forward or
validation triggers the predeclared algebraically equivalent `[a,-a]` mask
repair in `experiments/swat/stable_mask.py`; its failed directory is retained.
Other failures require diagnosis. No new SWaT normal-calibration claim is made.

The main scope is the 36-fit first-priority package. Predeclared follow-ups are
the nine-fit physical-prior block, fixed-checkpoint FREQ/JOINT sensitivity,
weak/local synthetic phase perturbations and E-only Isolation Forest. These
follow the complete main package. No third-priority new research block is added.
Pilot costs and any historical synthetic recovery fits are counted separately.

The historical synthetic model transfer was explicitly authorized by the user
after automatic review initially rejected it. Verified replay is preferred over
retraining. The original synthetic protocol stays distinct from the new HAI
protocol. Another human team member's independent replay remains a human
deliverable; automated cross-checks do not claim to satisfy it.
