# GPU0 managed-queue gap

The last declared GPU0 job, official-score-4021-v1, ended at 2026-11-18 02:36:19.324166 UTC. The normal queue was already complete. At 02:38:43 UTC the GPU0 queue contained only finished jobs, with capacity still four.

A bounded physical-device observation showed 37% utilization and 443 MiB occupied, including CUDA PID1178013 with436 MiB. A read-only process check at02:40:08 UTC found the same-account process working in /hpc2hdd/home/wchen330/super_resolution, outside this CATCH worktree. Its command and project files were not inspected; the process was not signaled or modified. The observed66 OS threads do not mean66 CPU cores.

This interval is therefore a gap in declared CATCH work on GPU0, not a claim of continuous hardware idleness. The eventual endpoint will be the first subsequent declared GPU0 attack job start. Before that attack submission, root requires one aggregate container CPU quota/throttling and GPU memory/utilization sample, without inspecting the unrelated project. S4 and all frozen task identities remain unchanged. Exclusive Slurm cost measurements are separate from this production observation.
