# Read-only review of pausing the 4021 official fits

Decision: retain the current layout and S3 capacity. No SIGSTOP/SIGCONT, queue change, new probe, or recovery supervisor was implemented or executed.

At 20:04:23 UTC on 2026-11-17, score 4021 occupied its own process group 997752 and label 4021 group 997744. Each group contained only its job wrapper, official controller and fit process. The observed `ps` NLWP value was 8, including runtime/CUDA helper threads; the configured PyTorch CPU compute-thread count remained 2; the two tsp parents had separate groups. This is a timestamped membership observation. It does not certify CUDA stop/resume behavior or permit later reuse of these PIDs without rechecking.

The latest complete training log reports were score 3021/4021 = 10,100/4,700 and label 3021/4021 = 5,500/2,600. Against maximum budgets 36,936/30,925, remaining updates were 26,836/32,236 and 25,425/28,325. Early stopping and in-flight progress are not predictions here.

Prepared segment lengths and the existing schedule code imply 5,611 distinct windows per checkpoint across all six required record/split pairs. Offline, R128 and R256 share those forwards. One checkpoint is about 12.99 full normal-validation window lists; at most 24 distinct access best/terminal checkpoints correspond to 311.72 such lists. No attack arrays or performance values were read to obtain these counts.

Ordinary study throughput could increase substantially under one official plus two studies, while aggregate official throughput would fall. The JSON preserves illustrative arithmetic, with validation/I/O and changing co-load exclusions explicit. These are assumptions, not measured completion times. Earlier formal completion does not establish overall benefit if serial official work becomes the final dependency.

Operational complexity also remains: paused wall time would enter existing receipts; a completion watcher can race with S4 admitting another study before restoring S3; reducing S3 cannot retract an admitted worker. The actual two-official-plus-one-access rate is still missing. Wait for the already queued access fits to produce that observation; do not add a probe or further layout machinery.
