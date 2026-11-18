# Optional GDN v1 execution evidence

The scientific contract is committed at `56ff84fd79991412086cc680ad3e0d0f1748b231`.
The fresh remote package is `results/optional20261118/gdn-v1` in the redesign worktree.

`launch/` contains the original source/data/final-main freeze, six fit submissions,
CPU normal fixture and freeze/submit job receipts, and the durable controller.
Every archived byte is authenticated by `launch/MANIFEST.json` against its remote path.
Freeze SHA: `e74a1274681c24749ba76d5939974f9b5070b909ce2411b50a8de2204e402c5b`.

At submission, the six fits were queued behind the existing HAI/partner work:
GPU0 task IDs 254–256 for B; GPU1 IDs 268–270 for controller. Capacities remain 4/4/2.
This launch evidence makes no training-completion or result claim. The controller
preserves failures and requires all six normal fits and both choices of thresholds
before test input, then all six prediction jobs before label evaluation.

Large checkpoints and prediction arrays remain remote. `completed/` contains the final package originals and independent numerical audit.
`RESULTS_REVIEW.md`, `RESULT_SUMMARY.json` and `SMALL_EVIDENCE_REVIEW.json` give
the descriptive interpretation, complete aggregation and separate arithmetic acceptance.

`normal/` now authenticates all six completed 15,360-update fits, their ten normal
validation points, both checkpoints' thresholds and the unified pre-test freeze.
`NORMAL_REVIEW.json` independently rechecks original hashes, normal selection,
paired input order, 36 calibration identities, 110370 common points and 857/428
complete report counts. It does not use test outcomes. All native fits and outer
jobs completed successfully; the six test prediction jobs then entered the same
existing FIFO queues. No failed GDN attempt or parameter rescue occurred.

The completed raw archive contains 205 source-side SHA-authenticated originals
(7.47MB uncompressed), all 20 original successful jobs and one successful independent
read-only CPU audit. The package receipt SHA is
`83204bf5b4ac51985ce3485c255eed7fc0c267bb41f8bbad29e4f60c76443da6`.
All six fit/threshold identities preceded test inputs; every test prediction job
preceded label evaluation. The controller and its sole SSH observer exited normally.
