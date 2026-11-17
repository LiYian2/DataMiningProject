# Normal prediction acceptance, Slurm 13989730

Passed on NVIDIA A40 (`gpu3-9`), source `5fc66be82fa318928057950e74f6cf7777854b32`.
The existing L256/B/frequency seed 9001 pilot best checkpoint was used once per
unique window with eight draws. Only train1/train2 validation was scored.

The run covered 54,113 and 56,273 offline points (422 and 439 unique windows).
R256/offline matched exactly on shared point support for all six saved components,
availability and timestamps. TIME/FREQ/JOINT were finite; complete/tail support,
residual decomposition and all stored float64 score/rank reductions passed.
Evaluator arithmetic used constant positive infinity and synthetic all-normal
markers: no empirical quantiles, calibration selections, attack arrays or label
files were used. No additional model or inference matrix was run.

Maximum allocated GPU memory was 162,227,712 bytes; reserved 247,463,936 bytes.
Process peak RSS was 1,330,916 KiB. The durable job took 7.19s; acceptance took 4.20s.
Slurm completed with exit 0:0. All 11 remote output SHA values were rechecked after
completion; bulk prediction arrays remain remote.

Stored JOINT uses float32(TIME + float32(0.05)*FREQ). Secondary calibration and
evaluation both recompute float64(TIME)+0.05*float64(FREQ). The measured maximum
absolute storage/recomputation difference was 5.43594e-6 on train1 and 4.76837e-7 on
train2. This rounding audit did not alter the main TIME source or any threshold.
