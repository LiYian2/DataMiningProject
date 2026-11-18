# Independent GDN acceptance checks

The read-only `gdn_results_audit.py` can execute only after the complete six-fit
package and all prediction/wrapper barriers pass. It runs under a direct CPU
`job.py` child with two threads. It authenticates inputs and its own committed
source, then reads saved arrays; it never loads a model checkpoint or predicts.

It independently recomputes every one of the144 point rows with sklearn AP,
strict-threshold integer decisions, F1/FPR, and false-episode burden. It checks
GDN native availability, the same target support for CATCH, independently generated
R128/R256 report schedules, new-point maxima and trailing64 target vectors.
TIME is checked against mean saved energy. ROBUST is checked against the saved
normal median/IQR and four-point causal averaging wherever the necessary earlier
residuals remain in the saved arrays (all but the first three common-support rows
per segment); target maximum is checked everywhere.

All36 independent normal point q99 calibrations and360 complete-report quantiles
are recomputed from their own saved normal scores. No thresholds are changed.
Floating checks predeclare `atol=1e-12, rtol=1e-10`; integer decisions and clock
identities must agree exactly. This is not called bitwise model equivalence.
The audit must use a fresh output directory, preserve failures, and report its
maximum arithmetic discrepancies and original artifact hashes.

`review_small.py <completed-raw-directory>` separately uses only the Python
standard library to verify transferred raw SHA values, all20 original jobs,
training-budget/selection/order identities, all36 threshold identities, stage
chronology, all52/13 event denominators and paired AP mean/sample-SD arithmetic.
Neither check adds a fit, score variant, tuning choice, inference or test subset.
