# Resource-only amendment before formal data or fits

User steering: CPU small tests now, GPU work coordinated later. No GPU/SSH/HPC
execution. Original source954928f preflight used fixture seed999 only:20 updates
took5.3408s, projecting3076s for18x640 training updates before validation/evaluation.
Its original profile, environment and status remain in `evidence/preflight-v1/`.

Before any formal data, checkpoint or test result was generated, reduce fit
examples1024->320, validation256->128, epochs20->10, test512->256. Retain calibration512,
all6arms, all3 paired replicates, every anomaly/benign family, loss, LR, threshold,
primary score and scientific questions. Final100 updates/fit instead of640.

This CPU pilot checks construction and preliminary model behavior. Insufficient
optimization or sample coverage remains a possible explanation for a negative
CATCH result. Original larger profile was never trained; do not describe a
comparison of the two budgets or claim CPU/GPU equivalence. No outcome-guided
method or hyperparameter selection occurred.
