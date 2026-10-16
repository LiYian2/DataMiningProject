# One-record normal confirmation — frozen before fetching train3 values

Following local-prior development on normal train2, freeze the currently saved
conditional-pilot-2021 and local-prior-2021 models, feature lists, scalers,
fit-only selections, calibration scores and thresholds. No train3 fitting,
feature selection, threshold recalibration or lag/hyperparameter choice.

Only hai-train3.csv and paired end-train3.csv from official revision
2a814cebc9a66b06c9e5cd545e2d72e65d383737 are fetched and verified against LFS
hashes. Align unique exact timestamps; allow only unmatched boundary points;
require1Hz continuity and no overlap with previously used normal periods.
Normal train4 and its End pair remain reserved and unopened.

Report the original seven CPU models (global,SCADA/internal/duplicate/noise Ridge,
targetPCA,IF) and three local-prior models (physical,shuffled,generic-sparse) on
ALL paired normal train3 points. The local dense control equals ridge-internal
and must replay exactly, so it is not duplicated as a different method.
All scores use the same15 targets (IF uses the same15 target inputs); thresholds
are the already saved normal-train1 q99 values. No CATCH training/inference here.

Noise inputs for train3 use a fixed independent numpy generator seed2024 (2021+3);
the fitted noise Ridge and its original threshold stay unchanged. ExtraEnd PCs
use the original fitted scaler/PCA. Local priors reuse their frozen coefficients.

Use the same fixed synthetic definitions:16 complete2048-point windows evenly
spaced through train3, every15target separately, signs+/-3fitSD, central128/full2048.
Score all960cases per model; report clean-normal FPR, coverage, NEW alarm coverage,
Hit@1/3 and joint retrieval with detection misses included. Duplicate targets are
regenerated after their source shifts. IF has no fabricated channel attribution.
Repeat the cyclic extra-context mismatch for ridge-internal and the three local
variants. Context mismatch is an inconsistency stress test, not a real attack.

This confirms only normal-record transfer and synthetic behavior for this FROZEN
local-predictor family. Real attack results remain exploratory. Once train3 results
inform a later neural architecture, train3 is development information for that new
architecture, not its unseen confirmation. Keep train4 for the later frozen method.
No claim that this is a completed CATCH soft prior, universal improvement or A+.
