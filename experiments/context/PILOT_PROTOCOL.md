# Conditional consistency pilot — frozen before scoring

Purpose: test feasibility and failure modes of context-conditioned expected levels,
not claim a new detector or completion of the proposal. Only official normal train1
and train2 are used. No attack CSV, attack label or test1/test2 scores are loaded.

Targets are15 physically named boiler measurements: FCV01Z,FCV02Z,FCV03Z,FT01Z,
FT02Z,FT03Z,LCV01Z,LIT01,PCV01Z,PCV02Z,PIT01,PIT02,TIT01,TIT02,TIT03 (P1_ prefix).
This is a new fixed-target boiler task; do not directly compare its scores with
the earlier86-target whole-system benchmark or call it an official CATCH result.

Existing context is the7 explicit x1001-x1003 HAI controller tags, the6 valve
commands FCV01D,FCV02D,FCV03D,LCV01D,PCV01D,PCV02D, and PP04SP. It never contains
the15 scored targets. Additional context uses the21 continuous internal block
outputs listed in pilot_config.json, fixed from the normal audit: variable in fit,
more than2 distinct values, numeric block tag, no manual/current-name or discovered
near-copy mapping. All raw I/O, named alarm/mismatch and binary block outputs are
excluded. These are unmapped continuous signals, not certified independent causes;
undocumented copies or alarm-related analog logic may still exist.

Fit train1[0:170393). Validate prediction on[170393:212992). Keep[212992:239616)
unused. Freeze the strict greater-than threshold at the score's normal99th percentile
on[239616:266240). Evaluate all paired normal train2 points without refitting.
Join each file pair using unique exact timestamps; drop documented boundary seconds.
Fit target/context scalers only on fit. Reduce extra context to15 full-SVD PCA
components fitted on fit, and standardize the model's complete inputs on fit.

Fixed candidates, all reported:
- Global standardized target magnitude (prediction of zero).
- Ridge(alpha=1) from existing SCADA/controller context.
- Same ridge with15 additional internal-context components.
- Same ridge with15 exact copies of targets (explicit shortcut/duplication control).
- Same ridge with15 independent seeded Gaussian noise inputs (dimension control).
- PCA reconstruction of targets,95% retained variance, full SVD.
- Isolation Forest on targets,100 trees,max_samples256,seed2021.

Residual methods score the mean squared residual over the SAME15 standardized
targets. IF uses negative score_samples. No normalization/threshold/alpha/weight
search after scoring. This first pilot tests pointwise conditional consistency;
it does not establish a frequency-specific or CATCH architectural contribution.

Fixed synthetic checks on train2: select16 complete2048-point windows evenly spaced
through the recording. For every target, inject +/-3 fit standard deviations over
either the central128 points or the complete2048 points. Real context remains fixed;
the duplicate control is regenerated from the perturbed targets because it is an
explicit deterministic copy. Report every case, injected-point detection coverage,
event hit, target-residual Hit@1/3, and detection+retrieval success including misses.
Synthetic intervention targets are known by construction, not real attack causes.
IF has no residual-channel ranking and must not receive a fabricated localization score.

Context-only perturbation: cyclically replace the extra internal-context block by
the next selected normal window while keeping target and existing context fixed.
Report the resulting target-alarm fraction for the added-context ridge alongside
its matched unmodified-window fraction. This is a stress test of attribution to
healthy targets, not proof of a physically plausible attack or a tuned robustness fix.

Decision: assess out-of-fit normal MSE/FPR, fixed target sensitivity and context
failure together. A simple ridge success would justify an architectural pilot,
not novelty. A negative result narrows the conditioning choice. Preserve results;
no attack-label evaluation or large GPU grid is part of this pilot.
