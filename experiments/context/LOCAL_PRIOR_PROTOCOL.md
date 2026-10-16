# Fixed local valve prior — development pilot

Motivation was diagnosed on normal train2, which is now method-development data,
not an untouched confirmation record. No attack data/labels are used. Normal
train3/train4 remain reserved, as stated in VALIDATION_BOUNDARIES.md.

The manual documents six valve command/position pairs in the same percent units:
FCV01,FCV02,FCV03,LCV01,PCV01,PCV02, with suffixD(command) andZ(position). All six
are tested, not just the PCV02Z channel that dominated conditional normal alarms.
Known actuator delays may violate instantaneous tracking; no lag search here.

Reuse the internal-context Ridge pilot's15 targets,29 standardized context inputs,
fit/validation/threshold periods and seed. Other nine target predictions remain
exactly those of the saved internal-context Ridge. For the six valve positions:
1. Dense internal-context prediction (unchanged control).
2. Physical local: one Ridge(alpha=1) per target using its documented command only.
3. Shuffled local: same six one-input regressions, but commands cyclically shifted
   by one in the fixed valve order above; same dimensions and parameters.
4. Generic sparse: for each valve, choose the single context input with greatest
   absolute Pearson correlation with its target in the FIT interval only, then fit
   the same one-input Ridge. Candidate inputs are the same29 inputs of the dense
   model, no target copies. Ties use original input order. No validation/test choice.

Use the saved fit-only context scaler and target scaler. Refit ONLY the six small
linear regressions on train1[0:170393). Keep q99strict> calibration on[239616:266240).
Save coefficients, selected inputs, effective regression coefficient counts and
all candidates. This is a hard local conditional baseline, NOT a CATCH soft graph
prior and NOT a claim to reproduce the inaccessible physics-feature paper.

Report all paired normal train2 points, the same16windows*15targets*2signs*2durations
of fixed +/-3fitSD perturbations, new-alarm coverage excluding original alarms,
Hit@1/3 and joint detection/retrieval. Also repeat the same extra-context cyclic
mismatch with the six small regressors evaluated on their correct/shuffled/selected
inputs. No change of perturbation strength, target channels or thresholds after
seeing results. No confidence claim treating correlated cases as independent.

Decision: one CPU pilot only. Compare physical vs shuffled AND generic sparse
controls; if generic performs equally/better, do not attribute benefit to correct
physics. Only a useful, stable candidate would justify a later CATCH prior and
new normal-record confirmation. Preserve all negative results.
