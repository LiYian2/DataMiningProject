# One exploratory real-attack check — frozen2026-10-17

After the normal/synthetic scale audit, PCA residual RMS normalization + maximum
aggregation passes the prespecified triage in both datasets. HAI ramp gain is only
10.13pp, close to the10pp boundary: this is not robust utility or significance.
Proceed once to already-observed attack recordings. No fresh attack holdout claim.
Train4 remains unopened; no attack-guided refit, rescaling, weights or thresholds.

Frozen comparisons, report all:
- PCA raw mean squared residual (original parent in this new profile).
- PCA raw maximum squared residual (necessary aggregation-only control).
- PCA validation-RMS-scaled mean residual energy (scaling-only control).
- PCA validation-RMS-scaled maximum residual energy (screened candidate).
- Original IF for the corresponding data/fit/calibration profile.
- HAI only: stored existing-context CATCH time score, same15targets and fit split.

Use existing PCA/IF models from observability/<dataset>-cpu-v1 and second-moment
scales/thresholds from scale-audit-v1/<dataset>. Only the additional raw-maximum
threshold is computed, using exactly the old normal calibration intervals, q99.
No normal mean/scale changes. No models fit or neural inference needed.
Before attack features/labels, assert full normal development parent replay and
save all model/scaler/scale hashes and final thresholds. Save all predictions
before opening labels. HAI thresholds/parent scores match earlier paired study.

HAI paired test prefixes53248 and229376; features/scaler identical to prior work;
existing52-event eligibility catalog,13partially covered direct-target events.
Use8-row common warmup exclusion, as prior paired evaluation. Complete event
coverage and all13eligible jointHit1/3/5; missed events count as failures. No
complete causal root truth. Test2 labels have minute precision; feature alignment
uses previously audited row order, not invented subminute label precision.

SWaT first448512 rows starting495000, same8-row exclusion for all new pointwise
candidates. Use verified cached labels. These are contiguous label runs, not
manually verified attack IDs. New normal fit0:262144 differs from original paper
reproduction and earlier baselines, so do not overwrite/merge those tables.
SWaT hourly rates assume1Hz because source has integer time indices.

Report AP, ROC, unadjusted F1/precision/recall, normal pointFPR and alarm episodes
per normal hour, total/events hit, macro and median within-event coverage. Save
scores/energy/thresholds/events for replay; raw aggregation control is not another
candidate chosen on labels. One ordinaryCPU job,4cores,16GB,15min cap.
Stop after this check; interpret tradeoffs/negative transfer without a tuning loop.
