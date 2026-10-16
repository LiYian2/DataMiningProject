# Descriptive closeout audit — 2026-10-17

After the one frozen attack check, SWaT scaled PCA AP fell from.718 to.230 while
all PCA forms had about71% normal-point FPR. Stop this candidate as a general
improvement. Do NOT change scales, thresholds, channels or rerun a selected metric.
The following diagnostics only explain the saved failure:
1. Check whether the11 RMS-floored channels dominate test-normal scores.
2. Check whether nonfloored residual second moments and maximum-score winners shift.
3. Decompose saved test-normal residual energy into mean bias and variance.
All51 channels and label strata reported; labels are used descriptively only after
predictions were frozen. No component deletion becomes a new detector.

Independently, the full225 End normal audit found19nonconstant channels not reaching
all-periodR2>=.99 from86 HAI channels. Describe EVERY one of these19, including
the fraction of variance left after linear detrending and autocorrelations at
lags1/4/32/128 on validation1/2, calibration1/2 and train3 development. No train4.
Unexplained yet nearly white variation is not automatically valuable process state.
Autocorrelation is not evidence of causality, physical independence or attack utility.

Manual variable-table entries identify DM-PWIT-03 as heating-water-tank pressure
(0–10bar), DM-HT01-D as a binary heater command;1020.21 remains an opaque block
output. A broad manual text search also returned already-known attack-catalog
mentions for1004.21 AFTER normal ranking was frozen; they are not used to rank or
promote candidates. Subsequent semantic inspection is limited to the variable table
and normal control graphs. No context channel is connected to a detector here.

One ordinaryCPU job,4cores,16GB,10min. Save all-channel CSVs, source hashes and
failure artifacts; no model fitting, no attack evaluation rerun or new candidate.
