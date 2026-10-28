# Bounded historical-window reporting screen

Motivation from the completed availability diagnostic: the old offline2048-point
configuration detected34/52 real events, but only2/52 have their first positive
sample's containing-window result available before the event ends. This is an
information-access constraint, not a new measure replacing offline benchmark AP.
The user authorized clearly useful follow-ups and short debug GPU jobs <=30min.

One fixed candidate: the **same seed2021 CATCH checkpoint**, time score only,
2048 historical observations, report every128 samples. At report index t-1 use
only input[t-2048:t] and return residuals for the last128 rows. Individual sample
scores become available at that block end; do not backdate alerts. This is causal
at report time, not per-sample zero-delay inference. No architecture, optimizer,
context, strength, window-size or cadence search. Cadence128 is one approximately
two-minute reporting budget, frozen before this new result is generated.

Calibration/validation roles retain all32768 scored points per original normal
record. Their first window can consume1920 preceding unscored gap observations;
the2048 split gaps keep these outside other roles. Train3, train4 and both test
records start scoring at1920, after the first complete2048 window. They end at
the same old complete2048 prefix. The offline reference and LOO comparisons use
exactly that scored support, with unchanged predictions and thresholds. Early
events are retained in the all52 denominator: no alarm is available in the first
1920 samples for any method in this comparison. Point AP/F1 use the common
post-warmup support; event coverage retains its full annotated duration, counting
unavailable points as not alarmed. Report warmup-intersecting events explicitly.

Compute candidate calibration1/2 and validation1/2 first. Set the new time score
threshold to pooled normal calibration q99, strict greater-than, and its optional
attribution scale to pooled normal mean per-target energy. This recalibration is
necessary because the input window contract changed; do not use attack labels or
train3/train4 for it. Raw and calibration-RMS attribution are both reported with
the unchanged trailing64 rule. No choice of score weights or ranking based on
attack outcomes. Historical references remain immutable.

Predict both test records and save every residual/score before parsing the existing
labels/partial target annotations. Reconstruct all52 label intervals exactly;
keep all13 eligible events for joint first-alarm and coverage metrics. Show point
AP/F1, event coverage, first-score availability before event end, joint retrieval,
normal pointFPR and episodes/hour. These are exploratory results on already-seen
attacks and normal development records, including train4; no fresh-holdout claim.

RNG:2021+record*100000+report_end//128. Replay the two historical anchor windows
with their original RNG before new inference. Record930 previously completed
calls separately; this new screen must not be conflated with that confirmation.
Verify saved weights and flags unchanged, finite outputs, and every emitted score
equals squared residual mean. No values past the report endpoint enter a forward.

Screen conditions, not deployment certification: normalFPR<=2% for each of
validation1/2, train3 and train4; more real events available before their end than
the old2/52; and raw joint first-alarm Top1 no lower than old raw0/13. Report all
conditions separately. Failure means stop this fixed cadence; no new cadence,
threshold or seed chosen from test outcomes. A pass is exploratory only.

OneA40/4CPU/32GiB/debug,10min scheduler limit,540s internal budget. At most5686
forwards (two old anchors plus5684 new windows). Fixed output
results/triage/stream128-v1; refuse overwrite and save the last input on failure.
Source and input hashes are committed before submission; preserve all previous
confirmation failures. No training or long GPU allocation.
