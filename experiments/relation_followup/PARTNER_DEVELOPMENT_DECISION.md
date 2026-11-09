# Partner task development decision — 2026-11-09

Frozen source `f902af8` ran in28.27s on CPU. All912 predeclared checklist
conditions pass across all3 replicates,2 partner conditions and2 nuisance sizes.
The912 checks are correlated/redundant conditions, not independent replications.

For fixed partners, shared_top1, band_top1, shared_top2 and dense all achieveAP1
on both anomaly families. For switching partners, shared_top1's per-replicate
lower family AP averages0.5000535, whereas the other three all remainAP1 on both
families. The two nuisance sizes show the same primary pattern. Shared_top2's
success is retained and limits the claim to a one-neighbor budget comparison.

Maximum normal/benign FPR is6.0059%; maximum newly alarming benign fraction is
1.1475%, below the frozen8%/2% gates. Full metrics/selections remain in evidence.
Automated replay regenerates108 arrays, exactly reproduces648 parameter arrays,
672 score arrays and84 thresholds, independently checks588 metric rows, and
verifies196 summaries plus gates/contrasts. No neural fitting occurs in this task.

Decision: enter predeclared confirmation71111/72222/73333 without changing data,
models, thresholds, sample counts, noise levels or gates. Confirmation is a new
draw from the same synthetic generator, not an external dataset or independent
human replication. This decision and the development evidence are committed
before the first confirmation draw. No GPU/SSH or neural task is added.

Separately, the CATCH CPU screen has completed12 fits and met its normal
validation plateau criterion. Its single-seed results and independent score
replay are recorded in `NEURAL_RESULTS.md`; they do not select this partner task's
construction, which was frozen before development and remains unchanged.
