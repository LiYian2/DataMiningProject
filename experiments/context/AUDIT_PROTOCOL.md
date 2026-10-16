# Paired HAI / HAIEnd context feasibility — normal data only

User reopened proposal extension work on2026-10-15. The completed bounded round is
not completion of the full proposal. Historical reproduction and failed branches
remain untouched. No new real-attack detector is claimed here.

Question: which internal controller observations provide information beyond the
already observed targets, rather than exact copies, existing alarms, or constants?
This is prerequisite to a context-conditioned operating-level score and target-only
CATCH comparisons. A conditional score or added graph is not novel by itself.

Fetch end-train1, hai-train2 and end-train2 from the same pinned official revision
as existing HAI train1. Verify official Git LFS size and SHA256. Read no attack
record or labels in this audit. Preserve file boundaries and join on exact unique
timestamps. Report excluded boundary timestamps; require a continuous1Hz intersection
and preservation of the original HAI train1 fitting/calibration prefix. Check finite
numbers, schema, duplicate channels and constants. The first audit13077858 stopped
on an overly strict full-record boundary-equality assertion; preserve it and retry
in a new output directory without changing the original fit/calibration interval.

Normal train1[0:170393) is the discovery/fitting interval, matching the previous
expanded experiment. Check candidate mappings separately on train1[170393:266240)
and on the distinct train2 record. Do not fit transformations on train2.

The technical manual describes HAIEnd as boiler-only controller observability,
with225 channels and35 correspondence points to HAI; the current CSV schema must
be checked, not assumed to be a nested86->225 feature expansion. Direct name-based
correspondence and observed exact/affine copies are recorded separately. Discover
affine near-copies on a fixed stride8 sample of the fit interval using|corr|>=.99999;
validate their slope/intercept without refitting on normal validation/train2.
Correlation alone is not semantic identity and is not a causal relation.

Record explicit alarm/mismatch/state tags identified in the manual; an alarm-free
claim requires reviewing semantics of the selected context, not just a name regex.
Save every feature's normal fit variance, range and unique count plus paired timing
and mapping results. Retain unsuitable or ambiguous candidates in the audit.

Next pilot must freeze target channels, permitted context, normal fitting/selection/
calibration splits and counterfactual perturbations before computing its scores.
Compare equal-size duplicate/noise controls and a simple conditional linear baseline
before expensive neural expansion. Keep targets/loss/scoring identical across input
views. Existing test1/test2 are now development/exploratory records for any NEW
method: do not reuse the held-out claim from the previous frozen confirmation.
