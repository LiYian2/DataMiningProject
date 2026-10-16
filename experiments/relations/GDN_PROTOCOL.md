# GDN comparator — frozen before submission, 2026-10-16

Author source: https://github.com/d-ailin/GDN, commit
9853899da860682669a134e4af315d036aab4eca. The vendored reference files and their
Git blob/SHA256 verification are retained. The port uses current PyTorch without
the author's old PyTorch Geometric dependency. It is an adapted comparator,
not an exact reproduction of the original benchmark or numerical initialization.

Retain the demo's 5-point causal forecast, 64-dimensional sensor embeddings and
graph features, cosine top-5 graph including self, embedding-aware additive
attention with LeakyReLU(.2), both batch normalizations, embedding multiplication,
dropout .2 and one shared output layer. The discrete top-k graph uses detached
embeddings, while their other uses remain differentiable. No explicit physical
graph is added. Preserve the MIT license. Independently calculate every edge and
grouped softmax for a small float64 fixture; compare predictions, attention and
parameter gradients before training. Check that histories end before the target.

Inputs are all 50 real-context channels from PROTOCOL.md. Predict the 15 targets
only in the loss; retain all nodes in attention/batch normalization. Use the same
expanded normal fit/validation/calibration segments and scaler. Histories never
cross recording boundaries. Fit stride 1; drop the first five target times per
fit recording. Validation/calibration can use the preceding five normal points
within their gap. Train3 starts without prehistory: exclude its first five
forecasts, and explicitly count every scoring warm-up point. Train4 is not read.

Seed2021, Adam lr .001, weight decay0, up to30epochs; batch256 for this bounded
modern implementation (author demo32). Select lowest mean target MSE over both
chronological normal validation segments, stop after five epochs without strict
improvement (author code15). Save every epoch, best epoch, update count and runtime.
No learning-rate/model/window search; one ordinary A800 job,60-minute hard cap.
All nonfinite values terminate with model/optimizer/batch/RNG saved.

Report two score definitions without selecting between them on attacks:

- Shared time MSE: mean squared standardized residual over the15targets.
- Author-style robust max, adapted to normal statistics: fit each target's
  median absolute error and IQR on the combined normal validation residuals;
  compute (absolute error-median)/(IQR+.01), causal four-point mean, then max
  across targets. Exclude the first three points of each independent residual
  segment, rather than inserting artificial zero scores. Freeze these statistics.

For each score use the pooled normal-calibration q99 with strict greater-than.
Retain each calibration record's own FPR, train3 FPR/episodes and per-target MSE.
The original evaluate.py computes median/IQR from test residuals despite a
validation argument, and demo reporting searches best test F1. Neither is used.
Use the same two scores and rules for a last-value predictor, with its own normal
residual statistics/thresholds. This is a forecasting task; CATCH uses offline
2048-point reconstruction, so input horizon and access differ. No online latency
or architecture-only superiority claim is warranted.

Repeat the same eight train3 windows,15targets,±3fit-SD,central128-point synthetic
shift check, perturbing both forecast targets and their subsequent history.
Targets/base/End context otherwise remain their recorded values. Retain normal
pre-existing alarms and valve-bound violations; report time-MSE sensitivity and
localization, including last-value persistence. These injections are mechanism
checks, not physically certified faults. No attack data or labels enter training.

Freeze models/statistics first. Later attack results for all methods are
exploratory because test1/test2 were already observed in previous rounds.

