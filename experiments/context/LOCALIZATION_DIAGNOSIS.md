# Diagnosis of zero direct-target Hit@1 — frozen descriptive audit

The real-attack screen found0/13 Hit@1 for all seven CATCH variants and6/13 for PCA.
Before interpretation, independently recompute saved residual scores, ranks, AP,
F1 and event decisions. Confirm15-channel order against scalers and frozen target
configuration. Keep all13eligible events, including two misses for the strict
frequency model. Do not redefine truth to whichever channel has the highest score.

Hypotheses: (1) indexing/ranking implementation error predicts score/rank replay
mismatches; (2) attacked measured signals are held nearly constant, yielding small
own-channel reconstruction errors while other channels dominate; (3) ordinary
background residuals dominate rankings, as in the earlier normal-transfer failure.
The latter two may coexist and observation alone does not identify a physical cause.

For every eligible named target, report raw and fit-standardized variability during
the full event versus the immediately preceding equally long interval, whether that
preceding interval has any attack labels, exact unique count, repeated-value share,
true-target residual energy and rank. No fitted model, threshold or score changes.
Include clean-prefix top-ranked channel as a descriptive comparator, not proof of
counterfactual normal behavior. For synthetics, also summarize only the four directly
eligible target tags so the15-target denominator is not silently compared with four.
Duration, attack mechanism and record differences still prevent a causal comparison.

Save traces for A102 and A202 (first eligible event in each recording, chosen by time,
not by success). Labels only annotate these frozen diagnostic intervals. This is one
ordinaryCPU job; no retraining, new label search or train4 access. It is a reliability
audit of retrieved measurements, not an experiment proving causal root attribution.
