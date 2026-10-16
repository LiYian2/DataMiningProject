# GDN normal-only diagnosis — fixed after normal screen, before attack scoring

Observed: normal-validation MSE .38294 versus persistence .002209; the adapted
GDN completed10epochs, selectedepoch5 and stopped after five non-improvements.
This is not evidence against graph models generally. Three ranked explanations:

1. Neighbor aggregation loses target-specific history. Train one self-edge-only
   control with identical4161 parameters, initialization, fit rows, RNG/batches,
   optimizer and exactly the original10epochs/15360updates. Select by the same
   normal validation metric. Attention parameters remain allocated but receive
   no useful relative-edge gradient; report that active-capacity difference.
2. BatchNorm running statistics cause a train/eval mismatch. On a copy of the
   selected original checkpoint, re-estimate only the two running-statistic sets
   using every8th fit target time, in batches256; dropout stays disabled and
   parameters fixed. Compare original/recalibrated validation MSE only. This is a
   diagnostic, not a replacement checkpoint or a new attack candidate.
3. Port or indexing error. Recompute full validation residuals from the original
   checkpoint and require exact saved-array equality. The independent float64
   attention/output/gradient fixture already passed before training. Preserve
   failures rather than weakening equality to get a table.

Measure original self-attention mass and prediction variance on fixed normal
validation/train3 samples. For the self-only control save learning curves, normal
scores, both original score definitions and the same synthetic partial shifts.
All inputs still participate in training BatchNorm; in evaluation self-only nodes
use fixed running statistics. Do not describe this as removal of all contextual
influence from training. This is one diagnostic control, not a graph grid.

One ordinary A800 job,15-minute cap. No attacks or train4, no additional seeds,
no changes to the original GDN artifacts or frozen20-candidate attack protocol.
