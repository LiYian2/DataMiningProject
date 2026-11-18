# Normal-only prior selection: acceptance before formal submission

All eight seed9001 pilots completed U2000 at L256 and batch32. Root verified
every SHA/size in the physical-selected (90 entries) and generic-frozen
(138 entries) original-byte inventories, plus six resource/helper artifacts.
Independent automated protocol review checked the consumed normal-selection
metadata and frozen rules in two bounded passes. No model or attack evaluation
was rerun for that review. This is not human independent replay.

Physical strengths 0.00125, 0.005 and 0.02 are all retained. Minimum normal
target MSE selects 0.02: 0.008612315562867559 at update1800, expected global
off-diagonal density0.49885407251653774. The unpenalized reference is the original
`pilots/window-L256` U2000 run, also best1800, with MSE0.008612542515255499.
The difference is about2.27e-7; it is not evidence of statistically significant
improvement. The U8000 formal reference was not substituted for this pilot.
Initial state, sample order, validation windows and common settings agree.

The full generic grid is 0.00125/0.005/0.02/0.08/0.32. Each normal-selected
checkpoint is at1800; density matching uses all812 off-diagonal probabilities,
Decimal absolute differences, and smaller-strength exact ties. It selects
0.005 (factor1/4), density0.49903145711820535, mismatch0.00017738460166761,
below the unchanged0.005 limit. No grid extension was used. The physical and
shuffled formal strength is0.02; generic strength is0.005.

The physical freeze SHA256 is
`52375cb3a2a46e6c8b0a7abf409714096e77f691f3ad398e3b94ec75bb536765`.
It fixes nine new formal fits at U8000 and three reused no-prior references;
the enhancement freeze fixes both best and terminal branches. Formal density
differences will be recomputed per seed/checkpoint. A later mismatch is reported
as unmatched, never repaired by retuning strength or extending the grid.

This evidence and review were prepared while formal submission was held for
root's commit/synchronization. No formal-prior result is claimed here.
