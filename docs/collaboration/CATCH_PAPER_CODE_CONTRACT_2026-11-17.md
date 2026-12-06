# CATCH Paper and Implementation Contract

The released implementation defines the benchmark score and label profiles. The vendored tree carries NumPy 2 and scheduler-device compatibility patches. The stable Gumbel implementation is a numerical retry for the released sampler after a nonfinite forward. It is distinct from a change in masking semantics.

The HAI study model uses a hard forward mask with exact zero mass on blocked edges, row-normalized allowed weights, and a straight-through gradient. Synchronous Adam applies current gradients to ordinary and mask parameters in the same update. The SWaT implementation bridge instead compares the released update with current-gradient alternating updates. These are distinct optimizers and their results belong to separate experimental protocols.

The released label profile uses a percentile of pooled train and test scores and pads the native output tail. The independent calibration module fits thresholds on normal calibration data and reports scored support without native tail padding. The calibration and bridge protocols specify their respective splits, masking, scoring, and metric definitions.
