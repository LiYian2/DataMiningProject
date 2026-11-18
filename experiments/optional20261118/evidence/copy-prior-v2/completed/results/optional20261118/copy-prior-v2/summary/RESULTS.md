# Copy-source and prior-permutation follow-up

Twelve new copy fits and six new permutation fits; all original reference predictions are reused by exact checkpoint SHA.
This follow-up was frozen after the earlier campaign results were known. It does not turn those records into unseen validation data.
Both checkpoints, all three seeds and both records remain. AP records have equal weight; sample SD is not a confidence interval.
The three predefined copy sets overlap. Three fixed prior permutations are nested within each training seed, not nine independent seeds.

| Block | Choice | Variant / contrast | Mean | Sample SD | + / 0 / − |
|---|---|---|---:|---:|---:|
| copy | best | copy_original: mask_interaction | -0.000418047 | 0.000811683 | 1 / 0 / 2 |
| copy | best | copy_lc_pc: mask_interaction | 0.004400717 | 0.007593013 | 2 / 0 / 1 |
| copy | best | copy_cross_loop: mask_interaction | 0.004391145 | 0.008066501 | 2 / 0 / 1 |
| prior | best | none: physical_minus_comparator | -0.005180286 | 0.006337837 | 0 / 0 / 3 |
| prior | best | generic: physical_minus_comparator | -0.000985273 | 0.000739391 | 0 / 0 / 3 |
| prior | best | shuffle19017: physical_minus_comparator | -0.000303560 | 0.000497065 | 1 / 0 / 2 |
| prior | best | shuffle19018: physical_minus_comparator | -0.000599134 | 0.000395223 | 0 / 0 / 3 |
| prior | best | shuffle19019: physical_minus_comparator | -0.000691123 | 0.000734847 | 1 / 0 / 2 |
| prior | best | mean_three_fixed_shuffles: physical_minus_comparator | -0.000531272 | 0.000445709 | 0 / 0 / 3 |
| copy | terminal | copy_original: mask_interaction | 0.000671608 | 0.002071179 | 2 / 0 / 1 |
| copy | terminal | copy_lc_pc: mask_interaction | 0.000307420 | 0.000872718 | 2 / 0 / 1 |
| copy | terminal | copy_cross_loop: mask_interaction | -0.000023000 | 0.000389847 | 2 / 0 / 1 |
| prior | terminal | none: physical_minus_comparator | -0.000603379 | 0.001534412 | 1 / 0 / 2 |
| prior | terminal | generic: physical_minus_comparator | 0.000031244 | 0.001728045 | 2 / 0 / 1 |
| prior | terminal | shuffle19017: physical_minus_comparator | 0.000602444 | 0.001423839 | 2 / 0 / 1 |
| prior | terminal | shuffle19018: physical_minus_comparator | 0.000498835 | 0.001110205 | 2 / 0 / 1 |
| prior | terminal | shuffle19019: physical_minus_comparator | -0.000301435 | 0.001669838 | 1 / 0 / 2 |
| prior | terminal | mean_three_fixed_shuffles: physical_minus_comparator | 0.000266615 | 0.001358338 | 1 / 0 / 2 |

The raw tables retain normal burden, all 52 events and 13 direct-target localization events, partial reports and all thresholds.
No scoring form, source set, prior permutation or checkpoint is selected using these results. Expected mask diagnostics are not causal graph recovery.
