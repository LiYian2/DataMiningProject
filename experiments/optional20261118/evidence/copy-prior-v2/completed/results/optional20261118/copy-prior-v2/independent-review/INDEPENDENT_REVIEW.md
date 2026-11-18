# Copy/prior 独立数值复核

结论：通过。本次18个新fit、30组去重checkpoint预测、四份评价均完成；所有消费的原生评价/汇总表、fit与checkpoint冻结、源/父包身份已核验SHA。
384行点指标、96×52事件、每身份13个直接目标事件、两种checkpoint、全部seed/记录/阈值完整保留；阶段开始/结束时间满足全部门槛。
独立从原生点指标重算所有配对AP差异，再等权平均两记录；三seed样本SD与符号计数一致。三个置换在每个训练seed内平均，未当作九个独立seed。所有24360条正常边差与认证normal图一致。

| Block | Choice | 固定比较 | Mean AP差 | Sample SD | + / 0 / − |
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

这些是固定集合/置换的敏感性结果。三seed SD不是置信区间；best/terminal分列，零与负结果均保留。copy集合重叠，不是独立来源样本；同λ/边数不保证每种先验的实现密度相同。预期边差不能证明因果图恢复。
此轮在此前结果已知后冻结，不把原有攻击记录重新称为未见验证；人类clean-checkout独立重放仍未由本AI复核替代。
本复核没有新模型forward、重训或阈值选择；批量预测原件继续留在远端。
