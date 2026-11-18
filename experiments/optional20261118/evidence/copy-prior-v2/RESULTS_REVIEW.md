# Copy来源与物理先验置换：完整结果复核

状态：**本模块完整完成并独立数值核查通过**。12个新增copy拟合、6个新增置换拟合全部完成U8000；原始30个比较身份按checkpoint SHA复用。两种checkpoint选择组成96个评价身份，并不代表96个新增拟合。新best/terminal去重后30组正常预测、30组攻击预测；四份评价和全部88个本包作业（含只读复核）均COMPLETED/exit0。两个早期CPU元数据启动失败原件另行保留，未产生废弃训练fit。

原始[汇总](completed/results/optional20261118/copy-prior-v2/summary/RESULTS.md)、[独立复核](completed/results/optional20261118/copy-prior-v2/independent-review/INDEPENDENT_REVIEW.md)、[汇总receipt](completed/results/optional20261118/copy-prior-v2/summary/receipt.json)、[逐文件归档清单](completed/MANIFEST.json)。1873份原件共88,250,410字节，经压缩包SHA及逐文件SHA/字节数本地复核；权重、bulk数组和完整逐步日志留在远端，其认证摘要保留。额外可读汇总见[READOUT_SUMMARY.json](READOUT_SUMMARY.json)，不修改原始表。

固定对照保持原29个B输入、15个目标、L256、训练/推断batch cap32、8个MC draws、配对初始化与窗口顺序。新增LC/PC复制源为P1_LCV01D/P1_PCV01D/P1_PCV02D；cross-loop为P1_FCV03D/P1_LCV01D/P1_PCV01D。与原FCV01D/02D/03D集合并列，集合重叠，不是三个独立来源样本。best仅由正常T-MSE最早最小值确定，terminal固定8000；固定预算不等于已收敛。

AP先在每个训练seed内等权平均test1/test2，再报告3seed均值±样本SD。SD不是置信区间。交互定义为(controller−copy)frequency−(controller−copy)shared，AP使用0–1标度。

| Copy集合 | Best交互 ± SD | 正/零/负 | Terminal交互 ± SD | 正/零/负 |
|---|---:|---:|---:|---:|
| 原FCV | -0.000418047 ± 0.000811683 | 1/0/2 | +0.000671608 ± 0.002071179 | 2/0/1 |
| LC/PC | +0.004400717 ± 0.007593013 | 2/0/1 | +0.000307420 ± 0.000872718 | 2/0/1 |
| cross-loop | +0.004391145 ± 0.008066501 | 2/0/1 | -0.000023000 ± 0.000389847 | 2/0/1 |

新增集合的best正均值主要来自seed4021：LC/PC的三seed交互为+0.000754、−0.000681、+0.013129；cross-loop为−0.000829、+0.000321、+0.013682。与此同时，frequency下controller−copy仅+0.000573与+0.000414，较大的best交互主要伴随shared复制对照的变化。两个新集合的terminal交互均接近零，不能据此宣布稳定的frequency×controller优势。frequency下两个新copy的best AP相对B分别−0.004857、−0.004698，三seed均负；shared结果和terminal敏感性完整保留，不按结果选择copy集合。

Physical与shuffled保留λ=.02、260个惩罚边、相同配对训练预算；generic保留原正常选择的λ=.005并惩罚全部812个非对角边。19018/19019与原19017并列。三个置换在每个训练seed内先取平均，仍是3个训练seed，不能当成n=9。以下均为physical−比较项：

| 比较项 | Best AP差 ± SD | 正/零/负 | Terminal AP差 ± SD | 正/零/负 |
|---|---:|---:|---:|---:|
| none | -0.005180286 ± 0.006337837 | 0/0/3 | -0.000603379 ± 0.001534412 | 1/0/2 |
| generic | -0.000985273 ± 0.000739391 | 0/0/3 | +0.000031244 ± 0.001728045 | 2/0/1 |
| shuffle19017 | -0.000303560 ± 0.000497065 | 1/0/2 | +0.000602444 ± 0.001423839 | 2/0/1 |
| shuffle19018 | -0.000599134 ± 0.000395223 | 0/0/3 | +0.000498835 ± 0.001110205 | 2/0/1 |
| shuffle19019 | -0.000691123 ± 0.000734847 | 1/0/2 | -0.000301435 ± 0.001669838 | 1/0/2 |
| mean_three_fixed_shuffles | -0.000531272 ± 0.000445709 | 0/0/3 | +0.000266615 ± 0.001358338 | 1/0/2 |

Best的physical低于三置换均值，且三个训练seed均负；terminal差值很小、符号混合。扩展置换没有提供稳定物理先验收益的证据。原none/generic/19017比较重现前轮固定原值，未重新选择先验强度或置换。

正常图诊断以完整812个非对角位置为分母，包含预先声明的未知节点豁免。Best平均密度如下：

| 先验 | 三seed正常期望密度均值 |
|---|---:|
| none | 0.499563226 |
| physical | 0.496229800 |
| generic | 0.496272430 |
| shuffle19017 | 0.496470351 |
| shuffle19018 | 0.494862204 |
| shuffle19019 | 0.495300260 |

相同λ和边数不保证学到的密度相等，新置换的实际密度低于physical。Generic与physical的best三seed最大密度差约0.000157；没有因正式结果重新调参。24,360条预期边差、逐seed行度数与正常minibatch训练轨迹全部保留；这些诊断不证明因果图恢复，也不能把AP差唯一归于物理语义。

四套校准均只使用正常calibration段；共同主点q95的最小完整report数为428。每个身份独立正常校准六种offline评分组合（TIME/FREQ/JOINT × raw/calibration-RMS）；主report结论仍为TIME，未宣称另行完成FREQ/JOINT的report校准。相关时间块不作为独立样本；partial report套用完整report阈值并明确标注未匹配，未从及时性分母删除。

q95下，新copy的best设置R128及时27–29/52、R256为11–12/52。Physical的best R128为27/28/27，三个置换依次为28/28/27、28/28/27、27/28/27；R256为11/11/12，而置换依次为11/12/11、11/11/13、11/11/12。所有负差与零差保留，未出现一致的及时性优势。Normal held-alarm比例以train3+train4正常点数加权，best physical R128为4.71%/3.88%/4.79%；完整各seed、cadence和terminal负担在可读JSON及原始表中。全体设置的timely Top1均仅0或1/13，定位分母始终保留未报警或迟报事件。

本轮在前轮结果已知后冻结，是固定集合与置换敏感性分析，不能把同一攻击记录重新称为未见验证。test2亚分钟时序仍依赖已审计的原记录映射；sample SD、正常学习曲线或图密度均不等价于统计显著性或物理因果证明。AI执行和算术复核不替代人类clean-checkout独立重放，后者仍未完成。

汇总SHA：`862c8bead7703aefdc77613aa44c8b3c0e06b69dcc0b9d4880abfd4208742f7b`。独立review SHA：`e41d83fb9f971708106263049e54016b52dcc539e686f4bd009a08ac6d6e5646`。
成功包路径固定为`results/optional20261118/copy-prior-v2`；源冻结恢复任务为`opt-copyprior-source-freeze-v2-recovery1`。已恢复的单observer及控制器正常退出，未改动其他任务或队列容量。早期失败及恢复证据见[启动记录](launch/LAUNCH.md)和[首次元数据失败](../copy-prior-v1/source-freeze-failed/RECOVERY.md)。
