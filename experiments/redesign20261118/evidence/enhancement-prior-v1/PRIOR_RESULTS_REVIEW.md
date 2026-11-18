# 物理先验结果独立数值复核

2026-11-18，AI 辅助的独立只读复核。结论：**通过，未发现阻断性数值、身份或分母错误。当前结果不支持稳定的物理先验收益。** best 下 physical 相对 no-prior 和 generic 的等记录 AP 配对差在三个种子上均为负；terminal 下差异较小且符号混合。不能据此推论所有物理先验无效，也不能改用较有利 checkpoint 作为主结果。

本复核未运行模型、读取预测数组、提交任务或修改生产者及原始证据。使用独立的标准库 CSV/JSON 算术，未调用生产者的汇总函数。核验了评价归档106份、汇总归档29份、正常图矩阵20份和冻结目录/两份 catalog 共3份小原件，合计158份文件的归档 SHA256 与字节数；另核对 native table/artifact hashes。复算数值与原汇总在绝对/相对容差 `1e-12` 内一致。这不替代人类 clean-checkout 独立重放。

## 身份、时钟与完整分母

四方法 `none/physical/shuffled/generic` × 三种子 `2021/3021/4021` × 两选择 `best/terminal` 完整。九次新拟合与三次精确 checkpoint 的主实验复用身份明确区分；全部为 B29/frequency/ordinary。每个身份保留 train3、train4、test1、test2，主 AP 先在种子内对两个测试记录等权，再报告三种子均值与样本 SD，SD 不是置信区间。

| 每个 checkpoint 分支的原始表 | 行数 | 核对内容 |
|---|---:|---|
| point_metrics | 48 | 12身份 × 4记录 |
| offline_events | 624 | 12 × 52；test1 14事件、test2 38事件 |
| report_metrics | 576 | 12 × 4记录 × 2周期 × 6阈值口径 |
| report_events | 7,488 | 12 × 52 × 2周期 × 6阈值口径 |
| offline_localization | 312 | 12 × 13直接标注事件 × sample_t/available_q |
| report_localization | 1,872 | 12 × 13 × 2周期 × 6阈值口径 |

13个直接定位事件固定为 test1 的4个、test2 的9个；未检出及过迟事件没有从分母删除。逐事件 hit/recall 与定位汇总逐项一致，及时命中始终同时要求及时报警和目标命中。本增强块的定位读出为 **CATCH residual 排序**；主实验的三读出 Table 3 不应直接冒充该增强块的三读出比较。

六种阈值口径为迁移 point-q99，以及 report q90/q95/q97.5/q99/q99.5；两周期均以 report-q95 为预定 primary。完整/部分报告计数相加与总数一致，部分报告均明确标为未获名义校准匹配，仍保留在真实及时性评价中。全部72个事件汇总单元、162个事件配对差均由1,248行原始事件重算通过。

## AP 配对结果与 checkpoint 敏感性

下表差值均为 physical 减去指定对照；种子顺序固定。数值是 AP 的0–1尺度，不是百分比。

| 选择 | 对照 | seed2021 | seed3021 | seed4021 | 均值 ± 样本SD | 正/零/负 |
|---|---|---:|---:|---:|---:|---:|
| best | none | −0.000863140 | −0.002221256 | −0.012456463 | −0.005180286 ± 0.006337837 | 0/0/3 |
| best | shuffled | −0.000163775 | −0.000855551 | +0.000108646 | −0.000303560 ± 0.000497065 | 1/0/2 |
| best | generic | −0.000691717 | −0.001826362 | −0.000437739 | −0.000985273 ± 0.000739391 | 0/0/3 |
| terminal | none | +0.000831080 | −0.002221256 | −0.000419961 | −0.000603379 ± 0.001534412 | 1/0/2 |
| terminal | shuffled | +0.001989474 | −0.000855551 | +0.000673409 | +0.000602444 ± 0.001423839 | 2/0/1 |
| terminal | generic | +0.001591012 | −0.001826362 | +0.000329082 | +0.000031244 ± 0.001728045 | 2/0/1 |

best 的绝对等记录 AP：none `0.358155852`、physical `0.352975566`、shuffled `0.353279126`、generic `0.353960839`。physical−none 在两个测试记录分别也都是三种子负值；physical−generic 的单记录种子符号有混合，不能将等记录的3/3负值扩写为每个记录每个种子都为负。

best 是正常 validation MSE 选择，terminal 固定 U8000。seed2021 四方法 best 均7800，seed3021 均8000；seed4021 的 none best7400，三种 prior best7600。因此不能把两个分支当成两次独立重复，也不能将 best 对比解释为严格相同更新时刻的比较。

| 方法 | terminal−best 等记录AP，均值 ± 样本SD | 三种子差值 |
|---|---:|---|
| none | −0.004943812 ± 0.004371459 | −0.008298154 / 0 / −0.006533282 |
| physical | −0.000366904 ± 0.006061910 | −0.006603933 / 0 / +0.005503220 |
| shuffled | −0.001272908 ± 0.006935983 | −0.008757183 / 0 / +0.004938458 |
| generic | −0.001383421 ± 0.006916093 | −0.008886662 / 0 / +0.004736399 |

这些零值来自 seed3021 的 best 与 terminal 相同 checkpoint，已完整保留。选择敏感性足以影响小配对差的符号，故不支持稳定优越性的表述。

## 正常选择、密度及图诊断

[正常选择审核](NORMAL_SELECTION_REVIEW.md)保留 physical λ0.02 的正常 T-MSE 选择与 generic λ0.005 的固定五档密度匹配；unpenalized pilot 为原 L256/U2000 参考。汇总保留全部8个 prior pilot 和1个原无先验参考，无新网格或后续调参。

正式密度不是沿用 pilot 标签：从各正常 `graph.json` 的 train1/train2 矩阵等记录平均重新计算全部812条非对角边，核对完整期望矩阵、密度、行度和14,616条配对边差（2选择 × 3种子 × 3对照 × 812）。20份唯一图矩阵承载24个身份/选择单元，因为 seed3021 的两选择相同。physical/shuffled 各标260条惩罚边，generic 为812条；豁免边仍保留在差异诊断中。

| 选择 | 种子 | physical 密度 | generic 密度 | 绝对差 |
|---|---:|---:|---:|---:|
| best | 2021 | 0.496187694417 | 0.496344806509 | 0.000157112092 |
| best | 3021 | 0.496283598043 | 0.496244598103 | 0.000038999941 |
| best | 4021 | 0.496218108997 | 0.496227885331 | 0.000009776333 |
| terminal | 2021 | 0.496143243253 | 0.496293770021 | 0.000150526768 |
| terminal | 3021 | 0.496283598043 | 0.496244598103 | 0.000038999941 |
| terminal | 4021 | 0.496126725174 | 0.496127686219 | 0.000000961045 |

六项均满足冻结的绝对容差0.005。该标签只匹配全局平均期望密度，不意味着每条边、每行度、惩罚集合或模型行为相同。`row_degree_min/max` 包含固定为1的对角线；812边密度排除对角线，二者不可混算。矩阵差异不构成因果图恢复证据。

best 的正常 MSE 配对均值 physical−none 为 `−8.1619811e−6`（两个种子降低、一个升高），physical−shuffled 为 `+8.3197495e−6`，physical−generic 为 `+4.9408993e−6`，后二者三个种子均升高。正常 MSE 差很小，不能据此宣称显著改善，也不能从较低正常 MSE 推导攻击检测提高。

## 及时性、正常负担与零结果

下表为 report-q95 的三种子均值。及时事件分母固定52；正常负担先在种子内合并 train3/4 的计数与暴露时长/报告数，再跨种子平均，未对两个记录的每小时率简单等权。正常报警负担不是按攻击结果匹配的共同操作点。

| 选择 | 方法 | R | 及时事件/52 | 正常新episode/h | 正常阳性报告比例 |
|---|---|---:|---:|---:|---:|
| best | none | 128 | 28.000 | 0.882877 | 4.598155% |
| best | physical | 128 | 27.333 | 0.864329 | 4.453228% |
| best | none | 256 | 11.333 | 0.619497 | 4.946067% |
| best | physical | 256 | 11.333 | 0.545306 | 4.419890% |
| terminal | none | 128 | 28.000 | 0.886586 | 4.690382% |
| terminal | physical | 128 | 27.667 | 0.897715 | 4.716733% |
| terminal | none | 256 | 10.333 | 0.612078 | 5.261773% |
| terminal | physical | 256 | 10.000 | 0.567564 | 4.893449% |

best 下 physical−none 的及时事件差为 R128 `[0,−1,−1]`、R256 `[0,0,0]`。terminal 下分别为 `[0,−1,0]`、`[−1,0,0]`。降低某些正常负担没有伴随稳定的及时性收益。shuffled/generic、迁移 point-q99 以及其余 report quantiles 的全部表和配对差也均验算保留，不能只选择有利的周期或阈值。

直接定位亦保留失败：best 的 physical 在 R128、R256 的及时 Top1 均为 `[0,1,1]/13`，对应 none 均 `[1,1,1]/13`；terminal 的 physical 两周期均 `[1,1,1]/13`。不能把少量命中或 checkpoint 间变化描述为稳定定位优势。事件覆盖率、迟报和完整分母优先于仅在已检出事件上计算的条件成功率。

## 可写结论与原始证据

可写：在此预定 B29/frequency、三种子和两个 HAI 测试记录上，正常选择且全局密度匹配的软物理分组先验没有显示稳定的 AP、及时报警或直接定位收益；best 的主要 AP 对比为负，terminal 的小差异符号不稳定。保留正常 MSE、报警负担、全部零/负值和 checkpoint 敏感性；不扩大到其他先验、其他装置或因果结构恢复。

- [原始 best 评价收据](evaluation-complete/enhancement-v1/prior/evaluation-best/evaluation_receipt.json)：`f77ea0e7814a9ecc361c1fe9819c1e9ace4528777533f1c10647a3085d657bc1`。
- [原始 terminal 评价收据](evaluation-complete/enhancement-v1/prior/evaluation-terminal/evaluation_receipt.json)：`445f4e8b255f099a334c0dc3af45715bea065edda15e0f85bec11d0ffc6dd2cc`。
- [完整汇总与19份产物收据](summary-complete/enhancement-v1/prior/summary/receipt.json)：`b4bb832665944aef7a9845a2ea2733ac1853c91f413314011527fd29345c7448`。
- [原始配对AP表](summary-complete/enhancement-v1/prior/summary/point_contrasts.csv)、[配对统计表](summary-complete/enhancement-v1/prior/summary/point_contrast_summary.csv)、[正常诊断表](summary-complete/enhancement-v1/prior/summary/normal_diagnostics.csv)、[全部报告表](summary-complete/enhancement-v1/prior/summary/report_metrics.csv)、[期望边差](summary-complete/enhancement-v1/prior/summary/edge_differences.csv)均保持原字节。
- [冻结物理协议](../../PHYSICAL_PROTOCOL.md)与[增强评价协议](../../SECONDARY_INFERENCE.md)定义选择、密度和报告口径；本补充复核不改变协议。
