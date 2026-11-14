# Poster 证据与答辩索引

科学证据固定为 `1ab0298cfbfc9c17f6b7f8e5c2f790445873e821`。本次仅选择、核对已有证据，没有新增训练。主线见 [POSTER_NARRATIVE.md](POSTER_NARRATIVE.md)。

[Issue #3 补充](https://github.com/LiYian2/DataMiningProject/issues/3#issuecomment-6877983406) 已发布。文案经独立 subagent 润色，发布后已与最终稿逐字核对。

## 三图的最小图注与来源

| 图 | 可直接改写的英文图注 | 证据 |
| --- | --- | --- |
| 1 | Same synthetic test windows; whole-window AP, 50% anomalies, three paired seeds. A tests linear identifiability. B compares CATCH target views with a known graph, fixed target statistics and 1,280 updates per fit. | [summary.csv](../../experiments/issue4/evidence/synthetic-13911960/summary.csv)、[budget_pairs.csv](../../experiments/issue4/evidence/synthetic-13911960/budget_pairs.csv)、[预算总结](../../experiments/issue4/SYNTHETIC_RESULTS.md) |
| 2 | HAI, two previously examined records; 15 targets, 50 input slots, frequency-mask procedure fixed; three paired training seeds. ΔAP is real minus copy on the 0–1 scale. Table uses real inputs; alarm metrics use normal-only q99. False episodes are per labelled-normal hour; coverage averages 14/38 events. | [冻结设计](../../experiments/issue4/INDUSTRIAL_PROTOCOL.md)、[逐种子效应](../../experiments/issue4/evidence/industrial-v1/evaluation/contrasts.csv)、[绝对指标](../../experiments/issue4/evidence/industrial-v1/evaluation/cells.csv) |
| 3 | Original reference checkpoint; q99; 2,048-second reporting grid; common 1,920-point warmup; all 52 events. Ceiling assumes perfect scores. Test2 times use the audited row mapping. | [报告时钟结果](../../experiments/operating_envelope/RESULTS.md)、[原表](../../experiments/operating_envelope/evidence/run-v2/summary.csv)、[时间对齐](../../experiments/hai/TEST2_ALIGNMENT_ADDENDUM.md) |

图 1 的控制行筛选 `family=relation_flip`，线性模型 `form=score`；神经主评分筛选 `form=joint`。本轮线性控制与神经模型使用相同 fit/test 数组，每个种子、条件包含 2,048 个正常测试窗及其配对异常。正、负同号条件各自保留；图中的同号简写是两者均为 AP=1。正常 MSE 来自验证集，AP 来自测试集。

图 1 的固定图、固定目标统计和 1,280 次更新只描述神经干预。分频段线性回归与共享回归的参数量、评分及条件信息有区别。两者负责检验构造中的可识别性。

图 2 的四格都重新训练，选模和阈值仅用正常数据。全部 checkpoint 和阈值在攻击推断前冻结，预测文件在载入标签前封存。图上三个种子描述训练变异，数据仍是两份已观察工业记录。AP 独立于阈值，单位为 0–1；事件覆盖保留漏检事件。在线 report 的效应图以 AP 百分点表达，相同效应等于这里的差值乘 100。

## 答辩需要随时可定位的证据

| 可能的问题 | 直接回答 | 证据 |
| --- | --- | --- |
| 复现是否可靠？ | SWaT score ROC-AUC 为 0.34666±0.00123，论文参考 0.345。发布 label 配置及共同阈值对照分别保留。 | [SWaT 原始证据](../../experiments/swat/evidence/README.md) |
| 隐藏组是否只是多训练了？ | 最新敏感性检验两臂均为 1,280 次更新、终点权重，九个种子×关系组合方向一致。 | [训练账本](../../experiments/issue4/evidence/synthetic-13911960/training.csv) |
| 隐藏后还有目标副本泄漏吗？ | 工业组在归一化与 FFT 前去掉目标及直接副本；全隐藏模型通过逐目标替换不变性检查，基础字段额外精确副本已核查。 | [协议](../../experiments/issue4/INDUSTRIAL_PROTOCOL.md)、[副本审计](../../experiments/issue4/evidence/slot-audit-13912350/receipt.json) |
| AP=1 是因为良性变化也被报警吗？ | 本轮保留正常与三类良性变换。神经模型正常/良性报警比例为 4.25%–6.30%；隐藏臂最大配对新增良性报警比例为 4.25%。 | [合成结果](../../experiments/issue4/SYNTHETIC_RESULTS.md)、[完整指标](../../experiments/issue4/evidence/synthetic-13911960/metrics.csv) |
| 分频率掩码一定更好吗？ | 合成正对照支持频段关系信息的价值。旧 frequency/shared 工业对照的 AP 交互在两记录均为两正一负；共享两个伙伴的构造对照也可成功。 | [C3 三种子](../../experiments/repeatability/RESULTS.md)、[伙伴对照](../../experiments/relation_followup/PARTNER_RESULTS.md) |
| test2 三个正交互是否说明控制字段有效？ | 种子 3021 的可见/隐藏 real−copy 为 −0.00145/−0.00036。正交互在这里表示负效应减小。 | [逐种子对比](../../experiments/issue4/evidence/industrial-v1/evaluation/contrasts.csv) |
| 当前 real3 是否都高度冗余？ | 三字段相对 base29 的正常 R² 范围约为 −0.010–0.092、0.734–0.843、0.907–0.969。旧 18/21 是另一组字段。 | [当前字段表](../../experiments/issue4/evidence/field-review-13912325/controller_periods.csv) |
| 为什么离线 33/52，旧文档为 34/52？ | 时钟比较统一排除前 1,920 个暖机点，暖机内事件仍计入 52 分母；旧完整支持结果保留。 | [时钟范围说明](../../experiments/operating_envelope/RESULTS.md) |
| 更频繁报告有帮助吗？ | 原 q99 的 128 秒方案及时数 25/52，最大正常点 FPR 2.6184%，未通过预设 2% 门槛。0.5% 预算得到 21/52、0.8942%，仍待独立数据确认。 | [完整五档预算](../../experiments/operating_envelope/RESULTS.md) |
| 推断计算是否才是延迟来源？ | A40 单次释放中位耗时约 7.64/7.50 ms；128 秒方案调用频率为 16 倍。该测量不包含网络、磁盘及人工响应。 | [计时和数据核查](../../experiments/issue4/DATA_FEASIBILITY.md) |
| 能否进一步推荐检查变量？ | 新工业隐藏组每个种子报告时刻 Top-1 均为 0/13。另有固定原 CATCH 报警下的 LOO fit-RMS，报告时刻 2/13、及时且正确 1/13。 | [新检索结果](../../experiments/issue4/evidence/industrial-v1/evaluation/retrieval.csv)、[固定报警病例](../../experiments/inspection_cases/RESULTS.md) |
| 独立验证做到哪一步？ | 算术、源文件与报告重放已核查；未找到冻结输入兼容的未观察工业记录。成员人工独立复跑仍需单列。 | [算术核查](../../experiments/issue4/evidence/industrial-v1/evaluation/arithmetic_audit.json)、[复跑说明](../../experiments/issue4/RUNBOOK.md) |

## 独立讨论形成的选择

叙事审阅者建议把“关系信息→残差→报警”贯穿全图。证据审阅者要求保留同号正对照、两份工业记录及逐种子效应。沟通审阅者提出使用本轮同数据的 Ridge 控制，减少历史协议切换。

交叉讨论后，三人同意把线性正对照和神经干预合成图 1，把工业对照作为最大证据块，将时钟压缩为窄条。原方案中的 18/21、交互均值表、128 秒预算曲线和定位数据移至 report/Q&A。时钟的三个量改为并列卡，避免嵌套漏斗误读。

登录后又由叙事与证据审阅者分别核对当前 Google Docs report。两者确认新结果已纳入正文及 A8，建议保留 §4.3.2 的一句初始发现、以控制观测为标题中心，并分别注明最新合成控制与旧 A2 的数值来源。§4.3.6 的报告时钟措辞建议见[衔接说明](POSTER_NARRATIVE.md#5-与当前-report-的衔接)。这些取舍保留支撑主结论的对照，也为答辩保存完整证据。

本次审阅的在线报告导出快照日期为 2026-11-14，Markdown SHA256 为 `693d5a7e231bac325a58a5b31673b3e7cd7c22ac44d47ed7d4e1fec6a5ea04d4`。该值标识本次读取的文本快照；后续协作修改可能改变在线内容。
