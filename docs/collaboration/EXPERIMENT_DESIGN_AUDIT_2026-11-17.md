# CATCH 实验设置审阅：哪些选择需要重新论证

审阅日期：2026-11-17。基准：本地父仓库 `6c24ddc`、CATCH `26ca0ae`。已读取用户指定聊天 `01a1d0d9-4bc7-7501-920b-62dbe5c7909a` 的三个历史回合，核对当前实验协议、实现和小型结果。没有重跑模型、访问 HPC、修改既有实验或在线报告。本次不把本地 10 月 31 日 Report.md 当作在线报告的当前版本。

后续说明：用户要求从 proposal 和任务定义重新设计实验，新方案见 [实验重设计](EXPERIMENT_REDESIGN_2026-11-17.md)，不按本清单机械重跑全部旧分支。已核对用户提供的官方最新仓库：**逐窗口、逐通道 RevIN 是上游原生行为**，D08 是其对当前任务的适用性问题，不应与本项目人为补零归为一类。仅设置 `revin=0` 不会关闭官方模型的 RevIN。论文/代码差异另见 [实现合同](CATCH_PAPER_CODE_CONTRACT_2026-11-17.md)。

这份审阅检查**设置是否适合所问的科学问题**。源代码冻结、算术重放和完整记录保证实验可追溯，但不能单独证明选择合理。以下 30 项包含实质性的设计风险、需要补充对照的问题，以及只需收窄表述的历史约定；它们不是 30 个已证实的代码错误，也不是 30 项必须重跑的任务。

优先级：**A** 会直接影响当前主表或核心解释，应优先决定是否补对照；**B** 影响机制解释或外推范围，按准备保留的主张决定；**C** 主要需要统一定义、说明或降为补充材料。每项都把已经确认的事实与尚未证实的后果分开。

**一、输入、结构与训练**

**D01 · A：为什么只有 32 个有效输入，却仍补到 50 个槽？**

- 已核实：50 来自早期 base29＋21 个 End 字段。C3/M6/issue4 只增加 3 个字段，仍保留 18 个零槽；zero 对照为 21 个零槽，早期 pure-target 对照甚至为 35 个零槽。CATCH 的通道数来自配置，并不要求 50。
- 问题：零槽没有从注意力、mask generator 或 all-token contrastive loss 中排除。零输入还会经过带偏置的 embedding/QKV 层；“数值为零”不等于“这个节点不存在”。等宽可以控制一种结构差异，但不能证明占位符无害。
- 建议：先比较有效 32 通道与旧 50 槽表示，保留其余训练规则；若要回答新增观测的实际价值，再采用自然的 base29 与 base29＋real3 比较，并明确小幅参数差。不要把去掉零槽和更换全部训练配置一次性混在一起。**需要新拟合才能判断污染程度；代码只能确认它不是无效占位。**
- 证据：[输入沿革](../../experiments/completion/EXPERIMENT_CONTRACTS.md)、[工业协议](../../experiments/issue4/INDUSTRIAL_PROTOCOL.md)、[可变通道模型](../../CATCH/ts_benchmark/baselines/catch/models/CATCH_model.py)、[辅助损失](../../CATCH/ts_benchmark/baselines/catch/utils/ch_discover_loss.py)。

**D02 · A：为什么“没有新增信息”要由前三个目标的精确副本代表？**

- 已核实：copy3 固定复制目标 0–2，即 FCV01Z/FCV02Z/FCV03Z；不匹配 real3 的物理类型、频谱或自相关。hidden-copy 在预测这三个目标时再删其副本，其他目标视图保留这些副本。
- 问题：real−copy 同时改变独立信息、节点重复、输入统计及目标依赖的有效槽数。精确副本不增加 Shannon 信息，却可能改变优化与注意力权重；它不是“什么也没加”的中性基线。最新工业四格没有自然的无附加字段组。
- 建议：将 base-only 设为主要参照，copy 保留为冗余压力对照；必要时再使用预先指定、保持时序统计但破坏对齐的控制。副本随原目标同步扰动、隐藏时一起删除本身是正确做法，不应撤销。
- 证据：[四格定义](../../experiments/evidence_paths/FACTORIAL_PROTOCOL.md)、[实际复制与隐藏](../../experiments/issue4/views.py)。

**D03 · A：只评分 15 个目标，为什么辅助目标仍涉及全部 50 个 token？**

- 已核实：R50/C3/M6 的重构项只含 T15，但 contrastive loss 仍对 50 节点及其边求和/归一化。strict-independent 只限制前向 attention，保留共享权重及全通道辅助损失。
- 问题：新增或删除 context 会改变训练梯度，不仅改变可供预测的信息。独立掩码组仍可能受到其他通道的训练影响；不能把它解释为 15 个独立训练的单变量模型，或纯粹隔离跨通道学习的基线。
- 建议：至少排除纯 padding 的辅助损失贡献。若需要区分“输入信息收益”与“辅助训练收益”，再增加匹配的辅助损失控制。只讨论该完整训练方案时，可保留原对照，但应换成准确的控制名称。
- 证据：[M6 协议](../../experiments/completion/MASK_PROTOCOL.md)、[损失实现](../../CATCH/ts_benchmark/baselines/catch/utils/ch_discover_loss.py)、[训练实现](../../experiments/issue4/views.py)。

**D04 · A：研究频率关系，却修改了原论文的关系学习优化方式。**

- 已核实：工业控制组每个 batch 同时更新 backbone 和 mask，采用固定学习率；原论文使用 bi-level 优化。还使用严格 `-inf` attention 屏蔽，区别于原来的有限 sentinel。稳定 `[a,-a]` sampler 则有代数等价的数值修复依据，不能把这几项视为同类改动。
- 问题：这些设置可以构成有效的内部消融，但“频率关系帮助很小”究竟属于 CATCH 还是改过的训练方式，尚未隔离。原论文自己把去掉 bi-level 单列为消融，因此该改动不是无关实现细节。
- 建议：若要评价原 CATCH 的机制，加一个相同数据和目标上的原生优化桥接组；否则统一称为 controlled CATCH variant，并把结论限定在它上面。
- 证据：[版本边界](../../experiments/completion/EXPERIMENT_CONTRACTS.md)、[实际 optimizer](../../experiments/issue4/views.py)、[原训练实现](../../CATCH/ts_benchmark/baselines/catch/CATCH.py)、[原论文 §3.4、Table 3](https://arxiv.org/html/2410.12261v5)。

**D05 · B：为什么这个工业小任务要使用约 3.87 亿参数？**

- 已核实：主模型有 386,726,720 个实例化参数，训练每轮 3,042 个高度重叠窗口。按配置和 Linear 层公式计算，两个 Flatten_Head 合计 361,152,000 参数，约 93.39%。
- 问题：大部分容量用于长窗重构，而问题关注额外三个观测和关系机制。容量与自重构捷径可能主导结果；目前没有工业任务中更紧凑架构的必要性比较。该参数量不证明过拟合，但值得解释。
- 建议：把继承官方 SWaT backbone 的历史理由与工业任务需要分开。若重设主实验，采用预先固定的紧凑配置并保留一个原模型锚点。**去掉 18 个零槽只会减少当前 mask generator 的 9,216 个参数，并不会把 3.87 亿参数问题一并解决。**
- 证据：[backbone 配置](../../experiments/reproduce/backbone_config.json)、[Flatten_Head](../../CATCH/ts_benchmark/baselines/catch/models/CATCH_model.py)、[训练合同](../../experiments/completion/EXPERIMENT_CONTRACTS.md)。

**D06 · A：12 epochs / 1,152 updates 的充分性尚未建立。**

- 已核实：issue4 的 12 格都完成相同步数，但选中的 epoch 从 2 到 12。seed3021 的 visible-real/copy 均选择最后一轮；第 11→12 轮验证 MSE 分别下降 20.43% / 19.93%。训练曲线也存在波动。
- 问题：这证明预算一致，不能证明各组达到可比较的训练充分程度。最后一轮下降本身也不证明继续训练一定有利；它使“模型本身学不到”的强解释缺少依据。
- 建议：用正常数据决定统一的更充分上限/平台规则，并保存共同更新数检查点；分开报告预算匹配与验证选模结果。先做训练诊断再扩展全矩阵，不能按测试 AP 选择停止点。
- 证据：[visible-real 曲线](../../experiments/issue4/evidence/industrial-v1/fits/3021/visible-real/history.csv)、[visible-copy 曲线](../../experiments/issue4/evidence/industrial-v1/fits/3021/visible-copy/history.csv)、[工业拟合目录](../../experiments/issue4/evidence/industrial-v1/fits)。

**D07 · A：隐藏目标后，该目标自己的 learned-mask 查询行退化为随机半开。**

- 已核实的代码推论：issue4 在 RevIN/FFT 前把目标置零；目标 RevIN 固定为 mean=0、std=1，故其 FFT patch 为零。mask generator 是 `Linear(..., bias=False)`，所以这一行 logits 永远为零；`[a,-a]` Gumbel sampler 对非自身边给出 0.5 的保留概率，自身边强制为 1。训练权重无法让这行零输入产生频段特异的概率。
- 问题：隐藏解决了自身输入访问，却同时让被预测目标失去内容驱动的邻居选择。工业 hidden 结果因此包含这个特定接口的限制。它不意味着整个网络没有利用其他通道，也不推翻内部 visible/hidden 效应；但不能把它当作充分实现的条件预测器。
- 建议：优先验证一个可识别目标且不泄露目标值的查询方式，例如目标 ID/掩码 token，或不依赖目标内容的关系查询，并配置匹配可见组。历史 SI4 已试过身份/状态且未通过其旧数字扰动门槛；这不等于当前 real3 工业矩阵已经验证该接口。
- 证据：[hidden 输入构造](../../experiments/issue4/views.py)、[目标统计替换](../../experiments/evidence_paths/target_paths.py)、[无偏置 generator](../../CATCH/ts_benchmark/baselines/catch/layers/channel_mask.py)、[受控 sampler](../../experiments/context/trained_mask_model.py)、[SI4 结果](../../experiments/state_identity/RESULTS.md)。

**D08 · A：希望控制观测提供工况信息，却先删除其他通道的窗口均值和尺度。**

- 已核实：最新工业两臂只固定被预测目标的 RevIN；所有伙伴和控制字段仍使用自己的窗口统计做 RevIN。pressure/temperature 等绝对工况信息可能由此被去除，未作为显式状态输入返还给目标预测器。
- 问题：若研究动机是“控制信号帮助解释正常操作水平”，当前接口不一定保留关键解释变量。此设计可以测试归一化后形状信息，不能直接说明原始控制观测价值小。
- 建议：先明确研究额外信号的绝对状态还是波形关系。必要时用完整配对组检验可见 context 的 fit-only scaling 或显式状态；不能只给隐藏组额外信息。已有 SI4 不是当前三字段对照的替代。
- 证据：[工业协议](../../experiments/issue4/INDUSTRIAL_PROTOCOL.md)、[TargetPaths](../../experiments/evidence_paths/target_paths.py)、[历史状态诊断](../../experiments/state_identity/RESULTS.md)。

**D09 · B：为什么每例只训练一个目标，评分却要 15 个视图？**

- 已核实：issue4 的四格均从头训练，且公平地使用同一 selected-target loss 与 15-view 评分。因此四格内部不是“只给隐藏组更多算力”。但它与旧 full-T15 单次前向模型的目标暴露次数、梯度方差、函数及推断成本均不同。
- 问题：相同 1,152 次更新不能表示与旧参考相同的有效监督量。原参考约 7.5 ms 的计时也不能用于这个新模型。
- 建议：若要把新表接到“原 CATCH 的改进”上，需要 native/full-target 到 selected-target 的桥接，以及实际 15-view 成本。仅保留四格内部结论时可解释，无需为此把整个实验重做。
- 证据：[工业训练与推断](../../experiments/issue4/industrial.py)、[视图实现](../../experiments/issue4/views.py)、[原参考计时范围](../../experiments/issue4/DATA_FEASIBILITY.md)。

**D10 · B：用最低正常 MSE 选模，足以评价关系异常检测吗？**

- 已核实：工业各组按正常验证 MSE 选 checkpoint。项目的核心合成结果恰好显示，正常重构更准确可以伴随更差的异常可分性。TIME 为工业主评分，合成主评分为 time＋0.05 frequency；历史频率项使用残差 FFT 幅值，时间项使用平方残差。
- 问题：正常 MSE 是合理的无监督选模规则，但不是检测质量的已验证代理。不同组可能在该选择规则下被系统性偏好；固定 0.05 源于上游，也不证明适合改变后的目标/窗口/残差尺度。
- 建议：不在旧攻击上挑最高 AP epoch。可以在正常数据确定训练策略后，预先保存相同更新数的敏感性检查点，并把 TIME/FREQUENCY/JOINT、残差尺度和聚合方式明确分开。保留该规则时，结论必须包括“在此选模与评分规则下”。
- 证据：[工业协议](../../experiments/issue4/INDUSTRIAL_PROTOCOL.md)、[等预算合成结果](../../experiments/issue4/SYNTHETIC_RESULTS.md)、[评分定义](../../experiments/context/SCORING_ABLATION_PROTOCOL.md)。

**D11 · B：frequency/shared 是否只差“能否随频段变化”？**

- 已核实：shared 先跨 patch 平均 logits，再抽一个 mask 广播；frequency 分别抽样。它们共享名义参数及随机数消费，但没有在当前 C3 中匹配预期边密度、每行度数和 mask 方差。
- 问题：平均 logits、概率非线性及共享抽样会一起改变有效连接和正则化。结果可评价这两种完整实现；不能把差值全部归因于频率特异性。随机产生的 patch 差异也不等于学到了有意义的频率关系。
- 建议：只有准备保留“频率特异本身带来收益/无益”时，才补连接预算控制和 learned-probability 诊断；如果只比较固定实现，准确限定即可。latest issue4 固定频率模式，本身不检验此因果问题。
- 证据：[mask 实现](../../experiments/context/trained_mask_model.py)、[C3 协议](../../experiments/evidence_paths/FACTORIAL_PROTOCOL.md)、[issue4 结论范围](../../experiments/issue4/RESULTS.md)。

**D12 · B：为什么是这三个 real3 字段，并且必须一起加入？**

- 已核实：压力 DM-PWIT-03、加热指令 DM-HT01-D、温度 DM-TWIT-04 有正常信息审计和物理名称依据，不是完全随意选的。压力 fit SD 仅约 0.001531 bar；三字段的可预测程度不同，也不是早期 21 字段的三个例外。
- 问题：低可预测性未必是额外有效信息，可能包含微小噪声；同步 timestamp 不证明工艺因果时滞为零。固定三字段整体对照不能回答哪一类控制信息有用，或推广到全部 HAIEnd。
- 建议：把物理预期、尺度、可用时间和已知派生路径写清楚。若确实要扩展结论，再做正常数据驱动、预先限定的分字段/时滞对照；不要在既有攻击结果上搜索最佳子集。
- 证据：[三字段动机](../../experiments/evidence_paths/CONTEXT_PROTOCOL.md)、[字段实测表](../../experiments/issue4/evidence/field-review-13912325/controller_periods.csv)、[HAI 官方说明](https://github.com/icsdataset/hai#hai-dataset)。

**二、任务、报警与验证**

**D13 · A：为什么 HAI 也使用 2,048 点窗口？**

- 已核实：1 Hz 下为 34 分 8 秒，沿用 SWaT-score 骨干。当前 52 个标签事件中 51 个短于窗口，事件时长中位数为 132.5 秒，范围 56–2,052 秒。此统计由固定事件表直接计算。
- 问题：频谱分辨率、重构容量和短事件稀释均受窗口影响，而当前工业配置缺少工艺时间尺度上的选择依据。长窗可以提供有用历史，不能单凭事件短就认定长窗错误；但它需要独立动机。
- 建议：先给出所需历史和目标报警时限，再考虑一项有限的短窗敏感性检验。改窗口同时改变 Flatten_Head 参数量，需报告容量差，不能称为纯时间尺度消融。
- 证据：[实际配置](../../experiments/reproduce/backbone_config.json)、[52 事件表](../../experiments/reproduce/attack_assets/event_eligibility.csv)、[模型头](../../CATCH/ts_benchmark/baselines/catch/models/CATCH_model.py)。

**D14 · A：为什么把 2,048 点输入窗直接变成 2,048 秒报告周期？**

- 已核实：旧离线非重叠窗到末尾才释放分数；2/52 实际及时、5/52 完美分数上限均是这个报告合同的结果。之后已有每 128 秒滚动报告实验，动机是约两分钟的更新预算。
- 问题：输入历史长度不强制等于报告周期。把非常慢的批处理当作现实系统默认值，会使教授质疑时钟结论的实际增量。128 秒也只有工程预算理由，还没有操作员响应要求或系统约束支撑；推断耗时不是 2,048 秒的来源。
- 建议：把旧时钟结果保留为离线部署误读的诊断。实际检测主表应先规定可接受报告周期，再比较模型；不需要仅为再次证明“34 分钟太慢”重训。
- 证据：[stream 设计](../../experiments/triage/STREAM_PROTOCOL.md)、[时钟结果](../../experiments/operating_envelope/RESULTS.md)、[计时](../../experiments/issue4/DATA_FEASIBILITY.md)。

**D15 · A：点级 q99 与操作员收到的报警单位不匹配。**

- 已核实：报告只要包含一个越阈点就算阳性。旧 CATCH2048 两个校准期合计只有 32 次报告，其中 22 次阳性，即 68.75%，尽管点 FPR 约 1%。
- 问题：若目标是可用报警，点误报预算不能直接表示报告误报预算。报告间隔不同，这个差别更明显。“正常点 FPR 小于 2%”也不自动表示人工可承受。
- 建议：先决定一次报警是点、释放批次还是持续事件，再按该单位校准、报告次数/持续时间/延迟。使用现有分数通常可以先做分析；报告级极低误报率需要更多正常报告样本。
- 证据：[点误报与报告误报](../../experiments/operating_envelope/RESULTS.md)、[指标合同](../../experiments/operating_envelope/PROTOCOL.md)。

**D16 · B：校准时段与 PASS/STOP 数值门槛的依据偏工程化。**

- 已核实：R50 pooled calibration 为两个 32,768 点时段，即各 16 个完整窗；不同正常期分布已有明显差异。历史候选使用 FPR≤2%、覆盖增加 5/10/20 个百分点、MSE≤1.05×reference 等不同规则。
- 问题：65,536 个高度相关点不能视为同数独立尾部样本；pooled q99 也可能掩盖各工况的差异。事前冻结避免事后改规则，但不说明 2% 或 20pp 是工业损失函数、统计显著性或自然科学分界。
- 建议：解释门槛如何来自应用需求；否则保留连续指标，把 STOP 解释为该轮资源/候选决策。增加时段级校准诊断优先于反复更换阈值，不在旧测试上选最漂亮的预算点。
- 证据：[数据划分](../../experiments/completion/EXPERIMENT_CONTRACTS.md)、[20pp 门槛](../../experiments/evidence_paths/PATH_PROTOCOL.md)、[先验门槛](../../experiments/completion/LOOP_PROTOCOL.md)。

**D17 · A：多轮修改以后，已经没有未观察的工业确认集。**

- 已核实：test1/test2 都已用于多轮开发；train4 曾作为一次正常迁移确认，后来也用于探索。HAI 与 HAIEnd 是同次实验的同步观测；三个训练 seed 不改变攻击数据。最新核查未找到直接兼容冻结输入的未观察记录。
- 问题：本轮先冻结权重、再读取标签是正确实践，却不能消除前几轮结果影响研究方向产生的适应性。更换种子或重放原表不能支持独立泛化。
- 建议：描述性研究可以保留所有结果。若准备主张改动提升真实工业检测，应先解决新记录/新版本字段映射，或预先确定独立工况，再固定最终方案确认；这比追加旧数据种子更有价值。
- 证据：[最新数据可行性](../../experiments/issue4/DATA_FEASIBILITY.md)、[最新结果](../../experiments/issue4/RESULTS.md)、[HAI/HAIEnd 同步采集](https://github.com/icsdataset/hai#hai-dataset)。

**D18 · B：CATCH、LOO、GDN、PCA/IF 的信息条件不一致。**

- 已核实：CATCH 可使用当前目标及完整窗；LOO29 使用同刻其余 28 个输入；GDN 用前 5 点预测；部分 PCA/IF 只看 15 个目标，CATCH 则看 base29 或额外 End。输入、时间访问、目标函数和算力都不同。
- 问题：这种比较可以回答不同现成方案的实际取舍，但不能仅根据优劣归因于深度、图或频率结构。普通 contemporaneous LOO 在同刻数据到齐时可以使用，不能简单因其“非预测未来”就认定不可部署。
- 建议：若要解释结构，增加相同信息条件的简单基线，尤其 real3 下的 target-excluding Ridge；若评价实际应用，统一报告周期和误报单位即可，不必机械要求参数完全相等。
- 证据：[跨族合同表](../../experiments/completion/EXPERIMENT_CONTRACTS.md)、[Ridge 信息实验](../../experiments/evidence_paths/CONTEXT_PROTOCOL.md)。

**D19 · B：不确定性覆盖不足，且各表的重复范围不同。**

- 已核实：C3 real−copy 和 issue4 四格有三种子；M6 real−zero、LP 等仍单种子。工业两个记录不是大量独立测试集。Gumbel 在 eval 仍抽样；旧参考已做推断流诊断，但不能替代最新四格的误差评估。
- 问题：微小交互可能落在训练/推断波动范围内；不能把旧参考的 SD 移给新变体，也不能把 M6 与 C3 合成“完整三种子 factorial”。四/八个背景上的数百个扰动也不是数百次独立工业重复。
- 建议：清楚报告重复单位与每格覆盖。先消除结构与任务问题，再决定增加哪些重复；已有结果没有必要为追求整齐全表机械补满所有 seed。
- 证据：[C3 重复](../../experiments/repeatability/RESULTS.md)、[M6](../../experiments/completion/MASK_PROTOCOL.md)、[推断 RNG 合同](../../experiments/evidence_paths/INFERENCE_RNG_PROTOCOL.md)。

**三、合成机制与旧候选**

**D20 · B：相消构造使 pooled Ridge 失败，但不等于共享图必然失败。**

- 已核实：两个等功率频带有相反符号，pooled 系数在总体上抵消；bandwise Ridge 获得真实频带划分，参数也更多。伙伴切换实验中，共享两个伙伴/全连接对照已经可以成功。
- 问题：这是清楚的可识别性反例，不是对任意共享掩码的公平总体否定。CATCH shared mask 仍可有随频率内容变化的 attention，不能直接等同于 pooled 线性系数。
- 建议：保留为机制正控，明确“频段条件关系”与“频段特异连接”的区别；共享并集对照不能从主论证中消失。若主张仅为信息存在，不需重跑。
- 证据：[相消构造](../../experiments/relation_cancellation/PROTOCOL.md)、[共享并集反证](../../experiments/relation_followup/PARTNER_RESULTS.md)。

**D21 · B：合成实验的真实图和固定目标统计，不能直接桥接原生工业 CATCH。**

- 已核实：目标可见性合成任务使用 4 通道、128 点、234,256 参数及已知正确伙伴图；两臂都固定目标统计。工业任务使用学习图和约 3.87 亿参数。旧 visible-fixed 正向 AP 的历史桥接门槛并未全部通过。
- 问题：合成干预内部很干净，但跨到工业时同时变化了图是否已知、归一化、容量和数据分布。它证明该共同条件中的效应，不能唯一解释所有原生 CATCH 失败。
- 建议：按当前有限机制主张展示无需重跑；若要强机制外推，补 native-visible 桥接及去除 oracle 图的控制，并与工业问题分别处理。
- 证据：[合成协议](../../experiments/target_visibility/PROTOCOL.md)、[桥接失败与结论](../../experiments/target_visibility/RESULTS.md)。

**D22 · B：AP=1 对应整窗强翻转、周期信号和 50% 异常比例。**

- 已核实：relation_flip 将某一通道整窗取负，正常/异常成对且各占一半；噪声、频段、长度和周期边界固定，正常 q95 用于阈值召回。工业 AP 则是稀疏事件中的逐点统计，主评分也不同。
- 问题：合成异常大且与构造完全匹配，缺少局部、弱关系破坏、频带不精确及非周期片段等现实难点。1.0 不能按数值大小直接与工业 AP 比较。
- 建议：若只演示“存在一个反例”，现有任务足够；若希望证明适用范围，预先指定少量弱/局部扰动与频带偏移，仍保留原强正控。不要把更多同分布 seed 当作现实性补充。
- 证据：[生成器](../../experiments/relation_cancellation/data.py)、[目标可见性协议](../../experiments/target_visibility/PROTOCOL.md)、[等预算结果](../../experiments/issue4/SYNTHETIC_RESULTS.md)。

**D23 · B：数字扰动的物理解释不足，且多数位于窗口中央。**

- 已核实：旧 atlas/LP 常在四或八个固定背景中央单通道加入 ±3 fit SD，真实 context 不随之演化；存在阀门值越过 0–100 的案例。后续弱偏移、flatline、mean replacement 和 pair/context probes 已扩展，但仍是数字编辑。
- 问题：传感器读数篡改、执行器命令变化、物理过程故障是不同威胁模型。冻结其他物理量可以用于研究读数篡改，却不能自动表示后两者。窗口中央与固定幅度也回避了边界/起始相位差异。
- 建议：按威胁模型命名，区分测量编辑与过程干预；若要模拟真实故障，应定义单位/边界/传播，或补真实事件证据。已有代数不变性检验和合成计数保留，无需为“全通过”反复调扰动。
- 证据：[atlas](../../experiments/observability/PROTOCOL.md)、[LP 实际范围越界](../../experiments/completion/LOOP_FINDINGS.md)、[弱压力测试](../../experiments/next19/LOCALIZATION_STRESS_PROTOCOL.md)。

**D24 · B：soft-loop 先验太温和，失败难以评价物理知识的价值。**

- 已核实：lambda 来自初始两个 batch 的梯度比例规则，known-edge 预期密度仅从 0.499056284 到 0.498859341，变化 −0.019694 个百分点。原主候选和更弱一档失败，未检验强约束。19 个节点的 loop 分组是局部偏好，并非完整因果图。
- 问题：梯度非零证明干预有作用，不证明足以改变结构。一个几乎没有改变连接的正则项失败，不能反驳“物理知识有用”。跨组边也可能代表真实工艺耦合。
- 建议：当前只报告该弱先验未改善。如果仍要以结构先验作为核心问题，先在正常数据上验证期望结构改变，再跑有力度且匹配稀疏度的对照；不应把旧 STOP 改写为强先验结论。
- 证据：[先验设计](../../experiments/completion/LOOP_PROTOCOL.md)、[实际干预量](../../experiments/completion/LOOP_FINDINGS.md)。

**四、定位、时间标签与历史比较**

**D25 · B：15 个目标只覆盖 13 起事件的部分直接攻击对象。**

- 已核实：T15 选择有 boiler/HAIEnd 范围依据，不是随意裁剪；但 52 起事件仅 13 起直接命名了至少一个 T15 通道，且没有事件的全部命名目标都落在 T15。符合直接真值的测量类型只有 PIT01/LIT01/TIT01/TIT03，命令、内部参数、未认证转换字段不进入直接真值。
- 问题：高残差的物理后继可能是有用检查线索，却被直接标签标准判错；直接对象不在候选集合时也不可能推荐正确源头。这是候选空间与任务定义的限制，不是一个能靠多 seed 修复的模型问题。
- 建议：区分“直接测点检索”“受影响变量提示”“根因定位”。只承诺第一项可保留当前指标；要回答更宽的问题，需要语义映射和新的任务/标注，不能简单删除难事件。
- 证据：[目标资格协议](../../experiments/context/ATTACK_ELIGIBILITY_PROTOCOL.md)、[完整资格表](../../experiments/reproduce/attack_assets/event_eligibility.csv)。

**D26 · B：整段事件排名、首报警排名、报告时刻排名回答不同问题。**

- 已核实：早期 ranking 使用已知事件全区间；后续首报警采用 trailing64；最新报告时刻使用 q 时刻的当前 trailing64，q 可能已经晚于事件结束。固定 CATCH 报警后再用 LOO 排名是附加 readout，并未改变检测。
- 问题：整段事件需要事后边界；报告时刻的当前 64 秒可能已不包含原故障。此时低 Top1 可能同时反映延迟、查询目标变化与排序，而非纯粹的定位能力差。
- 建议：先确定操作员是在检查“刚才那次报警的历史证据”还是“此刻最该检查的变量”。两者可以并列报告，不能只改一个 k 或窗口宣称提升；优先用保存残差重新组织评价，不需要先重训。
- 证据：[固定报警检查](../../experiments/inspection_cases/PROTOCOL.md)、[结果](../../experiments/inspection_cases/RESULTS.md)、[最新报告时刻规则](../../experiments/issue4/INDUSTRIAL_PROTOCOL.md)。

**D27 · B：分钟精度标签下，秒级及时计数还受时间映射和网格相位影响。**

- 已核实：test2 的行数、原顺序与逐行分钟一致性已审计，但不能独立认证秒内顺序。旧 q99 的 stream128 及时数，在共同平移 −59/0/+59 秒时为 19/25/27。5/52 时钟上限也条件于当前记录起点和固定释放网格。
- 问题：三种共同平移不是全部可能误差的上下界。还应说明实际部署为何采用该释放相位；不能把某个精确计数解释为脱离记录切分的系统常数。
- 建议：保留当前对齐作主分析，给出分钟级/预定相位敏感性，或取得作者认证。通常需要标签与保存输出分析，不需要重新训练；若移动实际输入窗，则推断也需重算。
- 证据：[对齐审计](../../experiments/hai/TEST2_ALIGNMENT_ADDENDUM.md)、[计时敏感性](../../experiments/operating_envelope/RESULTS.md)。

**D28 · C：8 点、1,920 点暖机与整窗截尾是比较约定，不是统一原始任务。**

- 已核实：8 点源于历史 GDN 的 5 点输入＋3 个误差历史；1,920 点源于 2,048 历史窗每次释放最新 128 点。旧攻击前缀截取到完整窗口，截尾中无已标注攻击。原 34/52 与统一暖机后的 33/52 因此不同。
- 问题：这些约定有实现理由，但将它们带到不再需要相应基线的新表中，会增加理解负担；正常尾部的删除也会影响 FPR 分母。共同暖机使 LOO 暂时失去本可更早使用的样本，属于匹配比较，而非其原生能力。
- 建议：主表固定一套支持并列出排除数量；部署比较可另给各方法自然启动结果。这里主要需要说明/重算，不是补训练。
- 证据：[8 点来源](../../experiments/relations/ATTACK_PROTOCOL.md)、[1,920 点来源](../../experiments/triage/STREAM_PROTOCOL.md)、[时钟表](../../experiments/operating_envelope/RESULTS.md)。

**D29 · B：SWaT 的两套发布配置和共同校准不宜混作一个主结果。**

- 已核实：score 采用 2,048 窗/3 epochs，label 采用 192 窗/5 epochs；label 阈值使用训练＋测试分数分布，score 的官方复现保留未覆盖尾部补零。共同操作比较已单独建立，但其正常 calibration 与选 checkpoint 的 validation 重叠。
- 问题：官方协议复现本身可成立；但不同配置的 AUC 与 affiliation F1 不能说明同一个冻结模型同时具有这两种性质。重叠校准也不能被说成独立的校准验证。
- 建议：保留官方复现为单独表，实际报警结论只用统一协议。只有把 SWaT 操作性能作为主要确认结果时，才值得补独立 calibration 的桥接实验；不需抹掉官方配置。
- 证据：[SWaT 原始证据](../../experiments/swat/evidence/README.md)、[S0/S1 合同](../../experiments/completion/EXPERIMENT_CONTRACTS.md)。

**D30 · C：规模与窗口历史实验的变化因素不单一。**

- 已核实：synthetic large 同时改变宽度、深度和头数，参数为 small 的约 8.06 倍，平台停止轮数也不同；这不是只改变参数数目的实验。SWaT 4,096 窗仍没有有效结果，窗口又会改变头参数。
- 问题：这些实验只能说明指定较大配置没有解决指定任务，不能推论“扩大模型无用”或完整窗口趋势。最新 visibility 已有等更新补充，不能继续把它列成尚未解决的训练步数问题。
- 建议：限定措辞并降为补充。除非准备保留容量/窗口的一般结论，否则不优先重跑这条线。
- 证据：[规模结果](../../experiments/relation_closeout/RESULTS.md)、[SWaT 合同](../../experiments/completion/EXPERIMENT_CONTRACTS.md)、[已完成等更新验证](../../experiments/issue4/SYNTHETIC_RESULTS.md)。

**建议先决定的重跑优先级**

1. **先处理表示和关系查询：D01、D02、D03、D07、D08。** 这组最贴近“额外控制观测是否有用”，也最可能使现有微小差值难以解释。先验证零槽、隐藏查询和工况保留，再决定矩阵；不要一边改表示一边同时换全部模型和窗口。
2. **补足模型比较的有效性：D04、D06，结合 D05/D09。** 明确是在研究原生 CATCH 还是受控变体，统一需要保留的训练/信息访问条件。相同步数和相同名义参数都不是终点。
3. **按报警任务重新组织评价：D13–D16、D26–D28。** 先定义报告周期与误报单位。保存分数可解决一部分问题，先不要把所有评价调整变成 GPU 重训。
4. **再做一次独立工业确认：D17。** 先解决数据兼容与工况隔离，再冻结最后方案。更多旧数据种子、更多合成满分，不能替代这一步。

若课程目标仍是有界的机制诊断，D20–D24 的大部分问题可通过准确限定问题和展示反证处理；不值得为了“覆盖所有可能性”恢复全部旧分支。若目标改为提出有实际检测收益的方法，则前三组设计与独立数据才是必要投入。

**已经解决、或不应误判为问题的部分**

- 合成 visible/hidden 的训练步数不等已在 issue4 增加 1,280-update 终点对照；不能重复要求同一补验。
- 最新 hidden-copy 已同步删除目标及直接副本，并做实际替换不变性与精确副本审计；本审阅没有发现“直接副本仍泄漏”的证据。
- 所有四格均重训且匹配初始化/目标顺序，不能把它描述成仅在测试时遮挡可见模型。
- 只保留 15 个 boiler 目标有数据来源动机；问题在定位覆盖和外推，而非 15 这个数字天然错误。
- 正常数据选模型、阈值与预测封存后再载入标签，是合理的实现控制；需要补的是独立数据与选择规则的科学适切性。
- 已记录的 STOP 是原候选与预算的决定。这里提出的是之后可以重新设计的问题，没有改变任何历史结果或替用户批准新实验。

**本次核验的可复算事实**

- 事件时长：从 `experiments/reproduce/attack_assets/event_eligibility.csv` 的 `label_duration_points` 读取全部 52 行，median=132.5，min=56，max=2052，`duration<2048` 共 51 行。
- 头参数：`patch_num=(2048-256)//64+1=29`，`nf=128*2*29=7424`；两头参数为 `2*(3*(nf*nf+nf)+nf*2048+2048)=361152000`。分母是已归档的实例化总参数 386726720；没有将其等同于每轮实际活跃参数。
- 训练末轮：3021 visible-real/copy 使用 `100*(val12/val11-1)` 分别得到 −20.433% / −19.932%；全部 12 格 selected epoch 来自对应 `fit.json`，范围 2–12。
- hidden mask 的 0.5 是由输入和代码计算链直接推出，未执行新模型前向，也未据此假称测得整体性能变化。
- 外部核对只采用原 CATCH 论文与 HAI 官方仓库；有关当前实验的事实以本地冻结源码和结果为主。未下载或运行新数据。
