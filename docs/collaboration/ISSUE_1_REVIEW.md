# Issue #1 审查与可行动下一步

审查日期：2026-10-31。对象：[EnjiXiong — My understanding of the project objective and next research priorities](https://github.com/LiYian2/DataMiningProject/issues/1)，
本地读取快照更新时间 2026-10-30T16:03:24Z，未含评论。核对基线为主仓库
`d044cf0c2eb7fef2ecf267be05d65a91d87bbf54`。本审查不修改 issue 原文，不关闭 issue。

**整体接受这份问题重述和优先级。** 它与原 proposal 的主问题一致：新增工业观测
能否通过频率特异通道关系转化为检测和定位收益，以及何种条件限制收益。定位、
正常迁移和报警及时性应服务于这一问题，不能用后期分支的实验数量替代核心交互的
不确定性证据。发现一处需要更新的材料状态：SWaT 每种子原始小文件已经在本地，
本次已核对并补进仓库；不是需要重新运行的实验。

## 数字与科学主张核对

| Issue 中的说法 | 核对结果与证据 |
|---|---|
| HAI/HAIEnd 是同一过程的配对视图，并非两个独立泛化数据集 | 接受。与原 proposal、[配对协议](../../experiments/relations/PROTOCOL.md)一致。 |
| 21 个额外 End 字段中 18 个在五段正常数据上 R² > 0.99 | 接受。[配对结果](../../experiments/relations/RESULTS.md)及原 `normal-data-2021/context_redundancy.csv` 支持；可预测性不证明所有 End 字段无增量信息，也不证明条件独立。 |
| M6 real−zero 的最大绝对 AP 差中之差 0.003883 | 独立读取保存 `contrasts_main.csv`，得到 **0.003883008934179**（test1/TIME，frequency−independent）。接受；它不是 real−copy 的交互，也不是跨 seed 置信区间。 |
| Soft-loop 未过预定告警效用门槛，但平均图概率变化小 | 接受。[原结果](../../experiments/completion/NOVELTY_AND_CLAIMS.md)给出主臂相对 reference 的已知边 expected density 仅下降 0.0196944 个百分点，全部 8 项持续响应门槛失败。不能据此否定物理知识本身。 |
| train4 LOO FPR 25.1175%，CATCH 1.0462% | 接受。[triage 结果](../../experiments/triage/RESULTS.md)及冻结正常负担表一致。train4 后续已用于开发，不能重新称为独立留出。 |
| 原离线口径 CATCH 命中 34/52，但事件结束前可获得分数仅 2/52 | 接受。属于原 8 点 warmup、2048 离线窗口与理论最早可用时刻；不是实测网络/计算延迟。report128 的共同 1920 点 warmup 对照应另报 33/52→35/52 命中、2/52→25/52 及时命中，不能混用分母口径。 |
| 普通 CATCH 三种子不能给 C3/M6 交互提供不确定性 | 接受。不同 cell 没有同 seed 成组拟合，普通参考 SD 不能替代交互 SD。 |
| 新 seed/旧记录重分析不创造新 holdout | 接受。test1/test2、train3/train4 都已观察。重复只增加训练随机性证据；以后独立确认需要方法与评价冻结后的合适新来源。 |

审查未发现 issue 需要撤回的科学数字或核心论证。旧结果页中的“train4 未读取”是
当轮历史状态，当前协作入口应以 [CONTINUATION.md](../../experiments/CONTINUATION.md)
和 triage 结果为准，不能把历史文档状态读成今天的全局状态。

## 立即接受：让已有证据可找到、可解释

原 SWaT 证据位于本地 `outputs/swat/`。本次已将 **36 个原始小文件、62,233 bytes**
逐字节归档到 [experiments/swat/evidence](../../experiments/swat/evidence/README.md)，
保留 10 个 run 的 metrics/metadata/35 事件表、每种子和发布协议表，以及来源哈希。
180 个逐次指标、21 个发布指标、72 个汇总统计与 10 个事件计数均核对通过。

关键展示修正：CATCH label affiliation F1 的 **0.756331 是 seed 2021**；三种子
均值 ± 样本 SD 是 **0.737978 ± 0.015982**。CATCH published-score ROC-AUC 的
三种子结果是 **0.346660 ± 0.001233**；共同评价的 **0.344326 ± 0.001237** 属于
另一行支持/尾部协议。不能把最贴近论文的单 seed 当作三 seed 平均。

无需新模型就能补齐的核心主张表应包含：各 cell 定义、seed 数、正常 calibration
规则、AP 差值、正常 FPR、事件内部覆盖、定位分母与模型/数据访问边界。
在仓库发布小表时保留来源 SHA，不只链接 `results/` 中未进 Git 的路径。

优先复用这些保存文件：

- C3/M6：`outputs/catch-completion/results/completion/mask-summary-v1/` 下的
  `metrics.csv`、`contrasts_main.csv`、`contrasts_copy_auxiliary.csv`、
  `normal_scores.csv`、`events_and_localization.csv`、`localization_all13.csv`、
  `training_assets.csv`；可生成一张统一主张/对照表，无需重新预测。
- 信息与功能使用：`outputs/a40-evidence-paths/results/evidence_paths/` 下
  `context-source-attribution-v1/`、`context-diagnosis-v1/`、`factorial-attacks-v1/`；
  将字段可预测性、目标误差改变与告警收益分别列出，不能拼成已证实的完整因果链。
- 先验强度：`outputs/catch-completion/results/completion/loop-summary-v1/` 下
  `edge_density.csv`、`density_by_patch.csv`、`density_by_query.csv`、
  `density_contrasts.csv`、`gate_checks.csv`。先解释平均及分层干预规模，
  不用新强度网格补救已失败的主候选。
- 实际意义：triage 的完整事件表、train4 八时段 PCV02 偏差/误报与 timing 表；
  案例图应由明确规则选择，并与全事件结果同时展示。

以上本地路径均相对本次工作区根目录，原远端逻辑路径为对应 `~/dm/results/`。
所有文件本次只读；小证据发表不构成重新拟合或独立科学复现。

## 接受有界重复：四 cell × 两个新配对 seed

这个建议有明确价值，直接补原 proposal 中仍最重要的缺口。旧 STOP 是当时候选
不晋升的决策，不禁止在新协议下估计同一交互的重复性。不能以单 seed 差值小就
声称交互无效、等价，或以希望正结果为理由不断加 seed。

Issue 的固定量：

```text
I(seed) = [AP(frequency, real3) − AP(frequency, copy3)]
        − [AP(shared, real3) − AP(shared, copy3)]
```

保存表中 seed 2021 的 TIME 交互如下，原 AP 为 0–1 尺度，覆盖为百分点：

| 指标 | test1 | test2 |
|---|---:|---:|
| AP 交互 | +0.000512 | +0.001274 |
| 事件宏平均内部覆盖交互 | +0.6556 pp | −0.0942 pp |
| 事件召回交互 | 0 | 0 |
| 正常点 FPR 交互（越低越好） | −0.0597 pp | −0.0127 pp |
| 正常误报片段/小时交互（越低越好） | +0.7163 | +0.5376 |

三评分 × 两记录的最大绝对 real−copy AP 交互是 **0.0012742043991361**，与
M6 real−zero 的 0.003883 分开。已有一处正交互不是整体操作效用改善；新重复应
保留所有四 cell、两个记录和三评分，不能事后选择正交互的 score。

历史四臂 manifest 的 A40 `elapsed_seconds` 分别为：frequency-real **342.50 s**、
frequency-copy **344.13 s**、shared-real **342.39 s**、shared-copy **343.48 s**。
每臂 12 epochs / 1,152 updates，显存 peak allocated **7.74 GB**、reserved 约
**9.86 GB**。同资源八次约 **45.75 GPU 分钟**，是总量而非单作业；每臂可独立
申请 10–15 分钟 debug 作业并保留硬上限。排队、节点性能、I/O 与后续攻击评分
另计，不能保证历史用时原样复现。训练运行在计算节点。

现成入口是 [context_factorial.py](../../experiments/evidence_paths/context_factorial.py)
与 [evaluate_factorial.py](../../experiments/evidence_paths/evaluate_factorial.py)，但
**不能直接仅加一个 seed 参数就运行**：

1. 旧训练文件硬编码 `SEED=2021`、preflight 和输出路径；导入的
   `experiments/context/trained_mask.py::initial_model` 又在内部执行 `seed(2021)`。
   若只改外层 RNG，会留下相同初始化，构成伪训练 seed 重复。
2. 新协议应有独立入口和输出，不修改旧冻结脚本。3021/4021 每个 seed 内四臂
   初始化 digest 一致、跨 seed digest 不同；数据顺序、dropout 和 Gumbel 消耗
   在 seed 内配对，保持相同 50 槽、固定 T15、scaler、1152 更新与正常选 epoch。
3. 推荐把推理 RNG 固定为原评价流，先核对 seed 2021 可重放，以便新变异主要来自
   训练。否则须披露训练和评价 RNG 同时变化。新 seed 的 preflight 不能错误要求
   初始 hash 等于 seed 2021 历史权重。
4. 每个 score 用各自 pooled normal q99，规则不变。攻击预测先保存后读标签；
   test1/test2 分开报告原始 paired I(seed)、三 seed 均值/样本 SD 和操作指标。
   只有三个训练重复，避免把点数或合成案例数当作独立 seed 来作显著性宣称。
5. 事前写明只完成这八次，不追加强度、epoch、noise/independent 网格。即使三个
   seed 方向相同，也只支持本数据/合同下的训练重复性，不是新 holdout 或一般
   superiority；不一致本身就是结果。

本审查未启动训练。是否实际执行和作业终态应另由新协议、job ledger 与结果更新，
不把本审查中的可行性估计写成已完成工作。

## 接受低成本读出对照，但不扩大其研究含义

固定 CATCH alarm、仅把排序改为 LOO fit-RMS，能回答“同一个报警是否能给操作人员
更好的检查顺序”。它不能回答新增观测或频率关系为何有价值，也不修复未被 CATCH
检测到的事件、旧离线窗口等待或 LOO 自身的正常漂移问题。

现有文件足以完成 CPU 保存输出评价，无需 GPU 或再拟合：

- `outputs/a40-evidence-paths/results/evidence_paths/reference-attacks-v1/`
  的 `reference-{2021,3021,4021}_test{1,2}_residuals.npy` 与 TIME scores；
- 同前缀 `ridge-attacks-v1/loo29-ridge_test{1,2}_residuals.npy`、固定标签；
- `outputs/catch-next19/localization-pilot-v1/geometry.npz` 的冻结 fit-RMS 几何；
- [event eligibility](../../experiments/reproduce/attack_assets/event_eligibility.csv)
  与 [triage 算法](../../experiments/triage/triage_core.py) 的 trailing-64、stable ties。

应先冻结唯一组合：原 CATCH TIME 阈值/报警逐点完全不变、LOO 用原 fit-RMS、
64 点尾窗。与同一 alarm 下的 CATCH raw / calibration-RMS 及 LOO raw 比较；
用全部 13 个部分目标事件计算 first-alarm Hit@1/3/5、joint point coverage，漏检
仍失败；52 个事件的检测集合必须完全不变。不加入新阈值、融合权重或排名窗口搜索。

必须区分“首次正分数对应的样本时间”和“该分数在窗口结束时才可报告”。若在
report128 输出时刻使用 LOO 的最近 64 点，需要另行定义时钟，不能静默替换成
旧首次正样本的 64 点。排名改善不构成物理因果根因识别，旧数据上的组合结果也
只是探索性读出评价，后续独立确认仍需新数据。

## 协作上的建议决策

立即接受证据地图、SWaT 原始小证据与案例解释；接受冻结后的 C3 八次重复作为
有界核心补强；CATCH alarm + LOO RMS 作为保存输出可回答的独立读出对照。
不启动新的先验强度 sweep、大型架构搜索或为正结果追加 seed。完成后把新结果
与报告主张连接，保留原 proposal 明确缩减项以及人工跨成员重跑/报告/海报工作。


## 2026-10-31 执行后更新

上文保留审查时的建议与状态。随后按独立冻结协议实际执行，未修改原 issue：

- **C3 配对重复完成。** 新增 3021/4021 两个 seed 的八次拟合，每臂完整 12 epochs / 1,152 updates；同 seed 初始化、顺序和实际 RNG 配对，跨 seed 不同。评价 RNG 固定为 2021。主 TIME AP 交互在 test1/test2 都是两正一负，均值±样本 SD 分别 +0.000224692±0.001164996、+0.000654359±0.000684123（AP 0–1）。test1 覆盖交互三次均正，均值 +0.5188 pp；误报片段交互也三次均正，均值 +0.5253/h，不利。不能把结果写成稳定 AP 优势或所有指标均无效。见[结果](../../experiments/repeatability/RESULTS.md)、[训练审查](../../experiments/repeatability/TRAINING_REVIEW.md)、[汇总审查](../../experiments/repeatability/RESULTS_REVIEW.md)。没有追加 seed，M6 和其他分支仍是各自原有重复数。
- **固定 CATCH 报警读出与案例完成。** 最终冻结比较为 CATCH raw、LOO raw、LOO fit-RMS 三种读出，不包含上文建议过的 CATCH calibration-RMS。检测仍为每个参考 seed 34/52、及时首分数 2/52。LOO fit-RMS 联合 Top1 为样本时刻 3/13、报告时刻 2/13、事件结束前 1/13；报告 Top5 为 4/13，低于 CATCH raw 的 6/13。A102/A233 按元数据选取；PCV02 展示全部正常期。见[结果与时间精度边界](../../experiments/inspection_cases/RESULTS.md)和[审查](../../experiments/inspection_cases/REVIEW.md)。旧 LOO 自身报警的 7/13 不能代替新结果。
- **证据与协作材料。** 形成包含全部新结果的[课程报告草稿、图与展示素材](../../reports/course/README.md)；实际主文 8 页、含披露/参考/附录共 15 页，全部页面检查完成。人工科学核验、成员独立复跑、改写、实际贡献记录和正式海报仍未完成，不把自动审查冒充人工验收。

所有作业终态、失败现场和小证据均已记录。新证据支持把原研究问题与操作效用连接起来，但没有建立全面胜出的检测器，也没有创造新 holdout。当前应先由团队理解、重放和完善交付，再决定需要什么新的独立证据。
