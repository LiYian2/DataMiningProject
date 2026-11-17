# 11 月 18 日重跑方案审阅

审阅对象：`EXPERIMENT_REDESIGN_2026-11-18.md`，提交 `c3b4d32`，文件 SHA256 `f374aa73458428b07b7fa4906cc02fd00650f7c69f1405f249faa58e9de5bd75`。只新增本审阅和小型证据摘要；未修改方案、模型、数据或报告，未训练或评价攻击记录。

总体判断：这版可作为围绕现有 report 的分阶段重跑框架，36/45 次拟合的安排比把所有研究分支同时展开更聚焦。自然 B 基线、独立重训的 access 四格、版本身份、正常校准和完整事件分母都已定义得更清楚。下面有 **3 个 P1 和 3 个 P2**，应在相应实验块冻结前处理；并不需要为此恢复上一版的全部 81 次拟合。

本审阅接受本稿明确的有限问题：三字段、CATCH-based model、回顾性数据、两套 factorial。保留这些范围不是错误，但“减少改稿量”不能单独充当字段、时钟或训练设置的科学理由。旧合成证据可以保留为独立研究，不能预先决定新工业实验的方向。

## R1 · P1：报告网格额外增加了随 R 变化的启动延迟，R=L 也不再复用离线时间对齐

位置：[§10.2，第 268 行](/home/leo/Documents/ChatGPT/dm/DataMiningProject/docs/collaboration/EXPERIMENT_REDESIGN_2026-11-18.md:268)，对照 [§10.1，第 260 行](/home/leo/Documents/ChatGPT/dm/DataMiningProject/docs/collaboration/EXPERIMENT_REDESIGN_2026-11-18.md:260)。

离线非重叠 L 窗的第一批分数在 `L−1` 可用，但新回放使用 `q=(L−1)+R−1+kR`。因此即使输入已经充足，仍要再等 `R−1` 秒；这段等待因 R 而异。

| L | 离线首窗可用时刻 | 新 R=128 首报告 | 新 R=L 首报告 |
|---:|---:|---:|---:|
| 256 | 255 | 382 | 510 |
| 512 | 511 | 638 | 1022 |
| 2048 | 2047 | 2174 | 4094 |

以上为零起始索引。以 L=2048 为例，离线首窗在第 2047 点已完成，R=L 的回放却到 4094 才开始；它的后续窗口网格也与离线的 2047、4095、6143… 不同。这不只是删去共同暖机样本，Fig.5 中的时钟机会和早期命中会受新增等待及窗口相位影响。

**建议：** 采用 `q=L−1+kR`，先在已有足够历史时发布；按共同点支持筛选每次新发布的观测。首个不足 R 的分析区间与末尾部分区间单独标记，正常校准对部分报告的处理也明示。R=L 应能逐点重放离线窗口的分数和 available_at，尾部按同一规则处理。若有意在暖机后继续等待 R 个新点，必须将该等待声明为单独的调度约定，并另给原离线网格作为基线。

这个问题也存在于上一版建议的时钟公式中，不能因为来自旧方案就沿用。它是明确的时间语义问题，不是检测效果是否足够好的问题。

## R2 · P1：长周期下校准样本不足以支撑当前 q99/q99.5 运行点的精细比较

位置：[§10.2，第 270 行](/home/leo/Documents/ChatGPT/dm/DataMiningProject/docs/collaboration/EXPERIMENT_REDESIGN_2026-11-18.md:270)、[第 277 行](/home/leo/Documents/ChatGPT/dm/DataMiningProject/docs/collaboration/EXPERIMENT_REDESIGN_2026-11-18.md:277)。

按现有原始记录合同的 train1/2 长度 280799、291599，以及新稿 60/20/20 和 g=2047 规则，两个 calibration 段分别为 54113、56273 点。假设连续且无缺失，套入当前回放公式得到：

| L=R | 完整 calibration 报告总数 | 另有部分报告 | 完整报告数的 1% |
|---:|---:|---:|---:|
| 256 | 428 | 2 | 4.28 |
| 512 | 212 | 2 | 2.12 |
| 2048 | 51 | 2 | 0.51 |

这只是由合同长度计算的预检估算，实际数目以新 manifest 为准。若选择 2048，q99 基本由最大的两个值决定。对 51 个无并列分数，常用线性分位数加严格 `>` 时，q99 和 q99.5 都只报最大值，校准正报告比例同为 `1/51≈1.96%`；两者没有提供两个有独立证据支撑的尾部工作点。将两个部分报告混入也不能解决问题。R=128 的重叠窗口虽然有更多报告，但不能据数量认定它们独立。

**建议：** 冻结前生成每个 L/R 的报告数、分位数算法、实际超阈计数、最大几项的影响和正常区块不确定性；明确部分报告是否参与校准。依据正常数据阶段决定增加独立校准时段、使用能由样本支持的工作点，或将这些极端分位数降为探索性运行点。不能将训练或选模数据临时改名为独立 calibration，也不能用插值制造“1% 已被精确校准”的印象。修改时钟后重新计算这张表。

## R3 · P1：strict mask 的反向规则尚不唯一，当前验收条件可能放过另一种学习算法

位置：[§5.3，第 175 行](/home/leo/Documents/ChatGPT/dm/DataMiningProject/docs/collaboration/EXPERIMENT_REDESIGN_2026-11-18.md:175)，关联第 121 行。

“blocked attention 为零、梯度有限、mask 参数有梯度”不足以定义 straight-through 的实现。已有 [strict_attention](/home/leo/Documents/ChatGPT/dm/DataMiningProject/experiments/context/strict_mask_screen.py:25) 在 softmax 前按 detached hard mask 使用布尔 `masked_fill(-inf)`。另一种 `softmax(scores) × M_ST` 后重归一化的实现可以得到同样的 hard 前向，却让重构损失对已关闭边产生不同梯度。

小型三节点算例中，两者 attention 都是 `[0.73106,0.26894,0]`；对被关闭边 logit 的同一输出导数分别为 **0** 和约 **0.8600**。自边在算例中固定为 1。两种实现都有其他非零梯度，DCL 也可以提供梯度，所以总 gradient norm 非零并不能区分它们。

**建议：** 选择并写出确切的 forward 和 surrogate backward，固定对应代码 SHA；分别检查 MSE→mask、DCL→mask 的梯度，区分开边、闭边、自边和零输入目标行。保留旧布尔屏蔽或采用新的乘法门控都可以成为明确研究选择，但不能把两者视为同一个“严格 mask 的数值修补”。这会影响 mask 学习本身，应在首个正式拟合前确定。

## R4 · P2：共同预算由部分实验格决定，遗漏了 access-copy 与自然 B

位置：[§5.2，第 163 行](/home/leo/Documents/ChatGPT/dm/DataMiningProject/docs/collaboration/EXPERIMENT_REDESIGN_2026-11-18.md:163)。

预算诊断包含 mask 四格和 visible/hidden-controller，却没有 visible/hidden-copy，也没有自然 B 的两个 mask。I_access 的一半实验格没有参与平台判定；controller−B 的基线同样未参与。如果这些遗漏格需要更多更新，已有六格的平台会使 U 提前冻结，进而将某些未充分训练的对照带入主差值。

同 U 仍然是有效的固定预算比较，不要求证明所有模型全局收敛。问题在于本稿同时用“所有 pilot 格平台”来选择一个声称适用于完整主包的 U，覆盖范围不足。

**建议：** 在第一次攻击评价前，让遗漏格也接受相同的正常曲线充分性检查；触发延长时全矩阵统一执行预定规则。或者直接声明固定预算研究，预先固定 U，报告完整十格的未收敛情况，避免把平台选择解释成所有对照都已充分优化。预算诊断更新后同步修改 §14 的 pilot 成本。

## R5 · P2：固定告警定位表尚未覆盖正文选定的报告级运行点

位置：[§9，第 243 行](/home/leo/Documents/ChatGPT/dm/DataMiningProject/docs/collaboration/EXPERIMENT_REDESIGN_2026-11-18.md:243)，对照 [§10.2，第 277 行](/home/leo/Documents/ChatGPT/dm/DataMiningProject/docs/collaboration/EXPERIMENT_REDESIGN_2026-11-18.md:277)。

Table 3 使用非重叠离线评分、点 q99 触发及其 q_e；正文报告回放则将“报告级 q99”设为主运行点，并对 R=128 重新推断。两者的告警集合、时间和残差都可能不同。因此 Table 3 单独有效，但不能代表 Fig.5 主运行点实际能提供的及时定位质量。

**建议：** 保留旧式点阈值表作为 readout 诊断；再在所报告的 R/报告阈值下，冻结同一组真实发布告警，对三种 readout 使用同一个首告警 q 和 trailing64，重算 13 个 eligible 事件的联合及时 Top-k。这主要复用已经需要的输出和 LOO，通常不增加神经网络拟合。若不做，必须明示 Table 3 只属于点阈值协议，不将两张表拼成某个系统已经同时实现的性能。

## R6 · P2：三个 context 的物理动机尚未与 RevIN 后真正可见的信息对接

位置：[§3.2，第 79 行](/home/leo/Documents/ChatGPT/dm/DataMiningProject/docs/collaboration/EXPERIMENT_REDESIGN_2026-11-18.md:79)、[§4.1，第 119 行](/home/leo/Documents/ChatGPT/dm/DataMiningProject/docs/collaboration/EXPERIMENT_REDESIGN_2026-11-18.md:119)。

手册确认 heater command 是 Boolean；压力与温度的单位和对象也与本稿一致。官方 RevIN 没有被误加，但其预处理影响本问题：整窗全 0 与整窗全 1 的 heater 状态都会成为全零 token；完整窗口的压力/温度常数平移也会被消去。context 自己的均值/尺度没有作为额外状态送给所选目标预测器。输入三条原始字段，不等于模型能使用三条字段的全部物理信息。

**建议：** 在正常预检中，逐 L 输出 heater 的常值窗口占比、转移频率，以及其他 context 的水平/形状变化经 RevIN 后如何保留；copy 也做同一检查。若主模型保持原生 RevIN，主结论应限定为这些观测经该表示后的增量。若研究目标是检验绝对工况状态，应预先增加有配对控制的状态保留方案或将对应 RevIN 消融前移。此项不要求把 RevIN 当作实现错误，更不预设 RevIN-off 会获胜。

## 非阻断的进一步建议

1. **把评分的不确定性成分保存下来。** 第 179 行的“逐 draw 平方残差再平均”定义清楚，但有恒等式 `mean_k[(y−yhat_k)^2]=(y−mean_k yhat_k)^2+Var_k(yhat_k)`。frequency/shared、visible/hidden 的预测方差可以不同；增加 draws 只能更准确地估计它，不能消除这个项。保存均值误差项和方差项，可在不重训的情况下解释 AP 差来自哪里，不必改变主评分。
2. **同报告 q99 不等于同报警工作量。** 在 L=2048 时，R=128 的报告次数是 R=L 的 16 倍。本稿已经将其称为负担取舍，因此这是可接受的比较；若后续声称更短周期在“同误报预算”下更好，需要追加按正常 episodes/小时等实际代价匹配的运行点。不要只根据每报告超阈比例作该推论。
3. **可选桥接的用途再写准。** 第 327 行比较 released/current-gradient alternating，但本稿主模型是 synchronous Adam。该矩阵可以回答论文交替算法与发布代码的差异；若要进一步连接到本项目，应纳入 synchronous 组或明确它不验证该连接。无需因为这个附录模块就改掉主模型的同步更新。

## 已核实并且不建议再次推翻的部分

- 两套 factorial 分别重训、所选目标统计在 access 两臂相同、controller/copy 的非目标副本规则明确；不能继续将其批评为旧的“只给 hidden 多算力”或“copy 隐藏目标仍泄漏”的同一个问题。
- 隐藏查询行 keep 概率固定 0.5 已在 §7.2 明示。它限制可作出的机制解释，但不使该已定义接口的整体干预比较自动失效；不能强制引入 learned query 才允许研究 target access。
- 仅用三个有语义依据的新增字段是有界研究，不必为完整性强制扩为全部 HAIEnd。解释必须限定于该字段集合；选择敏感性有独立的资源报价。
- 50% 异常、整窗扰动和 oracle 图被标为独立合成任务边界，原证据可以保留。读取实际生成器后确认信号与噪声都仅在两个频带内；对 float32 原始窗口执行 180° 后与原 relation_flip 最大差约 `7.15e-7`，符合浮点误差，不能将该等价性误报为错误。
- 官方 score/label 分开复现、回顾性使用未来正常记录的限制、全事件/eligible 分母、完整尾部、新配置重新测量耗时，均已在文中处理。没有必要重复提出已解决的问题。
- 36 次主包与追加 9 次物理先验的计数相符；pilot、合成恢复和后续扩展另列，不存在把它们隐含为零成本的算术错误。

## 核查范围与证据

完整读过 403 行方案，核对 report change map 中相关方法摘录、现有 target paths、mask/attention、RevIN、合成生成器和数据记录长度合同。没有访问在线 Google Docs，也没有验证尚未实施的新工业结果。

[小型证据摘要](EXPERIMENT_REDESIGN_REVIEW_EVIDENCE_2026-11-18.json) 保存校准报告数、时钟算例、strict gate 前后向差异、RevIN 常值状态和 phase180 检查。它们都是 CPU 算例/源码核对，不是新的检测性能实验。

HAI 字段含义依据 [官方技术手册](https://github.com/icsdataset/hai/blob/master/hai_dataset_technical_details.pdf)，核对了本地已下载的文本副本对应字段表；CATCH 的论文算法背景依据 [arXiv v5](https://arxiv.org/html/2410.12261v5)。本审阅没有根据旧工业 AP 或定位成绩决定上述修改建议。
