# CATCH 项目完整重跑方案

日期：2026-11-18。状态：完整设计稿，供运行前实施与冻结使用。本文整合课程要求、原 proposal、11 月 17 日重设计、官方论文与代码核查，以及 [report 修改映射](../../../output/report_review_2026-11-18/REPORT_CHANGE_MAP.md)。本轮没有提交训练任务。

本稿用于替代 11 月 17 日方案的后续执行安排。优先完成现有 report 的两套 factorial、合成机制解释、固定告警下的变量检查和报告时机分析；额外研究问题按完整实验块向后排。保留研究问题与章节骨架，重新计算受方法和数据改变影响的结果。

## 1. 审阅结论与项目主线

现有项目已有适合课程 Excellent 档的研究问题。最有价值的改进是让同一问题下的输入、对照、训练和评价更清楚，并让每张图能回答一个明确的问题。课程评分表中，Poster 为 20 分、答辩为 30 分、Report 为 20 分、Code 为 10 分、同伴评价为 20 分；实验数量本身没有单独评分项。项目指南要求完整数据挖掘流程，以及 6–10 页正文。

保留现稿标题 **Additional controller observations in HAI: Controlled comparisons with a CATCH-based model**。正文继续沿用以下叙事：

> 工业系统可以记录更多控制器观测，但新增观测可能提供有效线索，也可能只是重复已有信息。我们先比较真实控制观测与冗余观测，检查其增量是否依赖频段关系建模；再通过目标可见性实验，研究重构任务的信息访问方式如何影响这项增量；最后检查检测结果能否在合适时刻给出有用的变量排序。

| 核心问题 | 主证据 | 对应现稿 |
|---|---|---|
| Q1：三项新增控制观测相对冗余观测的收益，是否依赖 mask 方案？ | controller/copy × frequency/shared；自然 B 组核查实际增量 | §2.2、§3.2、§4.3.2、Fig.2 |
| Q2：目标是否可见，会怎样改变控制观测的价值？ | 已知关系合成诊断；controller/copy × visible/hidden | §3.3–3.4、§4.3.3–4.3.4、Fig.3–4 |
| Q3：已有检测结果如何成为有用的变量检查与及时报告？ | 固定 CATCH 告警下 CATCH/LOO/LOO fit-RMS；不同报告周期 | §3.5、§4.3.5–4.3.6、Table 3、Fig.5 |

SWaT 官方复现提供方法与评价背景。物理先验继续作为次要扩展。RevIN、评分、更多 context 和其他模型可以增加，但不替换上述三个问题。

## 2. 相对 11 月 17 日方案的主要决定

| 项目 | 本稿决定 | 理由 |
|---|---|---|
| 输入范围 | 保留 B29、T15 和三个已命名的 controller 字段，先复核语义 | 直接延续现稿；纠正 padding 不要求扩展全部 HAIEnd |
| 输入宽度 | B 为 29；controller/copy 为 32 | 消除人为零槽及其解释负担 |
| 主对照 | 保留 controller−copy；增加 controller−B | 同时回答表示对照与实际不增加观测时的收益 |
| copy 来源 | 两套 factorial 统一复制三个已有非目标命令，见 §3 | 避免 hidden 时额外删除目标副本，保持三个有效冗余输入 |
| 主评分 | 保留 TIME | JOINT 属于评分扩展，不承担纠正输入设置的任务 |
| target access | 保留核心位置，四格全部重训 | 它是现稿的第二个核心问题 |
| LOO | 保留固定告警下的三种 readout | TIME/FREQ/JOINT 只作为补充，不替换 Table 3 |
| 模型更新 | 主实验采用明确的同步 Adam 更新 | 与现稿的研究变体接近；不为贴近某一公式同时更换所有训练选择 |
| mask 随机性 | 主矩阵采用跨 patch 配对 Gumbel 噪声 | 减少 frequency/shared 差异中额外随机图波动的干扰 |
| 数据划分 | 保留 train1/2 正常数据的离线回顾性设定；各 run 采用统一 60/20/20 | 使用自然完整区间，避免旧固定长度截断；不改成只用最早 run 的部署研究 |
| 攻击人口 | 保留全厂 52 事件；P1 作为分层 | 保持现稿检测问题；解释锅炉观测的覆盖范围 |
| 物理先验 | 第二优先级，继续放次要位置 | 保留 proposal 分支，同时保护正文主线 |
| 旧合成证据 | 经来源和数值重放核查后保留 | 工业模型重跑不会自动使独立的已知关系实验失效 |

copy 的改动会改变该具体对照下的数值，但仍回答“新增控制观测相对重复既有观测是否有增量”。报告中将 copied targets 改为 duplicated existing observations，并更新字段表即可。

## 3. 数据与输入定义

### 3.1 固定监测目标和原有观测

T 为现有 15 个锅炉物理目标：

```text
P1_FCV01Z, P1_FCV02Z, P1_FCV03Z,
P1_FT01Z, P1_FT02Z, P1_FT03Z,
P1_LCV01Z, P1_LIT01,
P1_PCV01Z, P1_PCV02Z,
P1_PIT01, P1_PIT02,
P1_TIT01, P1_TIT02, P1_TIT03
```

B 为 T 加以下 14 个现有控制观测：

```text
x1001_05_SETPOINT_OUT, x1001_15_ASSIGN_OUT,
x1002_07_SETPOINT_OUT, x1002_08_SETPOINT_OUT,
x1003_10_SETPOINT_OUT, x1003_18_SETPOINT_OUT,
x1003_24_SUM_OUT,
P1_FCV01D, P1_FCV02D, P1_FCV03D,
P1_LCV01D, P1_PCV01D, P1_PCV02D, P1_PP04SP
```

上述名单来自现有字段清单和实验输入记录，运行前对原始列名、单位、别名和控制图逐项复核。若发现真正的错误字段，先更新输入合同及受影响的报告定义，再拟合全部配对组；不按检测结果决定字段。

### 3.2 三种输入

| 输入 | 内容 | 有效观测数 |
|---|---|---:|
| B | 原有 29 个观测 | 29 |
| controller | B + DM-PWIT-03、DM-HT01-D、DM-TWIT-04 | 32 |
| copy | B + P1_FCV01D、P1_FCV02D、P1_FCV03D 的精确副本 | 32 |

官方 HAI 手册将三个 controller 字段分别定义为：加热水箱 TK02 压力、加热器启动命令、回水箱 TK03 温度。它们提供压力、控制状态和温度三种具体观测；其中加热器命令是布尔量，不应描述成三个连续传感器。

选择这三项的理由沿用现有语义与正常数据分析。重新核对其来源、缺失、常量情况及相对 B 的正常可预测性；可预测性用于描述冗余程度，不作为本轮根据模型成绩重新挑字段的入口。

copy 在 fit-standardized 坐标中直接复制来源值，并与来源共享 scaler 参数。三个来源均在 B 中、均不属于 T，且必须通过目标别名审计。因此，在目标可见和隐藏时，copy 都保留三条冗余观测。旧的前三个目标副本不再是本轮主对照；需要复核 copy 选择敏感性时整块另做。

主模型没有补到 50 的要求。隐藏任务中的目标查询位置见 §7，它承担输出目标的接口功能，与不存在测点的 padding 区分。

### 3.3 对齐、划分和标准化

HAI/HAIEnd 23.05 使用同次采集的配对记录，按 run 和秒级 timestamp 一对一连接。记录原始 SHA、时间范围、重复键、缺失及断点。所有组共享有效时间支持，窗口不跨 run 或缺失断点。

主研究是离线回顾性比较：模型拟合和校准使用 train1/2 的正常记录；train3/4 用于正常工况变化下的误报评价；test1/2 用于攻击评价。train2 的采集时间晚于 test1，因而报告回放衡量固定模型的评分可用时刻，不代表模型曾在 test1 之前部署。

对 train1、train2 **分别**按真实时间跨度先划分：

| 区间 | 用途 |
|---|---|
| 前 60% | fit：scaler、模型、Ridge/PCA/IF 拟合 |
| 中间 20% | validation：窗口、训练预算、checkpoint、有限的新超参数 |
| 最后 20% | calibration：点阈值、报告阈值及声明的评分尺度 |

正常连续 1 Hz run 的实现为 `a=floor(0.6N), b=floor(0.8N)`：fit `[0,a)`、validation `[a+g,b)`、calibration `[b+g,N)`，`g=L_max−1=2047`。先划分再开窗；存在断点时各段分别取窗，保存最终时间清单。fit 两段共同拟合 StandardScaler，所有其他区间只应用它。零方差字段使用明确的安全尺度并记录其原始方差；目标是否保留取决于监测语义。

使用完整攻击记录和正常评价记录，完整计算可评分尾部。历史前缀只保留在历史结果归档，不继续用旧前缀限制新评价。test2 标签的分钟时间字符串采用既有的专门规则：等长、逐行 `label_time == floor(feature_time, minute)` 后按原顺序对应；标签对齐与两个 feature view 的秒级连接分别校验。

### 3.4 事件和定位人口

以官方攻击表重建全部事件台账，预期仍为 test1 的 14 个与 test2 的 38 个。主检测评价使用全部 52 个；另按 P1 范围内、范围外、范围不明分层。正常负例和误报评价使用所有攻击区间之外的时间。

定位沿用有直接 T 标注的事件定义，预期为 13 个。核查原始说明、目标名单和完整时间支持后冻结实际名单；仅有 loop 标注的事件另报 loop-level 结果。未检测、晚报和不可评分事件均保留在端到端分母。逐通道排名衡量已标注对象的检索，不将其解释为完整因果根因识别。

## 4. 官方复现与项目模型

### 4.1 官方来源核查

用户指定的官方仓库为 `/home/leo/Documents/year4pj/dm/CATCH`。本次核对本地 HEAD 和 GitHub master 均为 `3647c69be5eb56649b072596cf89098e689e20c3`。论文基准保留 proposal 指定的 [arXiv v5](https://arxiv.org/html/2410.12261v5)。详细源码定位见 [论文代码合同](CATCH_PAPER_CODE_CONTRACT_2026-11-17.md)。

| 核查项 | 发布代码行为 | 本方案处理 |
|---|---|---|
| RevIN | 前向归一化与反归一化始终执行；配置开关未读取 | 官方复现保留；项目普通目标也保留；access 两臂仅对所选目标共同固定统计 |
| mask 采样 | logits 使用 `[a,-a]`，有效 keep 概率为 `sigmoid(2a)` | 稳定计算并保留此概率语义 |
| 屏蔽 | 有限负值经过 head scaling 后仍可能产生非零 blocked attention | 项目使用严格前向门控及可检查的 straight-through 梯度 |
| optimizer | mask step 位于本次 backward 之前，使用已积累梯度 | 官方复现保留；项目主实验明确采用同步当前梯度更新 |
| 辅助损失 | 余弦形式关系损失、非对角密度正则、复数模频域误差 | 主模型保留关系损失，频域训练权重固定为 0；评分扩展使用发布复数模定义 |
| 频域回填 | 非零残差数作分母 | 项目评分采用几何覆盖计数，完美重构返回零 |
| 尾部与阈值 | 框架可能补零；label 入口使用 train+test score 分位数 | 原样复现单列；项目采用完整支持及独立正常校准 |

这些差异决定实现身份，不要求逐个成为正文研究问题。项目模型统一称 **CATCH-based study model**；官方两套脚本的复现结果另表报告。论文与代码的差别、数值稳定适配、项目方法选择在 A7 各占一列。

本次已运行现有 `official_contract_probe.py`：RevIN 平移样例通过；归一化输出最大差约 `4.88e-15`。采样和有限屏蔽算例与代码一致。小型检查验证实现语义，不预定工业实验的效果。

### 4.2 官方 SWaT 复现

score 与 label 两个发布入口分别使用 2021/3021/4021 三个 seed，共 6 次拟合。保留各自完整配置、官方预处理数据、训练、评分、尾部与评价器，记录原始结果和配置展开值。

必要依赖/API 或代数等价的数值修补保存在独立 patch 中。原样执行失败和修补后执行分别记录。不能用 score 的训练配置替代 label 的实验。

官方数据访问与 HAI 主线并行处理。若官方数据版本与论文不匹配，展示版本差异；完整复现表包括论文值、三 seed 结果及实际协议。旧结果只有在 source/config/data/metric 身份均可核实时才可复用。

SWaT 的正常校准比较若需要重新划出 calibration，就按正常段 60/20/20 **另行重训**，不能拿已用于训练的样本充当独立 calibration；这两套适配配置另需 6 次拟合，排在第一优先级主包完成之后。Table 2 可先将官方结果列为各自协议的描述性复现表，公平的共同协议方法比较由本轮 HAI 基线表承担。

## 5. 项目共同训练与推断规则

### 5.1 容量与窗口

主模型采用 compact CATCH：`d_model=16, cf_dim=32, d_ff=64, e_layers=2, n_heads=2, head_dim=16, individual=0`；dropout=0.2、head_dropout=0.1，RevIN affine=0、subtract_last=0。配置必须逐项核对源码是否实际读取，另外报告各层有效参数与实际计算行为。

| 候选 L，1 Hz 时单位为秒 | 频域 patch / stride | patch 数 |
|---:|---:|---:|
| 256 | 16 / 8 | 31 |
| 512 | 32 / 16 | 31 |
| 2048 | 128 / 64 | 31 |

保留 2048 候选以连接原报告，同时允许较短历史减少容量和回放成本。使用 pilot seed=9001，在 B/frequency 条件下对三种 L 各训练 2000 model updates，以同一正常 validation 目标 MSE 选 L，平局取短窗。所有正式 HAI 组使用该 L。不同 L 的输出层规模不同，窗口预检用于选共同配置，不作为纯窗口机制结论。

batch 从 32 开始，在主包最大负载的正常预检中测量；若 OOM，统一降到 16，再到 8。数据顺序按 run 内窗口定义，训练起点网格 stride=`L/4`，每个 epoch 采用固定随机相位并纳入末端合法窗口。

### 5.2 目标、更新与预算

主矩阵损失为 `MSE_T + 0.005 × DCL`。DCL 保留发布实现中的 regular_lambda=0.5、temperature=0.07，并作用于实际输入图；频域训练损失权重固定为 0。access 矩阵将 MSE_T 改为每个样本所选目标的 MSE，其余规则相同。

Adam 使用两个互不重叠的参数组：骨干 lr=1e-4，mask lr=1e-5。每步清零、前向、反向、同时更新两组，学习率恒定。该选择与现稿的研究变体一致，定义清楚且便于两套 factorial 共享。

固定 L 后，以 pilot seed=9001 运行主 factorial 四格和 access 的 visible-controller/hidden-controller 两格的正常训练曲线。检查共同预算 `U∈{2000,4000,8000}`；令 `b(u)` 为截至 u 的最佳 validation MSE，选所有 pilot 格最近 1000 updates 的相对改善均低于 1% 的最小 U。未满足时固定 U=8000，呈现完整学习曲线与实际预算。pilot 为连续训练轨迹，不分别从头拟合三个 U。

所有正式格完成同一 U，每 200 updates 保存 checkpoint。主 checkpoint 取最低正常 validation 目标 MSE，平局取更早；共同 U 的终点结果作为预设敏感性。validation 使用固定窗口清单和 8 组固定 mask 随机样本。正式 seeds 为 2021/3021/4021，pilot 不进入结果均值。

同一 factorial 内共享可对齐的骨干初值、窗口顺序、目标日程和随机流；输入宽度不同的张量按字段身份配对。access 每个训练样本选一个目标，15 个目标曝光次数保持平衡；验证和推断分别计算 15 个 target view。两套 factorial 的损失和目标归一化不同，分别拟合，不复用其中的 visible checkpoint。

### 5.3 frequency 与 shared

frequency 在每个频率 patch 上计算节点对 logits；shared 使用同一个生成器，将 patch logits 平均后采一张图，广播到所有 patch。两组参数量相同，shared 的实际图相同，但 attention 数值仍可随频率变化。

主矩阵对同一窗口、节点对在所有 patch 使用同一组两类 Gumbel 噪声；两组也配对使用这组噪声。这样 frequency 的图差异由 patch logits 驱动。该耦合与旧独立 patch 采样的区别写入 §3.2/A7，旧结果不与新格子拼接。正常预检和正式训练保存各组的有效边密度、每行度数及频段间图差异；相同参数量和噪声耦合并不自动保证相同边密度，主结论对应两种已定义 mask 方案的交互。

严格门控必须同时保证 blocked attention 为零、每行存在合法自边、允许边归一化、梯度有限、mask 参数收到预期梯度。CI 输入不变性、shared 图相等、优化更新轨迹均用小样例检查。额外 context 也参与 DCL，因此主效应解释为完整训练流程利用额外观测的效果。

### 5.4 推断

项目每个窗口用 8 次图采样，先分别计算残差分数再平均；不先平均预测再平方。随机数由训练 seed、record、窗口时间、target view 和 draw ID 决定，保证分批方式不改变样本。

只在正常 validation 上比较 8 与 16 draws 的分数重复波动、运行点翻转和成本，再冻结主包统一次数；默认采用 8。若因数值稳定性选择 16，全部项目组一起使用，记录正常诊断依据。官方复现仍按发布入口执行。

## 6. 第一优先级 主 mask factorial 与自然基线

### 6.1 矩阵与主要估计量

| 输入 | frequency | shared |
|---|---|---|
| controller，32 观测 | 3 seeds | 3 seeds |
| copy，32 观测 | 3 seeds | 3 seeds |
| B，29 观测 | 3 seeds | 3 seeds |

共 18 次拟合。其中前四格保留 Fig.2 的主比较；B 两格给出实际不增加观测时的基线。

保留主效应 `Δ_m = AP_m(controller) − AP_m(copy)`，主交互 `I_mask = Δ_frequency − Δ_shared`。同时报告 `G_m = AP_m(controller) − AP_m(B)` 和 copy−B，分别说明新增观测的实际增量及重复表示的影响。

主指标为 TIME point AP。每个 record、每个 seed 先给原值与配对差，再等权汇总两个 record。只有 controller 同时优于 copy 和 B 时，才将相应结果解释为具有实际新增价值；若只胜过 copy，结论是相对冗余表示对照的差异。负交互或跨 seed 不稳定同样直接回答 Q1。

### 6.2 低成本方法基线

PCA、Isolation Forest 在 B/controller/copy 三种输入上比较，使用相同正常 fit、评价人口和支持。

- PCA：fit 数据上保留 95% 方差的最小 rank，重构与评分仅取 T；保存 rank 和重构通道定义。
- IF：300 trees、max_samples=256、三个正式 seed；统一方向为越大越异常。它使用全输入异常分数，作为实用检测基线，不提供与目标残差同语义的变量排序。
- LOO Ridge：在 §9 定义，既可展示其检测读数，也作为固定告警下的主要变量检查工具。

比较表以 AP、正常误报负担、事件覆盖和运行成本为核心。基线与 CATCH 的时间访问和评分对象在表注中写清。需要专门回答“只看新增字段是否已能检测”时，可增加 E-only IF，归入第二优先级的 CPU 检查。

## 7. 第一优先级 Target access factorial

### 7.1 保留的四格

固定 frequency mask：visible/hidden × controller/copy × 三 seeds，共 12 次独立拟合。

每个 target view 只监督和读取所选目标 j。visible 和 hidden 均使用 fit-standardized 坐标，将该目标的 RevIN mean/std 共同设为 0/1；其余通道使用普通 RevIN。visible 保留目标输入；hidden 在任何依赖目标值的统计与 FFT 路径前移除目标内容，只保留定义明确的查询位置。真实目标值仅用于训练标签与最终误差。

copy 在这四格中仍复制 §3 的三个非目标命令，无需因 j 改变 copy 槽。hidden 输入包含 31 条可见观测和 1 个目标查询位置，保持同一输出接口。对全部 j 检查显式副本、别名和归一化路径；配对 RNG 下任意替换被隐藏目标，所选目标的预测必须不变。

### 7.2 隐藏查询的机制说明

现有无偏置 mask generator 对全零目标频谱产生零 logits，使该查询行的非对角 keep 概率为 0.5。这不等于 hidden 模型完全不能利用伙伴：attention 参数及其他通道路径仍可学习。

本块估计该 CATCH-based 接口下 target access 的整体效果。已知图合成实验负责隔离可见性机制；工业实验负责检验这一干预在真实记录中的表现。因此本轮不额外引入 learned query、历史查询或新的预测架构。保存隐藏行 logits/概率和实际预测不变性检查即可。

### 7.3 评价

定义 `D_a = AP_a(controller) − AP_a(copy)`，`I_access = D_hidden − D_visible`。报告每个 record、seed 的四格值、hidden−visible 变化及交互，并同时列正常 MSE、误报、事件覆盖和定位结果。

正文分别回答“隐藏目标是否改变检测”和“隐藏目标是否改变 controller 相对 copy 的增量”。工业结果与合成结果方向不同也有解释价值。主 mask factorial 的 visible 模型与本块 visible 模型不直接作单因素差值。

## 8. 第一优先级 已知关系合成机制证据

保留现有 Fig.3 的已知关系诊断及 issue4 的 equal-update 检查。其任务为四通道、128 点、已知 0/1 伙伴图，positive/negative/mixed 三种关系，以及共同目标统计下的 visible/hidden。原窗口级 JOINT、正常 q95 和 50% 异常窗口比例保留为该合成任务的独立合同。

优先工作是从生成器、冻结 checkpoint 和原始分数重建图表与 equal-update 对照，核对 18 次拟合、每格 1280 updates 的记录。工业模型变小、去 padding 或改变数据划分，不构成删除这份独立证据的理由。原表中的正常 MSE、AP、良性报警和全条件结果一起保留。

增强检查排在工业两套 factorial 之后：将通道 1 在原两频带内的完整 rFFT 系数（含噪声）乘以 `exp(iφ)`，反变换后仅替换指定时间片段；相位取 45°/180°，持续时间取 32/128 点。先核查 128 点、180°在浮点误差内对应原整窗符号翻转。32 点片段的起点从合法位置均匀抽取，并保存新的生成 seed。各格复用同一批正常窗口、冻结 checkpoint 和正常 q95，分别报告三种关系条件的 AP、检出率与良性报警。局部相位切换会引入边界变化，因此该面板用于扰动敏感性，完整频谱保持的论证仍对应原整窗干预。若原 checkpoint 不可取得或核查失败，复跑原 equal-update 18 个小模型作为单独恢复任务，计入实际资源。

完整的“跨频带换伙伴”新合成体系属于第三优先级，因为它回答另一项更具体的频段结构问题。

## 9. 第一优先级 固定告警下的 LOO 变量检查

参考检测器预先固定为本轮 **B/frequency** 三个 seed，TIME 分数、正常点 q99 阈值。该选择与 controller 是否获胜无关，直接复用 §6 的 B 组。

三种 readout 保持 Table 3 骨架：CATCH squared residual、LOO squared residual、LOO fit-RMS normalized residual。对每个 j，LOO 用 B 中其他观测预测 j，排除 j 及已确认的直接别名。Ridge 的 alpha 从 `{0.001,0.01,0.1,1,10,100}` 由正常 validation 的 T 平均 MSE 选择，一次冻结。fit-RMS 由 fit 残差计算，分数为 `e_j(t)^2 / max(RMS_fit,j,1e-6)^2`；保留每个目标的尺度。

固定参考告警后，两种定位时刻分别统计：

1. **样本时刻**：每个事件内首个正 CATCH 样本 `t_e`，用于回顾性检查。
2. **分数可用时刻**：该样本所在评分窗口的实际结束时刻 `q_e`，用于及时变量检查；若 q_e 已超过事件结束，端到端及时检索记失败。

三种 readout 在同一时刻，用截至该时刻的 trailing 64 秒平均逐目标能量排名；相同分数按固定字段 ID 排序。q_e 的排名使用截至 q_e 的当前片段，不回看整起事件挑最有利时刻。只计算第一套触发，不对一个事件反复尝试直到 Top-k 命中。

报告 Hit@1/3/5、Recall@k、及时检测+Top-k 联合成功、13 个 eligible 事件逐项结果及 seed 间 Jaccard。检测事件表仍覆盖全部 52 个。LOO 不改变本表告警；它自己的检测性能若展示，放独立行。

## 10. 第一优先级 离线评分与报告回放

### 10.1 离线点检测

TIME 为 fit-standardized 坐标下 T 的平方残差均值。主 AP、点 F1 和正常 point-FPR 使用明确的离线评分序列：连续段内非重叠 L 窗口；最后不足 L 的尾部用截至真实段末的完整 L 窗口计算，只取尚未覆盖的尾部点。长度不足 L 的段记录为不可评分。

点阈值 `τ_point` 为正常 calibration 上同样流程得到的点分数 q99，判断使用严格大于。每个点保存其实际窗口结束时刻 `available_at`。离线点 AP 可以回填到观测时间，及时性指标使用 available_at。不同方法只在共同有效支持上作配对比较；完整事件台账另保留不可评分情形。

### 10.2 报告周期

保留原报告“固定模型，改变重评分与发布周期”的问题。主比较使用 `R=L` 与 `R=128 秒`，L 固定为 §5 选出的值。三种候选 L 均大于 128，因此两种周期有明确区别；无需为了新方案改成 60 秒。

回放对每个连续段使用共同暖机 `t0=L−1`。完整报告时刻为 `q=t0+R−1+kR`，读取 `[q−L+1,q]`，只输出当前新报告区间的 R 个点。末尾不足 R 时，在真实段末追加部分报告，仅读取至该时刻并输出未覆盖的部分。共同比较支持为 t≥t0；短段与尾部均保留状态记录。Fig.5 中用于对照的离线事件覆盖也重新限制到这一共同支持，不能直接搬用全记录主表的计数。

报告分数为 `A(q)=max_t mean_j score_j(t)`，t 仅取当前新报告区间。每个 R 都在正常 calibration 使用相同回放流程得到 `τ_report,R=q99(A)`。表中分别保留两种阈值读法：

| 读法 | 阈值 | 回答的问题 |
|---|---|---|
| 原点阈值回放 | 固定 τ_point | 现有离线检测阈值在不同重评分/发布周期下产生什么结果 |
| 报告级正常校准 | 各 R 的 τ_report,R | 相同名义正常报告报警比例下的时机与负担取舍 |

两种 R 均重新推断，不能把旧长窗分数简单提前发布。正文主运行点采用报告级 q99，q97.5/q99.5 作为统一敏感性。阈值是正常校准工作点，后续正常记录上的实际误报需要测量。

### 10.3 报警、及时性和成本

连续正报告合并为 episode，不跨负报告合并。报警状态从报告可用时刻开始，持续到下一报告，段末截断。分别统计事件内有正报告、事件内有新 episode 起点，以及持续报警覆盖事件的比例。

及时事件命中要求至少一个正报告的 available_at 落在标注区间内，同时列每个报告网格中理论上存在报告机会的事件数。分钟精度标签给出边界不确定情形清单，不据其声称秒级响应精度。

正常负担同时报告：正报告比例、每正常小时新 episode 数、报警时间占比。纯正常记录单独给结果；攻击记录中另区分完全不与攻击重叠的误报 episode。一个持续很久的警报不会仅用“1 个 episode”概括。

成本按实际 L、R、输入数和 Monte Carlo 次数重新测量，包括预处理、模型、评分及数据回传。报告中另列 GPU 型号、batch=1 的中位数/p95 与峰值显存。原 <8 ms 和旧及时事件数不继承到新配置。available_at 的主表使用调度时钟；如计入实测计算延迟，另给明确的端到端列。

## 11. 第二优先级 直接增强现稿的实验

第一优先级形成完整表图后，依次处理以下模块。选择进入本轮的模块在读取第一批新攻击结果前写入任务清单；后续执行顺序可以较晚，设计不随效果正负改变。

### 11.1 物理先验

保持现稿 A2 的次要位置，使用 B/frequency。比较无先验、过程分组软先验、保持组规模的打乱分组、密度匹配通用稀疏正则；无先验复用 §6，另需 9 次正式拟合。

先验表达“同一控制组更可能提供有用上下文”的偏好。物理没有直接连线不等于统计上不应有关系；已知跨 loop 控制链与未知关系均豁免。用手册及官方 graph 建立字段到过程组的映射，并公开实际受罚边集合。

惩罚为受罚边有效 keep 概率的均值，候选强度 `{0.00125,0.005,0.02}`，通过正常 pilot 的 validation T-MSE 选一个非零强度；与无先验的正常误差一起报告。打乱组采用相同强度，且匹配受罚边数量；通用稀疏强度通过正常 pilot 匹配真实先验的非对角边密度。记录匹配误差、梯度量级和图变化。

一个固定打乱图用于该明确反例。若要给出针对一般随机先验的结论，预先增加两个独立置换，额外 6 次拟合。默认稿不要求这一扩展。

### 11.2 评分敏感性

固定已训练模型与主 TIME 告警，补充 TIME、FREQ、JOINT 的同事件排名；另外各评分独立正常校准后的检测另表展示。FREQ 用发布复数模局部 patch 误差与几何覆盖回填，局部 patch=32、stride=1；JOINT=`TIME+0.05×FREQ`。原始 fit-standardized 残差为主，calibration residual-scale 归一化单列。

本模块不增加神经网络拟合，不替换 LOO Table 3，也不将更好看的评分追认为主 AP。

### 11.3 与主线最接近的稳健性

先完成 §8 的弱/局部合成扰动、copy 来源描述、正常 mask 密度与推断方差，以及 E-only IF。这些工作直接帮助解释原结果。

若需要正式检验 copy 选择，用三份预先给定、均排除 T 及其别名的非目标来源集合；主集合已完成，新增两个 copy 集合 × frequency/shared × 三 seeds，共额外 12 次拟合。仅绘制已有输入的统计不能替代此训练敏感性。它不属于最小主包。

## 12. 第三优先级 新问题与更大扩展

下列每项都可成为额外核心问题，但应在现稿证据链完成后再执行。它们以独立模块进入附录；只有形成清楚的新发现时才扩充正文。

| 模块 | 问题与最小对照 | 额外正式神经网络拟合 |
|---|---|---:|
| RevIN 适用边界 | B/controller × frequency，RevIN-off 重训；on 复用主矩阵，比较正常漂移与不同异常类型 | 6 |
| HAI 发布算子参考 | 同数据、容量和 TIME 目标合同下，frequency 的 controller/copy 恢复发布 attention、更新和独立 patch 采样；只检查 controller 增量的跨实现表现 | 6 |
| GDN | B/controller，过去输入预测 T，三个 seed；作为预测型关系基线 | 6 |
| CI/CD 端点 | CI 只保留自边、CD 全开，关闭关系发现辅助项；CD 做 B/controller，CI 可只做 B，均三个 seed | CD 6，CI 3 |
| 更广 HAIEnd | 从手册/graph 冻结更广 E；frequency/shared 各三 seed，B 复用；先回答新增集合整体相对 B 的效果 | 6，完整等宽冗余对照另加 6 |
| 失配 context | 主三字段采用正常 donor 窗口，frequency/shared 各三 seed；检验对关系失配的敏感性 | 6 |
| SWaT 实现桥接 | label 下 released/strict attention × released/current-gradient alternating；官方基线复用 | 9 |
| 跨频带伙伴合成 | 同一伙伴、不同伙伴、无可靠伙伴，frequency/shared，两种模型同任务；五个独立生成重复 | 30 个小模型 |

更广 E 保留物理新增观测和语义明确的内部状态，区分同刻确定派生量与需要历史记忆的控制状态；相对有限 B 窗口可用的信息才是研究对象。字段扩大不能沿用三字段结果的结论。

失配 context 在 fit/validation/calibration 中分别从本 split、同 run、相距至少 4L 的正常窗口取 donor；攻击期从冻结正常 donor 库取样。它改变同步关系，也使测试期 context 不包含相应攻击，故属于失配正常观测诊断。该设计不替代 controller−copy 主交互。

HAI 发布算子参考仅支持 frequency 下增量的比较；若要声称 I_mask 跨实现成立，还需 shared 的 controller/copy 三 seeds，另加 6 次。实现桥接的四格结果不用于挑本轮主模型。

## 13. 统计、图表和结论规则

每项主比较保留三个 seed、两个攻击 record 的完整结果。AP 逐 record 计算后等权平均，同时列各记录正例率与有效样本数；合并全部点的 pooled AP 放附表。seed 均值与 sample SD 描述训练变异，交互直接对配对差值计算。

事件指标提供分子/分母及逐事件表。需要区间时，采用配对的完整事件与正常时间块重采样；连续秒点不作为独立重复。历史记录已被分析过，正文用一句话交代本轮为冻结设计后的回顾性重评，局限集中在结论部分。

| 主要图表 | 展示内容 | 结果后允许更新的部分 |
|---|---|---|
| Fig.1 | 两套 factorial 与固定告警 readout 的流程 | 输入数、copy 来源、模型版本 |
| Fig.2 | controller−copy、mask 交互；旁列 controller−B | 数值、方向、稳定性及解释 |
| Fig.3 | 已知关系下 visible/hidden 与等更新检查 | 核查后的原证据；新弱扰动可加面板 |
| Fig.4 | 工业 access 四格及 I_access | 数值、正常负担、跨记录差异 |
| Table 3 | 同一 CATCH 告警下三种变量排序 | 告警、定位与及时成功计数 |
| Fig.5 | 报告周期、时钟机会、及时命中、正常负担 | 全部运行点与成本 |
| A2/A7 | 物理先验、方法版本、容量与实现差异 | 所采用模块和精确参数 |

案例按事件元数据预定：最早 eligible 事件、最长 eligible 事件、一个完整正常工况变化片段。完整成功/失败台账先生成，再用案例解释模型行为。图中显示目标、预测、阈值、观测时间与报告时间，不只给一张 attention 热图。

结论按实际结果回答三件事：新增字段的增量、它对 mask/access 的依赖、固定告警下变量排序与报告周期的取舍。正常重构更准确、AP 更高、事件更及时、定位更好是不同结果，分别由相应证据支持。

## 14. 工作量与执行顺序

### 14.1 第一优先级主包

| 工作 | 正式神经网络拟合数 | 主要交付 |
|---|---:|---|
| 字段、对齐、标签、代码语义及正常 pilot | 单独计 pilot | 输入/划分/版本 manifest、正常曲线、成本 |
| 主 mask 四格 | 12 | Fig.2 主结果 |
| 自然 B 的 frequency/shared | 6 | 实际增量检查、固定告警参考 |
| access 四格 | 12 | Fig.4 |
| 官方 SWaT score/label | 6 | 复现背景与版本表 |
| 已知关系合成证据重放 | 0；恢复重训时另计 18 | Fig.3 |
| PCA、IF、LOO、固定告警检查、报告回放 | 0 次神经网络拟合；含 CPU 拟合和新推断 | 方法表、Table 3、Fig.5 |
| **主包合计** | **36** | 保留原 report 三条问题的完整结果链 |

先完成主包，再加物理先验 9 次，得到 **45 次正式拟合的推荐增强版**。SWaT 额外正常校准适配、第三优先级模块、额外 copy/置换敏感性和合成恢复重训均另列，不隐含在 36/45 中。

pilot 的上限也必须计入排期：L 选择为 3×2000 updates；预算诊断为六条最长 8000 updates 的连续轨迹，另有正常评分与参数选择成本。预检给出完整 fit、验证、15-view access 推断、8-draw 评分、checkpoint 存储和绘图耗时，不能只用单步训练速度估算总工期。

### 14.2 运行顺序

1. 冻结字段与评价人口，生成新版输入及 split，核查官方/项目代码边界。
2. 完成正常 pilot，固定 L、batch、U、推断次数及资源清单；提交代码和协议。
3. 优先训练主 mask 四格、自然 B 两格和 access 四格；SWaT 独立并行安排。
4. 各实验块的全部 seeds/checkpoints/正常阈值冻结后，统一计算该块攻击预测与指标。完整分析清单在第一次新攻击评价前冻结。
5. 复用自然 B 参考输出计算 LOO 检索，重算各报告周期和报告级校准；核查旧合成证据。
6. 完成 Fig.2–5、Table 3、方法基线、案例和报告数值更新，再执行已登记的增强模块。
7. 另一位组员从干净 checkout 完成至少一次数据准备到评分/图表的复跑，保存自己的命令、环境和核对记录。

课程通知所列 Poster 截止为 **2026-11-27 23:59**、Poster Session 为 **12-04 15:00–16:20**、最终 ZIP 截止为 **12-11 23:59**、同伴评价截止为 **12-18 23:59**。以课程正式后续通知为准。建议在 Poster 截止前至少留出两天用于结果解释、制图与组员演练；扩展任务不挤占该交付时间。

## 15. 报告改动范围与冻结交付

保留标题、Introduction 的问题结构、两套 factorial、§3.3–3.5 和 §4.3.2–4.3.6 的任务顺序。主要方法文字改动集中于自然输入数、copy 来源、正常划分、小模型/训练预算、mask 配对随机性和报告校准。表图及结论从新结果成套更新。

允许旧合成实验以完整独立身份继续支持 Fig.3；被新模型、新数据划分或新告警替代的工业结果进入历史归档。每张图绑定自己的代码版本、数据支持、checkpoint 和评分合同，新检测数字与旧定位/耗时不混接。

运行前冻结包包括：代码 SHA 和补丁清单，原始数据 SHA，T/B/E/copy 名单，语义来源，split 与断点，事件和定位名单，L/patch/batch/U，实际生效的配置，loss/optimizer，RNG，checkpoint 选择，点与报告阈值，两个时钟的 ranking 规则，任务矩阵及成本。图表从小型 CSV/JSON 自动生成，保留完整失败与正常诊断记录。

最终 README 提供数据访问、环境、训练、评分和图表生成命令。公开数据的下载方法需验证可用；若有课程允许的数据提供例外，写明样例能重现哪些结果。组员分别负责复现与数据、mask factorial、access/合成、LOO/报告时钟，并交叉复跑。报告按课程要求记录实际分工和 AIGC 使用。

## 16. 本稿依据

- [课程评分表](</home/leo/Documents/year4pj/dm/dm/2026 AIAA3111 Course Project/02. Project_Assessment_Rubrics(2).pdf>)、[项目指南](</home/leo/Documents/year4pj/dm/dm/2026 AIAA3111 Course Project/03. Project(2).pdf>)、[课程通知](</home/leo/Documents/year4pj/dm/dm/2026 AIAA3111 Course Project/01. Group Project Notice(1).pdf>)。
- [原 proposal](/home/leo/Documents/year4pj/dm/dm/proposal.tex)、[report 修改映射](../../../output/report_review_2026-11-18/REPORT_CHANGE_MAP.md)。报告章节定位依据该映射的现稿摘录，本次未核对在线 Google Docs。
- [11 月 17 日设计](EXPERIMENT_REDESIGN_2026-11-17.md)、[论文代码合同](CATCH_PAPER_CODE_CONTRACT_2026-11-17.md)、[核查脚本](official_contract_probe.py)。
- [官方 CATCH 固定提交](https://github.com/decisionintelligence/CATCH/tree/3647c69be5eb56649b072596cf89098e689e20c3)、[论文 v5](https://arxiv.org/html/2410.12261v5)、[官方 HAI 技术手册](https://github.com/icsdataset/hai/blob/master/hai_dataset_technical_details.pdf)，手册印刷页 7–8、15、21–23 的控制关系及字段表。
- [既有 mask factorial](../../experiments/repeatability/PROTOCOL.md)、[工业 access 协议](../../experiments/issue4/INDUSTRIAL_PROTOCOL.md)、[target 输入路径](../../experiments/issue4/views.py)、[equal-update 合成证据](../../experiments/issue4/SYNTHETIC_RESULTS.md)、[固定告警检查](../../experiments/inspection_cases/PROTOCOL.md)、[test2 标签对齐](../../experiments/hai/TEST2_ALIGNMENT_ADDENDUM.md)。
