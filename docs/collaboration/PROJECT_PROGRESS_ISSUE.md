# Project 整体进度与证据导航：从 CATCH 复现到工业观测、关系与报警效用

本 issue 作为长期协作入口，记录**已经做了什么、为什么做、结果支持什么，以及证据在哪里**。历史研究记录截至 **2026-10-28**，本轮新增证据与协作整理更新于 **2026-10-31**。历史链接固定到提交 `d044cf0c2eb7fef2ecf267be05d65a91d87bbf54`；本轮读出、案例、SWaT 小证据和报告另用结果提交固定链接，避免后续改动悄悄改变引用。

核心问题沿用 proposal，也与 [#1 的研究主线梳理](https://github.com/LiYian2/DataMiningProject/issues/1)一致：

> **额外的工业观测，经 CATCH 的频率相关通道关系建模，能否改善异常检测和变量定位？这些信息与关系在什么条件下有用，又在什么条件下失效？**

上下文、结构先验、信息路径和定位是围绕这个问题的不同对照，不要求强行拼成一个模型。正常工况变化、持续异常和分数何时可用，用来检验结果的实际意义。当前有可复核的机制证据和局部改进，**没有经过完整验证的、全面胜出的新检测器，也不声称算法首创或新 SOTA**。

**当前状态：**历史有界研究与技术交付已完成；10月31日的固定 CATCH 报警读出比较、真实/正常案例，以及**C3八次新拟合、评价和完整三种子汇总均已完成**。C3的TIME AP交互每条记录都是两正一负；test1覆盖交互三种子均正，同时误报片段交互也均正且不利。原 proposal 的完整网格与全部变体三种子继续按缩减范围记录，不能写“全部 proposal 已完成”。英文可编辑报告及海报讲稿已有 AI-assisted 草稿；学生核验改写、正式海报展示、独立复跑和成员理解仍须完成。最新状态以 [CONTINUATION][continuation-current] 和实际结果为准；历史文档里的“下一步”“train4 未读”不能视为现在状态。逐项原承诺见 [proposal 覆盖审计][coverage]。

## 1. 起点：先确认复现与比较口径，再解释 CATCH 的表现

**触发观察。** 我们最初要复现 SWaT，并与 PCA reconstruction、Isolation Forest 比较。环境迁移到 Python 3.13.16 / PyTorch 2.13.0+cu126；兼容补丁、依赖锁、数据版本、源码和运行结果分别保留。

**先解决“比的是否同一件事”。** 官方 `detect_score` 和 `detect_label` 是两个不同 profile：窗口、训练设置、阈值来源均不同。score 的论文口径保留未评分尾部补零；label 的发布阈值使用训练与测试的**分数分布**，不是我们的正常校准 q99。它们不能混成一张“正常阈值下检测表现”表。

- 官方 profile 各运行 seeds 2021/2022/2023。score ROC-AUC 分别为 **0.34557 / 0.34800 / 0.34641**，论文 v5 为 **0.345**；label affiliation F1 为 **0.75633 / 0.73047 / 0.72713**，论文为 **0.755**。2021 的 label 很接近发布值，不能把这一点写成三个种子都精确复现。
- 另建公平操作比较：相同 fit/scaler、相同正常 q99 规则、共同 **448,512** 个实际评分点，不做 point adjustment、不用测试标签选阈值。seed2021 的 CATCH-score / PCA / IF AP 为 **0.16311 / 0.71743 / 0.72908**；PCA 虽 AP 高，标签正常点 FPR 却达 **71.45%**。PCA/IF 是本项目清楚定义的 sklearn 基线，不是论文 TODS/Merlion wrapper 的逐项复现。

**得到的动机。** 不能把低 CATCH 分数直接当作迁移实现失败，也不能因 PCA 的 AP 高就认定它可用。需要解释：为什么模型对某些异常不敏感，正常工况又为何触发大量报警？

证据：[SWaT 固定协议与运行入口][swat]；[实验合同 S0/S1][contracts]；[本轮恢复的原始逐 seed 小证据][swat-evidence]。36 个原始文件已逐字节核对，未重训。发布 score 三种子均值±样本 SD 为 **0.346660±0.001233**，label 为 **0.737978±0.015982**；共同评价 score ROC 的 **0.344326±0.001237** 属于不同尾部/行支持，不能混用。PCA 确定性拟合不制造三种子标准差。

## 2. SWaT 的问题如何定位：数据形态、RevIN 与真实数值故障分开诊断

**观察 → 假设。** 最长 SWaT 标签段有 **35,900** 点，占异常点约 **65.73%**。其中完整 2048 窗口的常量通道中位数为 **32/51**，正常测试为 **18/51**；标准化绝对水平较大，CATCH 分数却明显偏低。完整行重复最长只有 3 点，不能归因为整段所有传感器冻结。于是结合 CATCH 的 own-RevIN 路径检验“整窗水平被去除又还原”的解释。

**控制实验。** 在非仿射 RevIN、匹配随机掩码和固定评分条件下，窗口常量平移保持重建残差的代数性质得到数值验证。1024/2048 窗口比较实际完成，但参数量也从约 **8,000 万**变为 **3.87 亿**，不能将差异全部归于时间尺度；4096 在第 2 轮发生 NaN，保留失败而不填入性能结果。

关闭 RevIN 的完整训练也出现 NaN，因此先捕获首个非有限值，而非拿一个组件风险当作训练根因：第 2 轮 batch518、forward12830，输入/参数/logit 有限，最大 logit **17.2363**，一个 sigmoid 概率舍入为 1，随后 log-odds 路径产生 NaN。保存全模型、输入和 RNG 后，同批重放复现失败；使用保持原概率的 **`[a,-a]` logits** 后，前向、loss、反向梯度有限。**这确认该次 no-RevIN 故障，不解释尚未定位的 4096 故障。**

**结果与决定。** 在同一 446,464 点匹配支持上，稳定采样的 RevIN→no-RevIN：AP **0.16088→0.71991**，但正常 FPR **1.784%→66.310%**；最长事件内部覆盖 **4.36%→100%**。恢复水平敏感性有代价，不能称总体检测改进。随后按事前固定的正常尺度与等权规则比较 CATCH+全局水平、CATCH+PCA，两者均有严重误报且 AP 低于简单基线，保留负结果，没有用测试标签救权重。

证据：[数值捕获、匹配修复、窗口和融合实测记录][early]；[最小稳定 sampler][stable]；[融合冻结协议][fusion]。兼容补丁、数值修复、研究性模型变化在 [合同][contracts] 中分开记录。

## 3. 转到 HAI：扩大正常覆盖，并把“增加输入”变成固定目标实验

**观察 → 诊断。** 早期 HAI 全 86 通道 pilot 的正常训练/校准覆盖很窄。扩大正常时间覆盖后，test1 PCA AP 从 **0.35958→0.69454**，CATCH 从 **0.20146→0.24253**。只改旧 PCA 阈值并不能重现 AP 改善；分量数、拟合尺度和正常残差结构都改变了。这个前后比较同时改了多个因素，不能称单因素因果证据。

旧方法冻结后曾做 test2 确认：PCA/CATCH/IF AP 分别 **0.32587 / 0.24004 / 0.07835**；PCA 的 AP 领先并不等于所有指标领先，PCA 与 CATCH F1 接近，PCA 正常误报更高。test2 标签只有分钟精度，核对原行序和每行分钟一致后评价，未伪造秒级标签或进行 duplicate-key join。**这一确认记录保留，但 test1/test2 此后均已参与开发，后续结果不能再次叫独立测试。**

**研究设计转变。** HAIEnd 是同一实验的控制器内部视角，适合问额外观测是否有用。我们按唯一连续时间戳严格相交，窗口不跨记录；后期固定 **T15 锅炉测量目标**，原 **base29=T15+14 个既有控制量**，再改变额外 context。base29 不是 target-only；HAI/HAIEnd 也不是两个独立泛化数据集。

后期 R50 合同统一 50 槽、393,216 fit 点、12 epochs/1,152 updates、正常 validation 选 checkpoint、独立正常 calibration pooled q99，固定 T15 重构和评分。它与早期全 86 目标、21 输入有限训练等合同分表，不跨族只凭一个指标升降归因。

证据：[早期 HAI 扩展与 test2 记录][early]；[R50/其他实验合同与精确切分][contracts]；[配对上下文结果][relations]。

## 4. 先问数据是否提供新信息：冗余、语义与局部价值

**假设。** 控制器内部字段可能提供额外工况，也可能只是已有量的副本、变换或常量。增加维度不自动等于增加独立信息。

**控制与结果。** 用正常 fit 学习、在五段正常记录评价的 Ridge 发现，所选 **21 个 End 字段中 18 个**从 base29 预测的 R² 在每段均 **>0.99**。完整 225 字段审计进一步保留不可预测部分，而未将这 21 列概括为整个 End 数据。后期 real3 的 `DM-PWIT-03 / DM-HT01-D / DM-TWIT-04` 来自另一轮正常数据信息筛选，**不是早期 21 列里“去掉 18 列后剩余的三列”**。随后 real/copy/noise/stale 小对照发现，固定三字段对部分目标有正常预测价值：TIT01 MSE 的明显下降主要来自回水箱温度，但该 screen 的 train3 自身阈值误报也从约 **0.28%→2.60%**。这只说明局部预测价值，不能直接当作 CATCH 的检测增益。

**语义审计是必要前提。** 35 项手册对应全部检查，另保留一项事前声明的温度替代：DM-TIT02 的描述与数值更支持 P1_TIT02，而非表内 P1_TIT03。10 对常量无法识别 affine/lag；别名和范围冲突仍未认证。没有默默修改既有输入、关系图或定位真值。“可预测”不是因果冗余，“数值接近”也不是物理接线认证。

证据：[21 字段审计与输入对照][relations]；[完整 225 字段与时间结构审计][observability]；[35 项语义审计][semantics]；[局部信息价值与结论范围][claims]。

## 5. 再问 CATCH 如何用这些信息：掩码语义、频率关系与输入交互

**先验证实现语义。** 早期把单位矩阵传给原 attention，并未产生严格独立通道：有限负 sentinel 经缩放后，名义屏蔽边仍有权重，单位矩阵控制平均约 **24.38%** 注意力质量落在名义禁止边。改为 softmax 前严格 `-inf`，实际屏蔽质量为 0，再匹配重训。**这是研究控制的语义改变，不是代数等价兼容补丁，也不能据此宣称推翻论文另一套 CI 实验。**

**从初筛到完整预算。** 早期 21 输入、249 更新比较只能作为 screen；后续 R50 在等槽数、等初始化、等更新下比较真实 End、复制、噪声、零槽。真实输入的部分 AP 小增幅可被复制/噪声近似重现，正常预测与扰动覆盖也没有统一优势。固定权重替换 context 可测得小幅预测变化，说明存在功能使用，但“使用了”不等于“有用”。

再完成 C3 的 real3/copy3×frequency/shared，以及 M6 的 **real3/zero×frequency/shared/strict-independent**。M6 的 TIME、real−zero 结果为：

| 关系方式 | test1 ΔAP | test2 ΔAP | test2 事件宏平均覆盖变化 |
|---|---:|---:|---:|
| frequency-specific | +0.003582 | +0.001369 | −0.1277 个百分点 |
| shared | +0.001431 | −0.000077 | +0.0894 个百分点 |
| strict-independent | −0.000301 | +0.000683 | +0.0662 个百分点 |

所有 mask/score/record 的最大绝对 AP 差中之差为 **0.003883**。唯一事件命中翻转 A212，只多报警 **1/128** 点，copy3 也有同样命中；真实输入并未带来一致持续覆盖收益。每格短 probe 命中 100%，平均覆盖却只有约 **19.4%–22.5%**。

**当时范围。** 这些历史 C3/M6 结果都只有 seed2021；普通 CATCH 参考的三个训练 seed 不能给这些交互提供置信区间。2026-10-31 的 C3 配对重复另见本轮补充，M6 不因此变成三种子。real−copy 与 real−zero 是不同效应，必须分表。严格独立 forward 仍有共享参数和 all-token 辅助训练路径；名义参数相等不等于有效容量完全相同。结果支持“小而异质的单种子效应”，不支持等价或频率关系普遍无用。

证据：[早期掩码语义与评分审计][mask-early]；[C3 冻结设计][c3]；[M6 完整结果及原始表位置][m6]；[M6 独立结果审查][m6-review]。

### 5.1 10月31日新增：C3核心交互的三配对训练种子

按冻结设计，保留原seed2021四格，新增3021/4021各四格：frequency-real3、frequency-copy3、shared-real3、shared-copy3，**八次新拟合全部完成**，每臂12 epochs/1152更新。评价及汇总也已完成。每个seed内初始化、训练顺序及随机消耗配对；跨seed初始化不同，评价RNG固定。旧初始化器硬编码2021的问题由独立入口显式解决，没有把普通CATCH参考或单纯推理随机性冒充训练重复。

主量是 `I=(AP_frequency,real−AP_frequency,copy)−(AP_shared,real−AP_shared,copy)`，主展示TIME；以下均为**0–1 AP尺度**，不是百分比。两个已观察test记录分开，不混池：

| seed或统计量 | test1 AP交互 | test2 AP交互 |
|---|---:|---:|
| 2021 | +0.000512115 | +0.001274204 |
| 3021 | +0.001219074 | +0.000768545 |
| 4021 | −0.001057113 | −0.000079672 |
| 均值±样本SD | +0.000224692±0.001164996 | +0.000654359±0.000684123 |
| 最小→最大 | −0.001057113→+0.001219074 | −0.000079672→+0.001274204 |
| 正/零/负seed数 | 2/0/1 | 2/0/1 |

**这不是“所有指标都负向”或“证明无效”。** test1的事件宏平均覆盖交互为 **+0.5188±0.1407个百分点，三个seed均正**；test2为 **+0.0055±0.0950个百分点，方向混合**。但test1误报片段/正常小时的交互也三个seed均正，均值 **+0.5253±0.2712/h**，对负担而言不利；test2为 **+0.2607±0.2770/h**，方向混合。正常点FPR交互均值/SD分别 **−0.0053±0.0760个百分点**、**+0.0041±0.0145个百分点**，与片段数不必同向。

上述都是**差中之差**，不能误写成“真实输入绝对增加了所有seed的误报”。例如3021/test1，frequency-real比copy少0.1433片段/h，shared-real比copy少0.3581/h，所以交互仍为+0.2149/h。每臂原值与real−copy差保留在[完整检测对照][repeatability-detection]，不能只看交互符号。

FREQUENCY/JOINT和全部正常/定位表均保留。例如test2 FREQUENCY AP交互三个seed均正，均值+0.000183484；这不替换事前主展示TIME。TIME的13事件整段定位交互指标在三seed均为0，也不意味着完整排名相同或根因认证。总体支持的是**小且依赖指标/记录的交互、有限训练重复性与操作取舍**；三个seed不是独立工厂样本，不作显著性、等价或新holdout宣称。只完成预定八次拟合，没有因结果符号追加seed。M6、LP及其他分支不会因此升级为三种子。

证据：[新重复协议][repeatability-protocol]、[TIME逐seed][repeatability-primary-each]、[TIME均值/SD/范围][repeatability-primary-summary]、[全部汇总及manifest][repeatability-summary]、[三指标主图][repeatability-figure]。图的误差棒是样本SD，不是总体置信区间。

## 6. 改进尝试的动机与效果：正常预测好，为什么仍不够？

围绕“关系能否保留异常，而非只拟合正常”做了几类不同的受控尝试，均保留强简单对照与停止条件：

| 尝试及动机 | 控制与实际结果 | 对研究问题的贡献 |
|---|---|---|
| 已知指令—反馈配对，替代可能不稳的稠密条件回归 | 早期 train2 真实配对把 FPR 8.06% 降到 0.73%；冻结 train3 确认仍达 10.01%，合成目标 Hit@1 由 99.79% 降至 3.96%。与错误配对、同稀疏度相关性选边一起保留 | 物理对应有局部相对收益，但正常背景偏差可继续主导排名，不能承诺可靠定位 |
| GDN 学得关系 vs 同参数自边：排查关系混合是否损伤预测 | 三个配对种子的 validation MSE 比为 172.7 / 152.5 / 165.7；自边大幅改善正常预测，却降低持续偏移覆盖。上一时刻预测对长度 128 的阶跃只保留边界，新增覆盖恰为 1/128 | 正常 MSE、事件 hit 和持续覆盖各回答不同问题；适配 GDN 不是原官方精确复现，也不是与 CATCH 等信息访问/算力的纯架构比较 |
| 排除目标内容及自身统计（P4），再加目标身份×可见工况（SI4） | SI4 的 11 相对 00 在 train3 MSE 改善 33.95%，却有两个验证期 FPR>2%，step512 新覆盖 4.73%，LOO29 为 96.13%；主候选 19 条门槛中 11 条失败 | 接口确实被用到，正常预测也有收益，但未形成合格报警；selected-target loss、15 视图和新增参数均另记，不能当成 full15 参考的单因素消融 |
| CATCH 文档软回路先验 LP | 同时训练 physical/shuffled/weak/generic；generic 的平均密度匹配成功。主臂相对 reference 的342条已知非self边 pooled expected density仅变 −0.01969 个百分点；step512 内部新覆盖 0.1795%，step128 为 0，16 条门槛 8 条失败 | 未通过预定实用门槛，且实测干预温和；不外推“物理知识无用”，也不追加更强参数救同一候选 |
| 条件尺度减少 LOO 正常误报 | 最坏正常 FPR 从 0.3418% 降至 0.0092%，但 step512 新覆盖从 96.13% 降至 57.72%，600 单目标联合 Hit@1 从 83.5% 降至 67%；constant/rolled 控制保留 | 低误报可能同时损失异常证据；不能只报未触发报警时较好的排名 |
| 固定 CATCH 的跨回路干预与闭合图 | 256 个非零剂量案例、1,024 个跨组响应，四个入口格均未过训练门槛；闭合图确能实现精确隔离，但正确与错误组都能隔离 | 静态可达性与实现隔离不等于显著的实际污染或工程语义收益，因此没有继续闭合图训练 |

证据依次为：[早期条件关系与 train3 确认][context]、[GDN 三种子诊断][relations]、[P4 等合同边界][contracts]与[SI4 实测][si4]、[LP 结果][lp]、[条件尺度][scale]、[跨回路筛查与后续全目标诊断][graph]。这些门槛相互相关，通过/失败条数不是独立统计检验。

## 7. 把机制测试扩到检测与定位：真实攻击、弱扰动和强简单对照

**持续覆盖。** 固定正常背景、多目标、等 RMS 的时长/形态 atlas 显示，CATCH 的新增覆盖从 8 点阶跃 **100%** 降到 512 点阶跃 **6.55%**，而事件联合 Hit@1 仍可全部成功。PCA/LOO 保留另一类持续响应，但也有子空间盲区和正常迁移代价。恢复异常响应不保证越过各自正常阈值；评分函数改善不能自动归因于频率关系学习。[响应图谱与全部对照][observability]

**真实攻击的真值边界。** 检测保留全部 **52** 事件；其中只有 **13** 个事件与 T15 内明确命名的直接目标有部分交集，没有任何一个覆盖全部文档目标。没有把命令改成位置、过程响应改成攻击源，也没有给 IF 编造残差定位。普通 CATCH 的三个完整训练 seed 已有真实攻击评估：重复的 top1 排名仍可能不命中直接目标，稳定性不能认证解释正确。[真值构造][eligibility]、[参考种子评价协议][seed]

**局部可保留的改进。** 固定 LOO29 预测器、检测分数和阈值，只改变报警后的变量推荐。原始残差容易被 PCV02 背景误差支配；fit-RMS 尺度标准化和传播匹配 GLRT 都改善部分排名，但 GLRT 没有显示超过 RMS 的额外价值。新生成的 600 个弱单目标案例中，整段事件联合 Top1 从 raw **12/600** 到 RMS/GLRT **122/600**；只有 **148/600** 被检测，平均覆盖 **6.893%**，所以不能只报“检出后 82.43% 准确率”。双目标 120 例两者都在前二，RMS **37/120**，GLRT **26/120**。context-only 改值没有 T15 原因真值，不计虚构根因准确率。[定位压力测试、代数边界与全部分母][next19]

另一个保留数值及功率谱的循环移位 screen，检验相对时序信息：分频率复数候选仅通过 12 项中的 2 项；固定 CATCH 在 480 个单目标位移上无新增报警。循环接缝、窗口切分与自身目标访问均限制解释，不能将此写成对所有真实时钟故障或频率模型的否定。它回答另一个明确问题，未被包装成定位改进的一部分。[时序 screen][next19]

## 8. 最近补齐实际使用条件：首次报警、正常迁移与输出时钟

**不用事件结束位置做读出。** 每时刻只用之前 64 点残差贡献排序，原模型、报警和阈值不变。真实 13 个部分可评价事件中，LOO 首次报警联合 Top1 为 raw **5/13**、fit-RMS **7/13**；漏检仍在分母，属于已看攻击的开发性复查。CATCH 三个已有训练 seed 各检测 12/13，但首次报警 raw/calibration-RMS Top1 都为 **0/13**。尾随读出不会把离线 CATCH 本身变成在线模型。

**首次未读正常期确认。** 冻结后首次读取 train4 的 **196,608** 个完整窗口点，约 **54.61 小时**。LOO 正常 FPR 为 **25.1175%**，固定 CATCH 为 **1.0462%**；LOO 的 fit-RMS 完整迁移门槛因此失败。其弱扰动覆盖 26.90% 中，配对正常背景本来已报警 25.00%，真正新增仅 **2.066%**。误报段数少也可能只是报警持续更久。

全目标、八等长时段诊断显示：PCV02 占 LOO **误报点残差能量的 90.94%**。正常阀位由前六段约 11.67–11.69% 升至后两段 12.26–12.27%，预测未跟上；后两段 FPR 为 **97.59% / 100%**。正负偏差在全记录平均中抵消，因此整体均值看不见局部失效。这里没有删除通道、重新居中或重调阈值。

**分数何时真正可用。** 原配置离线 2048 点窗口可以回填点分数，却要等窗口观测结束。旧支持口径 CATCH 命中 34/52，但只有 **2/52** 事件能在事件结束前获得首次阳性分数。窗口末端是忽略计算/传输后的可用延迟下界，因此2/52是及时事件数的乐观上界，不是实测在线时延。另行冻结同权重、历史 2048 点、每 128 秒输出末尾 128 点的单一 screen，在相同 1920 点暖机支持下：

| 方式 | 事件检出/52 | 事件结束前可获得报警/52 | 事件平均覆盖 | 首次报警 raw 联合 Top1/13 |
|---|---:|---:|---:|---:|
| 原 offline2048 | 33 | 2 | 33.60% | 0 |
| 历史窗口 report128 | 35 | 25 | 33.65% | 1 |
| LOO | 22 | 22 | 15.18% | 5 |

report128 的及时性有明显收益，但 test1/test2 AP **0.3573/0.3190→0.3228/0.2740**，validation1 正常 FPR **2.6184%** 超过预定 2%，因此 STOP。暖机内 A101 保留为漏报，不能把 33/52 与旧支持的 34/52 混算。report128 仍有最多 127 秒批量等待，未计运算/传输；后来这次 screen 的 train4 已是开发数据，不能再叫第二次 holdout。

证据：[完整 triage 结果][triage]、[初始冻结协议][triage-protocol]、[历史窗口协议][stream-protocol]、[逐真实事件与小型数表][triage-evidence]、[正常工况图][drift-figure]。全部 93 份主 manifest 产品本地 SHA256 已核对，最初 JSON 序列化失败与不改科学规则的修复记录均保留。

### 8.1 10月31日新增：报警保持不变，推荐变量是否更有用？

这是对 [#1](https://github.com/LiYian2/DataMiningProject/issues/1) 可选读出建议的实际执行，**已不再是未运行提案**。使用三个已有 R50 CATCH 参考模型的原 TIME 分数、阈值和逐点报警，不重新拟合或推理；它们不同于另行重复的 C3 四格模型。先 exact 重建旧520行真实事件表及8个攻击 score 数组，再比较 CATCH raw、LOO raw、LOO fit-RMS 的尾随64点读出。

每个种子均保留 **34/52 检出、2/52 首阳性分数在事件结束前可用**。13个部分目标事件中，各检出12个，只有1个可及时报告。下面每格的三元数按 seeds **2021 / 3021 / 4021** 排列；联合分母一律13，漏检和晚到均保留：

| 读出 | 首阳性样本t的联合Top1 | 报告时刻q的联合Top1 | q时Top1且事件尚未结束 | q时联合Top5 |
|---|---:|---:|---:|---:|
| CATCH raw | 0 / 0 / 0 | 1 / 0 / 1 | 0 / 0 / 1 | 6 / 6 / 6 |
| LOO raw | 1 / 1 / 1 | 0 / 0 / 0 | 0 / 0 / 0 | 4 / 4 / 4 |
| LOO fit-RMS | 3 / 3 / 3 | 2 / 2 / 2 | 1 / 1 / 1 | 4 / 4 / 4 |

q定义为 `floor(t/2048)×2048+2047`；报告读出使用**q当时**最近64点，而非将t时排名偷偷回填到q。fit-RMS的Top1有局部收益，但**报告Top5只有4/13，低于CATCH raw的6/13**；Top3也不是一致改善（RMS3/13，对CATCH4/3/1）。必须保留完整k值和逐事件表，不能只展示最有利的Top1。

及时事件数忽略计算和传输延迟，是乐观上限。test2 的秒级事件位置沿用原始行序：特征连续1Hz，标签时间戳只精确到分钟，每行分钟相符，但分钟内标签顺序不能独立认证。因此 A233 的时长、延迟和 before-end 计数都以这一已审计映射为条件，不能说是独立认证的物理攻击时刻；也没有依据检测效果选择对齐方式。见[原始对齐附注](https://github.com/LiYian2/DataMiningProject/blob/d044cf0c2eb7fef2ecf267be05d65a91d87bbf54/experiments/hai/TEST2_ALIGNMENT_ADDENDUM.md)。

这也解释了为什么前述LOO自身首次报警的**7/13**不能沿用：检测器不同时，读取变量证据的时刻不同。固定CATCH报警后的RMS是样本时刻3/13、报告时刻2/13、结束前1/13，**没有改善检测、误报或离线等待，也不证明可靠实时根因定位**。其余39个没有合适直接目标的事件仍参加检测，不补造定位真值。只有seed2021有本轮已有train4 CATCH确认，不能为另两个参考种子虚构正常迁移FPR。

**两例按元数据事前选定，未按效果挑选。** 固定seed2021作图；三个种子的每秒小表都保留。

- **A102，最早eligible，P1_PIT01，199秒。** 首阳性t在开始后50秒，分数q到443秒才可用。CATCH/LOO raw/RMS目标排名从t时的 **6/1/1** 变为q时的 **5/11/13**。CATCH重建接近低压力观测，而LOO预期压力上升；当时看似有价值的目标推荐，到报告时事件已结束、当前排名也已改变。
- **A233，最长eligible，P1_LIT01，2052秒。** t在事件开始，q在1495秒后，仍处于事件内；排名从 **6/5/4→2/2/1**。CATCH在事件前部分上下文已报警，所以t是“事件内首阳性点”，不是新报警段的起点。该例解释唯一及时RMS Top1，但不会在13事件之外再算一份证据。
- **正常PCV02，全部54.61小时。** 从保存输出重构原单位，展示所有8个等长块；60秒汇总只服务画图，指标保留完整196,608点。120个目标×时段行和16个模型×时段负担行与旧结果exact一致，正常FPR、偏差及90.94%能量贡献结论没有变化。未读原始新数据、未重新居中、未调阈值。

证据：[冻结读出及案例协议][inspection-protocol]、[完成结果与解释边界][inspection-results]、[完整18行汇总][inspection-summary]、[936行逐事件/读出记录][inspection-events]、[事前案例选择][inspection-selection]、[独立证据审查][inspection-review]。首次作业只在绘图API失败，现场保留；修复后普通CPU作业19秒完成，17份数值文件与失败现场byte-exact，25份manifest产品SHA256核对通过。这是保存输出解释，不是新holdout或模型训练。

## 9. 当前可以与不可以下什么结论

**已有证据支持：**

- 原始数据中的额外字段有不同的信息来源和语义可信度；局部预测价值不会自动成为 CATCH 的检测收益。
- 实际掩码语义、目标访问和归一化路径会改变正常适应与异常保留的取舍；各自控制支持的是局部结论，不能把所有失败归于 RevIN。
- C3三配对seed显示TIME AP交互有正有负，同时test1覆盖交互均正、片段负担交互均不利；不能压成所有指标都失败。M6和软回路先验仍是单种子范围，均未形成一致操作优势；这与“所有关系/物理先验无用”不同。
- CATCH 与 LOO 的优势不同：前者保留较好的部分正常适应与事件覆盖，后者对若干持续偏移和直接目标推荐更强，却可在正常迁移下长时间误报。
- RMS 读出和更频繁报告各有局部收益，但没有同时解决误报、漏检、持续覆盖、及时性与定位。固定CATCH报警的RMS提高部分Top1，却降低报告Top5；收益依赖读出时刻和推荐列表长度。

**尚不能声称：**普遍优于 CATCH/简单基线；完整物理根因定位；HAIEnd 独立数据集泛化；全部 proposal 网格完成；交互已被证明显著/等价；新模型首创；课程分数保证。

项目贡献应落在**明确工业问题下的匹配对照、机制证据、局部改进与可复核失败边界**。复现、简单方法与已有文献是必要基线；实验数量和负结果数量本身不构成 novelty。[贡献台账与先例边界][claims]

## 10. 协作入口、交付任务与更新规范

源码可用 `git clone --recurse-submodules https://github.com/LiYian2/DataMiningProject.git` 获取。`main` 保存总项目历史，`catch-runtime` 保存 CATCH 历史及运行时修改；本地提交/推送后以 fast-forward bundle 同步 HPC，不需要把 GitHub 凭据复制到临时账号。[Git 工作流][git]

Git 内保存源码、协议、哈希、小表、图和审查；数据、环境、权重、大数组不入 Git。历史 `RESULTS.md` 中指向 `results/...` 的链接有些是**计算机上的产物路径，不是 GitHub 文件**：按 [reader guide][reader] 与 [证据索引 E01–E20][coverage] 找 dm1 `~/dm/results/...` 或本地证据包，不能把 manifest 哈希当成缺失数组本身。

已有技术验证的不同层次也应分清：代表性 raw6→scaler/cache→fresh CATCH/PCA/IF→正常评分 **314 项 exact**；fresh CATCH 的 raw 攻击链 **16 项 exact、四 CSV byte-exact**；证据包 **41 输出 byte-exact**、两 Git 仓库实际恢复。它们不等于全部变体从头训练、全新环境安装、跨硬件逐位一致或另一位组员已经独立运行。[交付与验证范围][delivery]

后续协作任务：

- [x] 发布已有源码、历史、冻结协议、主要小表与技术重放入口，保留原复现和失败记录。
- [x] 恢复并逐字节核查SWaT原始逐seed小证据；区分发布与共同评价，公布均值/样本SD及原表。
- [x] 建立报告主张—比较臂—数据/seed—效应与限制—证据位置的草稿导航，纳入完整C3三种子结果。
- [x] 完成A102/A233真实攻击案例和完整PCV02正常案例，连接信号、分数、时钟、排名与总体分母。
- [x] 形成可编辑英文AI-assisted报告草稿、主图及五分钟海报谈话/Q&A素材；C3结果已纳入，最终主文8页、总计15页均已检查，非学生最终提交。
- [x] 完成冻结C3两个追加配对种子的全四格训练/评价/汇总；报告每seed交互和操作指标，没有追加seed追正结果。
- [ ] 学生核验并改写最终课程报告，制作正式海报及展示；主文围绕原问题，辅助分支放附录。
- [ ] 由未写该分析的成员实际重放主表，记录提交、环境、命令、输出比较和遇到的问题；每位成员能解释阈值、分母、时间访问与限制。
- [ ] 完成贡献记录、AIGC 使用说明与引用核对。

**成员issue审查结果。** 已核对EnjiXiong的 [#1](https://github.com/LiYian2/DataMiningProject/issues/1)：整体接受其原问题与优先级，没有发现需要撤回的科学数字或核心论证；材料状态需要更新——SWaT逐seed原表本就保存在本地，本轮核查后已入仓库，不需重训。[完整审查][issue1-review] 保留各条核对和设计建议。

原issue发表时“追加拟合与组合读出尚未执行”是当时状态。现在**固定CATCH报警读出与C3八次新拟合/完整三种子汇总均已完成**，分别见8.1与5.1。新增入口修正旧初始化器硬编码2021的陷阱，保持同seed配对、跨seed变化、评价RNG固定、每臂1152更新。只做预定八次新拟合，test1/test2分别报告，TIME为主展示，其余分数/覆盖/误报均保留。不把普通参考seed当作交互重复，不将旧数据的新seed包装成新holdout。

接受的是证据整理、有界核心重复和CPU读出解释；没有新增先验强度sweep、大型架构网格或复活已失败候选。后续新研究仍需先写清未回答问题、证据缺口、能改变结论的结果、冻结设计、预算和停止条件。

**更新规范：**后续用评论记录“日期/提交 → 问题 → 执行和数据范围 → 结果与限制 → 固定链接”；正文只更新状态与入口。运行成功和科学门槛通过分别写，保留失败目录和 STOP，不覆盖历史表。新增成员提案放独立 issue 并互链；此 issue 负责事实进度与证据导航，不随每个新想法重新定义项目目标。

## 本轮交付补充（2026-10-31）

| 交付 | 实际状态与入口 | 不能扩大成的主张 |
|---|---|---|
| SWaT原始证据 | [36文件及来源manifest][swat-evidence]；180个逐次指标、21个发布指标、72个统计值、10份35事件表均核对 | 不是本轮重新训练，也未重算全部历史逐点数组 |
| 固定报警读出与案例 | [结果][inspection-results]、[小证据][inspection-evidence]；25产品SHA、17失败现场数值重放、全52/13分母 | 不是新检测器、在线RCA或独立测试 |
| 报告与海报素材 | [Report.md][report-source]、[可编辑DOCX][report-docx]、[已检查PDF][report-pdf]、[POSTER_CONTENT.md][poster-content]、[README及人工核验清单][course-readme]；C3结果已纳入，主文8页、总计15页，全部页面检查完成；[QA与哈希][report-qa] | 不是课程最终提交；版式验收不等于学生科学核验与独立复跑 |
| 主图与来源 | [overview数据和限制][overview-evidence]、[案例图manifest][case-figure-manifest]；全部从冻结小表重画 | 重画不增加独立样本、不能隐藏其他事件或STOP |
| C3重复 | 八次新拟合与评价完成；[全部三种子汇总][repeatability-summary]、[主图][repeatability-figure]；每seed、均值/样本SD、范围及正负计数齐全 | 不使M6、LP或其他分支自动成为三seed，不把正负混合解释成所有指标无效 |

课程通知要求成员不能直接把AI生成内容当成自己的完成作业，因此报告明确标为**AI-assisted editable draft**，保留实际辅助范围与未完成的人类核验。四位姓名ID按原proposal；没有编造成员分工、人工复跑或签字。当前材料已经便于审阅和协作，最终改写、贡献记录和展示理解仍由学生完成。

[continuation]: https://github.com/LiYian2/DataMiningProject/blob/d044cf0c2eb7fef2ecf267be05d65a91d87bbf54/experiments/CONTINUATION.md
[coverage]: https://github.com/LiYian2/DataMiningProject/blob/d044cf0c2eb7fef2ecf267be05d65a91d87bbf54/experiments/completion/REQUIREMENTS_EVIDENCE.md
[contracts]: https://github.com/LiYian2/DataMiningProject/blob/d044cf0c2eb7fef2ecf267be05d65a91d87bbf54/experiments/completion/EXPERIMENT_CONTRACTS.md
[swat]: https://github.com/LiYian2/DataMiningProject/blob/d044cf0c2eb7fef2ecf267be05d65a91d87bbf54/experiments/swat/README.md
[early]: https://github.com/LiYian2/DataMiningProject/blob/d044cf0c2eb7fef2ecf267be05d65a91d87bbf54/experiments/CONTINUATION.before-proposal-extension.md
[stable]: https://github.com/LiYian2/DataMiningProject/blob/d044cf0c2eb7fef2ecf267be05d65a91d87bbf54/experiments/swat/stable_mask.py
[fusion]: https://github.com/LiYian2/DataMiningProject/blob/d044cf0c2eb7fef2ecf267be05d65a91d87bbf54/experiments/fusion/PROTOCOL.md
[relations]: https://github.com/LiYian2/DataMiningProject/blob/d044cf0c2eb7fef2ecf267be05d65a91d87bbf54/experiments/relations/RESULTS.md
[observability]: https://github.com/LiYian2/DataMiningProject/blob/d044cf0c2eb7fef2ecf267be05d65a91d87bbf54/experiments/observability/RESULTS.md
[semantics]: https://github.com/LiYian2/DataMiningProject/blob/d044cf0c2eb7fef2ecf267be05d65a91d87bbf54/experiments/completion/SEMANTIC_FINDINGS.md
[claims]: https://github.com/LiYian2/DataMiningProject/blob/d044cf0c2eb7fef2ecf267be05d65a91d87bbf54/experiments/completion/NOVELTY_AND_CLAIMS.md
[mask-early]: https://github.com/LiYian2/DataMiningProject/blob/d044cf0c2eb7fef2ecf267be05d65a91d87bbf54/experiments/context/MASK_AND_ATTACK_RESULTS.md
[c3]: https://github.com/LiYian2/DataMiningProject/blob/d044cf0c2eb7fef2ecf267be05d65a91d87bbf54/experiments/evidence_paths/FACTORIAL_PROTOCOL.md
[m6]: https://github.com/LiYian2/DataMiningProject/blob/d044cf0c2eb7fef2ecf267be05d65a91d87bbf54/experiments/completion/MASK_FINDINGS.md
[m6-review]: https://github.com/LiYian2/DataMiningProject/blob/d044cf0c2eb7fef2ecf267be05d65a91d87bbf54/experiments/completion/reviews/mask-completion-results-audit.md
[context]: https://github.com/LiYian2/DataMiningProject/blob/d044cf0c2eb7fef2ecf267be05d65a91d87bbf54/experiments/context/RESULTS_AND_NEXT_STEPS.md
[si4]: https://github.com/LiYian2/DataMiningProject/blob/d044cf0c2eb7fef2ecf267be05d65a91d87bbf54/experiments/state_identity/RESULTS.md
[lp]: https://github.com/LiYian2/DataMiningProject/blob/d044cf0c2eb7fef2ecf267be05d65a91d87bbf54/experiments/completion/LOOP_FINDINGS.md
[scale]: https://github.com/LiYian2/DataMiningProject/blob/d044cf0c2eb7fef2ecf267be05d65a91d87bbf54/experiments/reopen/SCALE_RESULTS.md
[graph]: https://github.com/LiYian2/DataMiningProject/blob/d044cf0c2eb7fef2ecf267be05d65a91d87bbf54/experiments/reopen/GRAPH_RESULTS.md
[eligibility]: https://github.com/LiYian2/DataMiningProject/blob/d044cf0c2eb7fef2ecf267be05d65a91d87bbf54/experiments/context/ATTACK_ELIGIBILITY_PROTOCOL.md
[seed]: https://github.com/LiYian2/DataMiningProject/blob/d044cf0c2eb7fef2ecf267be05d65a91d87bbf54/experiments/evidence_paths/SEED_EVALUATION.md
[next19]: https://github.com/LiYian2/DataMiningProject/blob/d044cf0c2eb7fef2ecf267be05d65a91d87bbf54/experiments/next19/RESULTS.md
[triage]: https://github.com/LiYian2/DataMiningProject/blob/d044cf0c2eb7fef2ecf267be05d65a91d87bbf54/experiments/triage/RESULTS.md
[triage-protocol]: https://github.com/LiYian2/DataMiningProject/blob/d044cf0c2eb7fef2ecf267be05d65a91d87bbf54/experiments/triage/PROTOCOL.md
[stream-protocol]: https://github.com/LiYian2/DataMiningProject/blob/d044cf0c2eb7fef2ecf267be05d65a91d87bbf54/experiments/triage/STREAM_PROTOCOL.md
[triage-evidence]: https://github.com/LiYian2/DataMiningProject/tree/d044cf0c2eb7fef2ecf267be05d65a91d87bbf54/experiments/triage/evidence
[drift-figure]: https://github.com/LiYian2/DataMiningProject/blob/d044cf0c2eb7fef2ecf267be05d65a91d87bbf54/experiments/triage/figures/normal-drift.png
[git]: https://github.com/LiYian2/DataMiningProject/blob/d044cf0c2eb7fef2ecf267be05d65a91d87bbf54/experiments/GIT_WORKFLOW.md
[reader]: https://github.com/LiYian2/DataMiningProject/blob/d044cf0c2eb7fef2ecf267be05d65a91d87bbf54/experiments/completion/READER_GUIDE.md
[delivery]: https://github.com/LiYian2/DataMiningProject/blob/d044cf0c2eb7fef2ecf267be05d65a91d87bbf54/experiments/completion/DELIVERY.md
[continuation-current]: https://github.com/LiYian2/DataMiningProject/blob/6f4831cb1e03d6895246d7c6e7f8c60c1a1a9290/experiments/CONTINUATION.md
[swat-evidence]: https://github.com/LiYian2/DataMiningProject/blob/6f4831cb1e03d6895246d7c6e7f8c60c1a1a9290/experiments/swat/evidence/README.md
[issue1-review]: https://github.com/LiYian2/DataMiningProject/blob/6f4831cb1e03d6895246d7c6e7f8c60c1a1a9290/docs/collaboration/ISSUE_1_REVIEW.md
[repeatability-protocol]: https://github.com/LiYian2/DataMiningProject/blob/6f4831cb1e03d6895246d7c6e7f8c60c1a1a9290/experiments/repeatability/PROTOCOL.md
[inspection-protocol]: https://github.com/LiYian2/DataMiningProject/blob/6f4831cb1e03d6895246d7c6e7f8c60c1a1a9290/experiments/inspection_cases/PROTOCOL.md
[inspection-results]: https://github.com/LiYian2/DataMiningProject/blob/6f4831cb1e03d6895246d7c6e7f8c60c1a1a9290/experiments/inspection_cases/RESULTS.md
[inspection-summary]: https://github.com/LiYian2/DataMiningProject/blob/6f4831cb1e03d6895246d7c6e7f8c60c1a1a9290/experiments/inspection_cases/evidence/cpu-v2/localization_summary.csv
[inspection-events]: https://github.com/LiYian2/DataMiningProject/blob/6f4831cb1e03d6895246d7c6e7f8c60c1a1a9290/experiments/inspection_cases/evidence/cpu-v2/inspection_events.csv
[inspection-selection]: https://github.com/LiYian2/DataMiningProject/blob/6f4831cb1e03d6895246d7c6e7f8c60c1a1a9290/experiments/inspection_cases/evidence/cpu-v2/case_selection.json
[inspection-review]: https://github.com/LiYian2/DataMiningProject/blob/6f4831cb1e03d6895246d7c6e7f8c60c1a1a9290/experiments/inspection_cases/REVIEW.md
[inspection-evidence]: https://github.com/LiYian2/DataMiningProject/tree/6f4831cb1e03d6895246d7c6e7f8c60c1a1a9290/experiments/inspection_cases/evidence/cpu-v2
[report-source]: https://github.com/LiYian2/DataMiningProject/blob/6f4831cb1e03d6895246d7c6e7f8c60c1a1a9290/reports/course/Report.md
[poster-content]: https://github.com/LiYian2/DataMiningProject/blob/6f4831cb1e03d6895246d7c6e7f8c60c1a1a9290/reports/course/POSTER_CONTENT.md
[course-readme]: https://github.com/LiYian2/DataMiningProject/blob/6f4831cb1e03d6895246d7c6e7f8c60c1a1a9290/reports/course/README.md
[overview-evidence]: https://github.com/LiYian2/DataMiningProject/blob/6f4831cb1e03d6895246d7c6e7f8c60c1a1a9290/reports/course/evidence/overview-README.md
[case-figure-manifest]: https://github.com/LiYian2/DataMiningProject/blob/6f4831cb1e03d6895246d7c6e7f8c60c1a1a9290/reports/course/evidence/case-figure-manifest.json
[repeatability-primary-each]: https://github.com/LiYian2/DataMiningProject/blob/6f4831cb1e03d6895246d7c6e7f8c60c1a1a9290/experiments/repeatability/evidence/evaluation-v1/summary/PRIMARY_TIME_each_seed.csv
[repeatability-primary-summary]: https://github.com/LiYian2/DataMiningProject/blob/6f4831cb1e03d6895246d7c6e7f8c60c1a1a9290/experiments/repeatability/evidence/evaluation-v1/summary/PRIMARY_TIME_summary.csv
[repeatability-detection]: https://github.com/LiYian2/DataMiningProject/blob/6f4831cb1e03d6895246d7c6e7f8c60c1a1a9290/experiments/repeatability/evidence/evaluation-v1/summary/detection_contrasts_all_seeds.csv
[repeatability-summary]: https://github.com/LiYian2/DataMiningProject/tree/6f4831cb1e03d6895246d7c6e7f8c60c1a1a9290/experiments/repeatability/evidence/evaluation-v1/summary
[repeatability-figure]: https://github.com/LiYian2/DataMiningProject/blob/6f4831cb1e03d6895246d7c6e7f8c60c1a1a9290/experiments/repeatability/figures/paired-interaction.png

[report-docx]: https://github.com/LiYian2/DataMiningProject/blob/6f4831cb1e03d6895246d7c6e7f8c60c1a1a9290/reports/course/Report-draft.docx
[report-pdf]: https://github.com/LiYian2/DataMiningProject/blob/6f4831cb1e03d6895246d7c6e7f8c60c1a1a9290/reports/course/Report-draft.pdf
[report-qa]: https://github.com/LiYian2/DataMiningProject/blob/6f4831cb1e03d6895246d7c6e7f8c60c1a1a9290/reports/course/Report-draft.qa.json
