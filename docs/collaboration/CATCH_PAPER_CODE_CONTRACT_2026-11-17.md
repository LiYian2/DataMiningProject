# CATCH：论文、官方实现与项目实验的边界

日期：2026-11-17。本文只定义后续实验；没有重训或改动官方仓库。配套方案见 [实验重设计](EXPERIMENT_REDESIGN_2026-11-17.md)。

## 1. 先固定“复现谁”

- 官方代码：用户指定的 `/home/leo/Documents/year4pj/dm/CATCH`，HEAD `3647c69be5eb56649b072596cf89098e689e20c3`，本次查询 GitHub `master` 返回同一提交，工作区干净。不要用可漂移的 `master` 作为最终引用。
- 主论文目标：[arXiv v5](https://arxiv.org/html/2410.12261v5)，这是原 proposal 明确指定的版本。
- 历史核对：[arXiv v3](https://arxiv.org/html/2410.12261v3) 为 2025-03-06，v5 为 2026-06-20；代码 HEAD 日期为 2025-12-30。论文版本和代码版本不能默认为一一对应。v3 已出现下表中的 Bernoulli、严格屏蔽、正则项和交替更新描述，不能将这些差异一概归因于 v5 后改。此次 OpenReview 页面遇到浏览器验证，没有声称核对了其最终 PDF。
- 官方脚本、默认参数、数据转换、评价器各自冻结。脚本里的 JSON 不是全部有效配置，必须保存合并默认值后的配置。
- 文件指纹及小型语义检查：[证据 JSON](OFFICIAL_CONTRACT_EVIDENCE_2026-11-17.json)；[检查脚本](official_contract_probe.py)。检查没有训练模型，也没有测量工业检测收益。

“发布实现复现成功”“论文表格数值接近”“公式的一种实现能够运行”是三个不同结论。表格差距要报告原值、复现均值/标准差、差值和已知协议差异，不设一个事后容差将差距改写成成功。

## 2. RevIN：确实是官方原生行为

官方 [CATCH_model.py](https://github.com/decisionintelligence/CATCH/blob/3647c69be5eb56649b072596cf89098e689e20c3/ts_benchmark/baselines/catch/models/CATCH_model.py#L60) 在前向开始无条件调用 `norm`，输出端调用 `denorm`。官方 [RevIN.py](https://github.com/decisionintelligence/CATCH/blob/3647c69be5eb56649b072596cf89098e689e20c3/ts_benchmark/baselines/catch/layers/RevIN.py#L37) 对每个窗口、每个通道沿时间轴计算均值与标准差；默认不启用 affine，不减最后一点。它与训练期 StandardScaler 同时存在，二者处理的统计范围不同。

因此，上一轮审阅中的 D08 应理解为“上游设计对当前研究问题的适用性”，不能与补零至 50 通道这类本项目人为设置归为一类。论文 HTML 未检索到 RevIN 名称只能说明这一实现细节未在所查文本中明确交代，不是论文明确禁止 RevIN。

还有一个实际陷阱：模型没有读取 `configs.revin`。只在配置里设 `revin=0` 不能完成关闭消融。真正关闭必须同时改掉输入 norm、输出 denorm、频域训练标签的 transform，并通过测试。

为什么仍值得研究：若一个通道的整个输入窗加上常数偏移，窗口归一化后的输入保持不变；恢复该窗口的均值后，重构也跟着平移。因此，在固定内部随机数且其他输入不变时，重构残差对这种整窗平移存在结构性不变性。配套检查直接运行官方 RevIN 验证了该代数性质。**这不等于 RevIN 对所有异常无效**：跨越偏移边界的窗口、形状变化、其他通道的反应都可能保留线索；缩放还受 epsilon 影响。

处理：官方复现保留 RevIN。新实验也先保留，另设“训练期固定标准化 + RevIN”对“仅训练期固定标准化”的重新训练消融。结论取决于异常类型、正常工况漂移与误报代价，不预设关闭一定更好。

## 3. 已核实的差异与处理

以下“论文”指公式或伪代码文本，不代指作者未公开的运行环境。公式的语义、实现的行为、合理的修订必须分别记录。

| 编号 | 论文/预期契约 | 发布代码实际行为 | 定性与实验处理 |
|---|---|---|---|
| C01 | RevIN 未明确交代 | 前后使用窗口级 RevIN；配置开关未被读取 | 上游实现细节与开关缺失。保留复现，关闭属于独立方法消融 |
| C02 | §3.2：以概率矩阵进行 Bernoulli 采样 | 两类 logits 为 `log(p/(1-p))` 和其负数，实际 hard keep 概率为 `p²/(p²+(1-p)²)`；评估时仍随机采样 | 确定的概率语义差异。`p=0.8` 实际约 `0.9412`。稳定写成 `[a,-a]` 保留代码语义；改成 `[a,0]` 才是 Bernoulli(sigmoid(a))，属于方法变体 |
| C03 | Eq.7–8：被屏蔽边权重为零 | 用 `-log(1e10)` 替代负无穷，随后还除以 `sqrt(head_dim)` | 确定的前向差异。head_dim=64 时，一个允许边 logit=0、49 个屏蔽边可得到约 73% 的总屏蔽边注意力。这是反例，不是实测平均。严格 mask 要单独标识并重新训练 |
| C04 | Algorithm 1：交替更新 mask 与 model | mask 在当前 `backward()` 前执行 step，使用此前累积梯度；周期为 `min(floor(n_batches/10),100)`，主模型每 batch 更新 | 更新时序与梯度累积差异。记录每次 step 使用的 batch、清零与参数版本。论文伪代码是交替一阶更新，不能额外宣称必须实现 Hessian 或 hypergradient |
| C05 | Eq.9–10：点积形式、Frobenius 正则 | contrastive 项使用 Q/K 余弦相似度并平均 head；正则为非对角 L1 和除以 `C(C-1)` | 目标和尺度差异。公开有效权重；不能将论文与代码同名 lambda 当作相同强度 |
| C06 | Eq.15：实、虚残差分别 L1 求和 | 默认先取复数残差模长再平均 | 不只是统一常数差：`1+i` 对应 `sqrt(2)` 与 `2`。改动属于损失消融，尤其不能与 auxi_lambda=0 的 score 脚本混为一谈 |
| C07 | Eq.5 的下标沿 channel 归一化 | `nn.LayerNorm(dim)` 沿每个 token 的 hidden dimension 归一化 | 文本与轴语义差异，也可能是公式记号问题。先以明确形状的单元样例说明；不自行认定作者原意 |
| C08 | Eq.4 写在投影表示上生成 mask | `mask_generator(z_cat)` 使用原始实/虚 FFT patch，随后才进入 patch embedding | 路径差异。保留发布路径；不得把改用 latent/query embedding 称作纯 runtime fix |
| C09 | §3.5 的重叠 patch 平均 | Appendix Algorithm 2 与代码都按非零损失数作分母 | **论文伪代码与代码共同的边界问题，不是二者不一致**。完美重构可得到 0/0，部分零残差也会改变平均。几何覆盖计数是合理修订，但需单列修订版分数 |
| C10 | SWaT 两套发布评估入口 | score/label 训练配置、评分权重、阈值入口不同，见下一节 | 协议分叉。分别复现；统一操作比较另开表 |
| C11 | 完整测试序列的时间支持 | `thre` loader 非重叠窗口；评价器将未覆盖尾部补成零分/零预测 | 框架行为。原样结果保留；另列真实已覆盖支持，后续新实验完整计算尾部，不伪造正常分数 |

代码定位（全部为上述官方提交）：

- [采样](https://github.com/decisionintelligence/CATCH/blob/3647c69be5eb56649b072596cf89098e689e20c3/ts_benchmark/baselines/catch/layers/channel_mask.py#L35)、[attention / LayerNorm](https://github.com/decisionintelligence/CATCH/blob/3647c69be5eb56649b072596cf89098e689e20c3/ts_benchmark/baselines/catch/layers/cross_channel_Transformer.py#L7)、[mask 路径](https://github.com/decisionintelligence/CATCH/blob/3647c69be5eb56649b072596cf89098e689e20c3/ts_benchmark/baselines/catch/models/CATCH_model.py#L84)。
- [训练时序](https://github.com/decisionintelligence/CATCH/blob/3647c69be5eb56649b072596cf89098e689e20c3/ts_benchmark/baselines/catch/CATCH.py#L226)、[contrastive / regularizer](https://github.com/decisionintelligence/CATCH/blob/3647c69be5eb56649b072596cf89098e689e20c3/ts_benchmark/baselines/catch/utils/ch_discover_loss.py#L23)、[频域损失与覆盖计数](https://github.com/decisionintelligence/CATCH/blob/3647c69be5eb56649b072596cf89098e689e20c3/ts_benchmark/baselines/catch/utils/fre_rec_loss.py#L49)。
- [窗口 loader](https://github.com/decisionintelligence/CATCH/blob/3647c69be5eb56649b072596cf89098e689e20c3/ts_benchmark/baselines/utils.py#L261)、[补零评价器](https://github.com/decisionintelligence/CATCH/blob/3647c69be5eb56649b072596cf89098e689e20c3/ts_benchmark/evaluation/strategy/anomaly_detect.py#L69)。

## 4. SWaT 的复现表应这样组织

| 配置 | 官方 score | 官方 label |
|---|---:|---:|
| seq_len | 2048 | 192 |
| training patch / stride | 256 / 64 | 8 / 8 |
| inference patch / stride | 256 / 32 | 32 / 1（默认值） |
| epochs | 3（默认值） | 5 |
| batch_size | 32 | 64 |
| heads / d_ff | 2 / 256（默认值） | 16 / 128 |
| auxi_lambda / score_lambda | 0 / 0 | 0.005 / 0.05（默认值） |
| anomaly_ratio | score 入口不使用 | 3% |
| 阈值 | 输出分数，用相应 score 评价器 | 使用 train + test 分数分布的分位数 |

脚本：[score](https://github.com/decisionintelligence/CATCH/blob/3647c69be5eb56649b072596cf89098e689e20c3/scripts/multivariate_detection/detect_score/SWAT_script/CATCH.sh)、[label](https://github.com/decisionintelligence/CATCH/blob/3647c69be5eb56649b072596cf89098e689e20c3/scripts/multivariate_detection/detect_label/SWAT_script/CATCH.sh)。label 阈值使用测试输入的分数分布，不等于直接用测试标签；它是 transductive 协议，不能宣称为只依赖正常训练数据的部署阈值。

每个入口用三个预先固定的训练种子，各自保存原始分数、预测、日志及 checkpoint。原始脚本种子 2021 另明确标出；其余种子为 2022、2023。不要选择最接近论文的一次。

先复现官方提供的 processed SWAT.csv 与 metadata，记录校验和、通道、样本数、采样率、训练测试边界和处理来源；不能静默换成自行处理的原始 SWaT。若只能取得不同版本，明确报告“数据协议不同”，不使用论文表格差距评价复现准确度。另做统一正常校准时，应重新划分 train/validation/calibration 并重新拟合，不能把已训练过的正常样本拿来冒充独立 calibration。

## 5. 分支与允许作出的结论

| ID | 改什么 | 可以如何描述 |
|---|---|---|
| R0 | 官方源、脚本、数据、评价器原样运行 | 发布实现复现；出错也保留失败记录 |
| R1 | 仅必要的依赖/API 适配；采样饱和时用代数等价的 `[a,-a]`；有效域验证输出与梯度 | 有明确补丁清单的发布实现运行版；不能静默覆盖 R0 |
| B-M | R1 上仅改变 attention 屏蔽语义 | 严格 mask 的独立敏感性分析 |
| B-O | R1 上仅改变梯度时序为当前参数下的交替更新 | Algorithm 1 的一种明确实现，不称找回作者私有实现 |
| B-MO | 同时采用 B-M、B-O | 检查二者交互，并连接到项目受控模型 |
| P | 新 HAI 数据合同、小模型、固定目标、受控 mask 对比、独立校准 | 基于 CATCH 的项目实验；完整列出与 R1 的区别 |

R1 不包含：更换 Bernoulli 概率、严格 mask、关闭 RevIN、改损失范数、更新策略、尾部分数、训练通道或阈值。它们各自可能合理，但都是实验因素。若输入已触发 NaN，不能靠“有效域等价”声称失败轨迹也逐步一致。

最小训练桥接：在 SWaT **label** 配置上做 mask（released/strict）×更新（released/current-gradient alternating）的 2×2，每格三个种子。R1 基线复用；其余三格共九次额外拟合。选择 label 是因为频域训练/评分项非零，不是因为它可能给出更好结果。先冻结评价支持，报告全部四格；不从桥接结果挑选最有利的主模型。采样分布、正则、LayerNorm、频域范数先做小型算例，不把所有差异机械扩展成指数规模的训练矩阵。

P 预先选择 strict attention + current-gradient alternating，原因是其屏蔽与更新契约明确；继续采用发布代码的有效采样概率、余弦 contrastive、密度正则、复数模损失、hidden-dimension LayerNorm、RevIN。因此 P **不是所有公式的“完整纠正版”**。若要声称发现适用于发布 CATCH，本方案还要求在 HAI 上保留同数据合同的 released 参考组。

严格 attention 需要同时验证：屏蔽边前向权重严格为零、允许边归一化、对角不全关、数值有限、mask generator 能收到预期梯度。不能简单换成基于布尔条件的 `masked_fill` 后，忽略重构损失到 mask 的梯度路径。建议采用带 straight-through mask 的归一化乘法门控，并对数值实现与梯度另做契约检查；梯度估计器的选择写入版本差异。

current-gradient alternating 的明确版本：一个周期先清零 mask 梯度，在当前参数及指定正常 batch 上前向/反向，仅更新 mask；随后冻结 mask 参数，完成 K 次 model 更新；每步重新前向，不复用旧图或积攒过期梯度。K 沿用官方周期公式，由共同训练窗口数与 batch_size 一次确定，至少为 1；所有可学习 mask 组相同。分别记录两类 update 数与实际 FLOPs/时间。论文没有给出唯一的 batch 选择和 K 配置，因此这些是公开的实现选择。

## 6. 运行前必须通过的小型检查

1. 配置展开、代码/data SHA、环境、score/label 路径全部可追踪。
2. RevIN 开关确实改变三条调用路径；RevIN-on 的平移性质与 RevIN-off 的输入敏感性按预期成立。
3. 采样频率符合所声明的有效概率；同 seed 重放一致；同一 checkpoint 多次推断的差异被量化。
4. 严格 mask 的前向、梯度与 CI 输入扰动检查通过；不把“前向隔离”写成“独立训练模型”。
5. optimizer 的参数分组无交叠，step/zero_grad/backward 轨迹与声明一致。
6. 完美重构的 frequency score 为零；部分零残差按几何覆盖计数；非整窗尾部、run 边界和 score 可用时刻可验证。

检查失败先修复实现并更新合同，不通过挑训练种子、删难事件或换评价器解决。若论文仍有未指定细节，最终报告明确保留不确定性；未得到作者说明前不使用“忠实恢复论文全部实现”的措辞。
