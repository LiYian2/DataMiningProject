# 实验合同与可比范围

记录日期：2026-10-17。本文统一解释已有与正在执行的实验，不改变任何历史协议、
阈值、结果或停止条件。原始承诺来自
`/home/leo/Documents/year4pj/dm/dm/proposal.tex`；逐项履约状态见
[REQUIREMENTS_EVIDENCE.md](REQUIREMENTS_EVIDENCE.md)。

路径以远端项目根 `~/dm` 为基准；本地镜像前缀为
`/home/leo/Documents/Codex/2026-10-11/wo/outputs/`。已有 bundle 内的“后续计划”
是当时的状态，不覆盖本轮状态。实验是否完成，以该输出的成功状态、manifest、
必要重放与完整结果表为准，不能由代码存在或队列为空推断。

## 1. 三种不同的工作不能混称“CATCH 复现”

1. **发布协议复现**：SWaT 的官方 score/label 脚本、各自训练与评分设置；只做已记录的
   运行时兼容。论文表格指标与项目正常阈值指标分别存放。
2. **受控研究变体**：稳定 sampler、严格 attention、固定15目标、50槽、不同优化调度、
   输入/先验等均明确标记。这些比较可以有效，但不是未经修改的官方 benchmark。
3. **可重复运行验证**：复用模型重放、重建表图、从 raw 重新拟合是不同层次；成功打包
   或精确评分重放不能替代 clean training run。

稳定 sampler 使用原概率对应的 `[a,-a]` logits，避开饱和概率再取 log 的数值路径。
完整 no-RevIN 失败现场与同 batch/RNG 重放支持该次根因；不能据此断言所有 NaN，
尤其4096窗口失败，均已找到同一根因。严格 attention 的 `-inf` 排除则改变了原有限
sentinel 的阻断语义与部分梯度路径，是研究控制，不能写成代数等价兼容补丁。

## 2. 后期 HAI 主合同 R50

**固定目标 T15**，顺序如下：

```text
P1_FCV01Z P1_FCV02Z P1_FCV03Z P1_FT01Z P1_FT02Z P1_FT03Z
P1_LCV01Z P1_LIT01 P1_PCV01Z P1_PCV02Z P1_PIT01 P1_PIT02
P1_TIT01 P1_TIT02 P1_TIT03
```

`base29` 是这15个测量目标加14个既有 HAI 控制/指令信号，**不是纯 target-only**。
50槽是网络输入宽度；29个观测加21个零槽、29+21真实 End、29+real3+18零槽，
是不同的信息构造。零槽保留网络参数与 token，并不等价于删去通道。

HAI/HAIEnd 正常文件按唯一连续1 Hz时间戳精确相交，保留原前缀；边界不匹配秒有记录。
窗口及历史不跨记录。标准化仅拟合下面的 fit 行，不能因为后来加入 context 而重拟合
旧目标 scaler。HAI 数据 revision 为 `2a814cebc9a66b06c9e5cd545e2d72e65d383737`。

| 角色 | 每个记录的半开区间 | 总点数/含义 |
|---|---|---|
| fit1、fit2 | train1/2 `[0,196608)` | 合计393216点；拟合 scaler 和模型 |
| gap | `[196608,198656)` | 每记录2048点，不用于相邻角色 |
| validation1、2 | `[198656,231424)` | 各32768点；选择 checkpoint |
| gap | `[231424,233472)` | 每记录2048点 |
| calibration1、2 | `[233472,266240)` | 各32768点；合并后各 score 自己的 q99 |
| normal train3 | `[0,124928)` | 已观察的开发迁移期；不是新 holdout |

R50 神经训练：50槽、386726720个实例化参数、window2048、训练 stride128、
batch32、12完整 epochs、1152 updates；每轮3042个训练窗口。损失是全 T15 的
重构 MSE + `.005` 原 all50-token channel-discovery contrastive loss；Adam主网络
`1e-4`、mask `1e-5`，每 batch 都更新。按两个正常 validation 的平均 MSE 选 checkpoint，
不以攻击或 probe 选 epoch，不以最终 epoch 最佳宣称收敛。

A40-R2021及本轮CLEAN的实际训练均走完12 epochs/1152 updates，评分使用正常
validation选出的epoch11/1056-update checkpoint；“训练预算”与“选中权重所在迭代”
分别记录。这是这两次运行的实际选择结果，不是对其他R50模型强制指定epoch11。

频率骨干 patch256/stride64 与**评分** patch256/stride32 是两件事。后期评分为：
time=`r²`；frequency=各256点残差 FFT 幅值均值按几何覆盖数映回；joint=
`time+.05*frequency`；再对15目标取均值。几何覆盖数避免全零误差的 `0/0`，差异已有
fixture 与历史说明。频率评分较好，不等于频率特异关系学习更好。

注意代码 `dc_lambda` / contrastive `dc` 与文中窗口均值 **DC/AC 分解**不是同一种量。
上下文即使不进入重构 loss，仍进入原 contrastive 项；严格独立 attention 也不等于
独立训练15个网络。共同参数、loss 和输入分布的变化必须纳入解释。

每个模型/score 使用自己的 pooled calibration q99、严格 `score > threshold`。
“同一正常误报目标”表示同一校准规则，不表示相同数值阈值或未来 FPR 保证。时间相关、
ties 与工况迁移都可能使实际 FPR 偏离1%。后期 validation 与 calibration 分开，
不同于 SWaT 官方衍生比较中的 validation/calibration 重叠。

## 3. 各实验族的合同

| ID、问题 | 输入与目标、scaler | 宽度/预算/预测访问 | 校准与证据边界 |
|---|---|---|---|
| **S0 SWaT 发布复现** | 51原始通道全部重构；官方 normal `[0,495000)`，scaler/fit `[0,396000)`；不删启动期或常量 | score：2048、batch32、3 epochs；label：192、batch64、5 epochs及其发布配置；保留 upstream 训练调度 | 论文 score 指标保留未覆盖尾部补零；label 使用训练+测试**分数分布**的3%阈值；不能并入正常校准主表。CATCH和IF种子2021/2022/2023，PCA确定性一次 |
| **S1 SWaT 操作指标/机制** | 相同51目标、fit scaler；各控制变更逐项记录 | 共同评价 attack前448512点；window1024与2048有效，4096失败保留。no-RevIN 与稳定 sampler 有匹配研究控制 | 主表校准 `[396000,494304)` 共98304点，与 checkpoint validation 重叠；q99。SWaT融合另将这段分成49152+49152，分别定尺度/阈值；不能混用两套阈值 |
| **H86 HAI整体 pilot/扩展** | 全86通道均为重构目标；pilot fit前32768点，expanded fit前170393点，各自 scaler | 2048、官方score骨干3 epochs；pilot train前40960；expanded development前212992，其内部80/20选 checkpoint | pilot cal `[32768,40960)` 只有4窗口；expanded ref `[212992,239616)`、cal `[239616,266240)` 各13窗口；先test1，旧方法冻结后test2。不是T15任务，也不是完整249小时训练 |
| **E21 早期mask筛查** | T15+6阀门指令，共21输入；仅T15重构/评分，contrastive含21；scaler fit train1 `[0,170393)` | 2048；stride64选训练窗口；batch32、3 epochs、249 updates；frequency/shared/identity/dependent；随后3个strict控制匹配重训、dependent复用 | checkpoint val `[170393,212992)` 的完整窗口；cal `[239616,266240)` 13窗口；train2/3完整窗口前缀。单种子screen，不是R50的少一层或单因素基线 |
| **R50 21个End上下文比较** | T15固定；base29+21 zero/real/cyclic-copy/noise，50槽；fit-only共同50列 scaler，取前29旧值 | 上述R50完整1152更新；frequency mask；另有T15+35零槽的pure-target正常边界控制 | 5正常期、各3 scores、每格240个central128 probe；4输入主格另有全部已看攻击；pure-target未加入攻击候选 |
| **A40-R 参考种子** | R50 existing：base29+21零槽；直接复用旧 float32 cache/scaler | 同R50；A40训练2021/3021/4021，训练初始化/顺序随seed，评价RNG统一2021 | 正常与全部3 scores、52事件/13部分定位已完成。A800→A40匹配初始化和合同，不承诺跨硬件训练逐位一致 |
| **C3 real3/copy3×mask** | 原base29逐位不动；slots29:32=固定3个End或前3目标副本；18零槽。新extra scaler仅拟合R50 fit的393216行 | frequency/shared四格；R50 full15 loss、50槽/1152更新、seed2021 | 完成正常/240 probe/所有已看攻击3 scores。副本随被扰动源同步更新。不是旧21-copy，也不使用下面U3重新拟合的scaler |
| **M6 最小3mask×2input补齐** | 与C3相同real3；zero=slots29:50全零；A40-R2021作为frequency-zero锚点 | 复用frequency-real/shared-real；新增shared-zero、independent-zero、independent-real已各完成12 epochs/1152更新、seed2021；同R50，严格独立/共享语义与旧锚点重放已验收 | 3新fit、3cell×3score=9个新候选攻击评价、六主格+两copy辅助汇总均已形成；独立科学审查PASS。只补zero/real小矩形，不代表全target-only/real/copy/noise交叉完成；未得到可晋升的稳定实用收益 |
| **U3 context utility Ridge** | 对每个目标排除自身当前值；base29加zero/real/copy/noise/stale3，31 predictors+intercept/目标；480名义参数 | 每段统一去前2048点：fit389120，val/cal各30720，train3 122880；重新fit base/extra scales；mean-loss Ridge `.001`，无神经训练 | 五正常期、target误差/单位/排列诊断；无攻击。因行支持/scaler不同，只能作为C3动机，不能当作C3或LOO29的匹配架构基线 |
| **L15 与 L29 target-excluding Ridge** | L15：其余14个目标、225参数；L29：其余28个base变量、435参数；自身当前值系数严格0；R50原scaler/fit | 全393216 fit点、float64计算、mean-loss Ridge `.001`，未惩罚截距；同刻他通道，不是因果预测。与CATCH优化/重叠窗口权重/参数/算力不同 | L15属于observability atlas，正常公共历史支持有132点排除；L29使用R50完整5期，680 atlas及后续time-only攻击均已完成。两者不得统称一个LOO分数 |
| **GDN适配关系基线** | 50个real-context节点、T15 loss；R50 scaler和角色边界 | 作者结构现代PyTorch适配；前5点预测当前点，64维、top5、batch256；原有限训练对照10 epochs/15360 updates；self-only有3配对种子正常诊断 | 时间MSE与正常validation拟合median/IQR的robust-max；各自正常cal q99；attack共同去8点。不同信息访问、horizon、参数/优化成本，不能做纯架构因果比较 |
| **P4 selected-target paths** | base29+21零槽，R50旧scaler；visible/hidden × own/fixed RevIN统计量；每例只重构循环选定的一个目标，contrastive仍all50 | 同386726720参数、12 epochs/1152 updates；每窗口展开15个目标视图评分，是15 input-window equivalents，不等于实测15倍耗时 | time-only、R50 pooled-cal q99、680 atlas；4格全完成，hidden-fixed未过覆盖门槛停止。与full15-loss参考有objective差异；没有该候选的攻击结论 |
| **SI4 state×identity** | 仍hidden/fixed；4格都有新共享token；ID/可见通道状态分别开关。目标自身/零槽无state；R50旧scaler | selected-target loss、15视图、12 epochs/1152 updates；四格共同386735936参数，较P4多9216；new00不是旧hidden-fixed | 5正常期+680 atlas；11候选19条件中11失败，停止。固定权重32次B15移除分支是功能使用检查，不是训练消融、因果或效用证明 |
| **DC/AC固定readout** | 冻结A40-R2021形状 + L29窗口均值；5个预定readout；无scaler/模型重拟合 | CATCH一视图；仅保存数组的float64运算；time score | 各自R50正常cal q99；候选train3 FPR未过2%门槛，停在normal，未跑atlas/攻击。不是selected-target imputer |
| **LP CATCH soft-loop** | base29+21零槽、T15、R50 scaler；19个有文档分组节点，未知/self/padding直接penalty豁免 | 原R50 full15 loss加soft penalty，无新参数；复用no-prior锚点，physical-main、full-shuffle、physical-weak、generic1四必需新fit，加最多generic2/3；每fit1152更新 | 四必需fit和reference均完成；main λ=`0.00030057065500668816`、weak=main/10；generic1在normal-val已知342边平均密度首次匹配，无需generic2/3。5正常期/480唯一probe、3 scores完整，主候选16项门槛中8项失败，科学STOP；实际干预温和，不代表强结构先验已被穷尽 |
| **CLEAN raw→normal score** | 独立raw6文件重建R50 50列scaler/cache；固定T15、full15重构loss，CATCH取base29+零槽，PCA/IF只T15；协议/config是显式source资产 | 新CATCH2021完整12 epochs/1152更新，选中epoch11/1056；另拟合PCA95%/IF100trees。prepare/normal不读历史结果/模型，compare只在新run成功后执行 | 已完成：Slurm389s，314个唯一检查全部exact，五期正常结果/阈值及选中权重/PCA/IF均匹配，独立审查PASS。只证明该normal anchor；未覆盖synthetic、attack或所有主表，且复用既有环境 |

GDN原始上限/early-stop设置与已完成10 epochs的实际预算分别见其协议和manifest；
追加配对seed固定到10 epochs。PCA的full-SVD95%与IF的100树/256样本是独立指定
的简单基线，不是论文TODS/Merlion wrapper的精确实现。

额外的早期条件Ridge/硬D→Z配对/跟踪IF使用train1 fit `[0,170393)` 与13-window
threshold。它们在新R50之前，不能用后期scaler重新标注。动态分支实验则冻结seed2021
self-GDN、训练9546参数context分支；三种子只改变新分支，并非完整网络三次独立训练。
这些提供失败机制与正/负结构对照，均不能替代LP的CATCH-specific soft-loop。

SWaT observability atlas是另一合同：fit `[0,262144)`，validation
`[264192,313344)`，calibration `[315392,364544)`，normal development
`[366592,493568)`，重新fit scaler。其PCA/IF/LOO和RMS评分结果不能替换S0/S1。

## 4. 干预、评价与不确定性的公共边界

| 证据 | 固定分母/操作 | 不允许的替代解释 |
|---|---|---|
| R50/C3/M6短probe | 8 train3背景×15目标×2符号=240例；central128，±3原fit SD | 事件hit不能替代内部/新增覆盖；越阀门物理范围比例保留，不称真实物理攻击 |
| HAI atlas/P4/SI4/L29 | 4背景×15单目标×2符号×5形状=600 coordinate；另80 coordinated，总680 | promotion只按协议规定的600或指定形状；不能把680当独立现实攻击样本，不能混合不同probe grid求一个总提升 |
| LP probe | 8背景×15目标×2符号×2长度128/512=480唯一案例；interior各端去32，post128另计 | 与atlas的132点interior定义不同；复用normal evaluator另做240旧probe，实际720 forward但仍只有480新合同唯一case |
| HAI攻击 | 冻结test1前53248、test2前229376；后期点指标统一 `[8,N)`；14+38=52事件 | 早期E21无共同8点warmup，不能无说明合并其AP；event-hit与macro/median coverage同时报告 |
| HAI部分定位 | 13事件=4+9；只文档直接名称与T15的交集，排名取整个事件平均贡献，稳定列序打破ties | 全部13包括漏检，joint指标漏检为0；none fully covered；不能补转换proxy/命令反馈作真值或声称因果根因 |
| SWaT事件 | CSV连续positive runs，35个label-run；1 Hz是时间索引推算 | 不等于官方攻击ID数；不能凭该CSV重建完整物理攻击时间/因果信息 |
| 假警episode | SWaT主合同按完整报警episode与事件重叠判别；后期HAI按label-normal片段内连续报警计数，攻击边界打断 | 两种episode定义不能当作同一跨数据集统计量；均不按标签优化合并间隔 |
| 训练seed / 推理RNG | A40-R三个训练seed固定同一评价流；inference audit固定一个checkpoint改三条评价流 | 推理流不是训练重复或ensemble；reference SD不是C3/M6/LP交互方差；synthetic背景不是iid seed |

train2曾是早期正常迁移证据，后续进入fit；train3曾对一个冻结局部模型作确认，之后
已参与研究设计。因此后续两者都是已知开发数据。test2的旧冻结方法确认记录仍保留，
但两攻击记录如今均已看；所有新表都标探索性。train4未读，不应为“完成”而消耗，
也不能把它的正常误报检验写成新的攻击检验。

后期攻击评价先冻结checkpoint/threshold/score候选，所有预测落盘后才解析labels；
这是标签不参与该次拟合/选择的实现边界，不会把已观察数据恢复为独立测试。
IF没有残差定位，不制造channel ranks。所有CATCH2048窗口及同刻跨通道预测均属
离线访问；first-hit行偏移不证明可部署的在线延迟。

## 5. 哪些差可以解释成什么

| 比较 | 可解释的量 | 必须同时保留的差异 |
|---|---|---|
| E21同预算strict/finite对照 | 指定屏蔽语义的受控效果 | 有限预算、单seed；不是等价补丁 |
| R50四输入组 | 给定base29再增加21个End/副本/噪声的效果 | all-token contrastive也受内容影响；零槽与真实删除不同 |
| C3 real−copy及frequency−shared交互 | 固定real3对比copy3、指定两种mask的单seed作用差 | 单seed、已看攻击、copy缺乏独立信息但频谱未匹配；不证零效应 |
| M6 real−zero及三组mask交互 | 同50槽、同原29与R50预算下，三种关系访问的增量效果；完整表及独立审查已完成 | 单训练seed、已看攻击；最大绝对AP交互0.003883，所有部分目标检索指标contrast为0，但完整排名并非不变。strict-independent还有共享训练路径；copy辅助另列，不替代zero |
| P4内部四格；SI4内部四格 | 所选内容/统计返回接口；新增ID/state的条件作用 | full15→selected loss、15视图成本、新00/shared token与新增参数不可跨族隐藏 |
| CATCH与LOO/GDN/PCA/IF | 相同目标/支持/校准下的实际操作取舍 | 目标访问、输入信息、重构vs预测、容量和算力不同；不是单因素架构消融 |
| LP physical−shuffle/generic | 指定文档偏好相对错误知识/普通稀疏的作用；同一physical260边集合用于跨臂比较 | generic1的known342平均密度差为0.0002913个百分点；预定容差0.5个百分点约为physical相对reference变化0.0196944个百分点的25.4倍，实际匹配远好于容差。局部query/patch未匹配；这是有实测作用的温和正则，不支持强稀疏或普遍先验无效结论 |
| normal MSE下降与FPR/coverage | 正常预测与报警用途的分离 | 分数与自己的阈值同时变化；事后交叉阈值只用于诊断，不能当新检测器 |

## 6. 当前状态与原始入口

本次更新实读本地小型结果，并采用父代理提供的2026-10-17完成凭据；没有SSH或重新
查询队列。M6、LP及CPU指标重放均已取得终态输出，分别按其实际证据验收。
若`jobs.json`仍有旧状态，不能覆盖成功manifest、完整结果或更新的调度凭据。

- semantic35 Slurm13144448已完成；本地
  `outputs/catch-completion/results/completion/semantics-v1/status.json`与manifest实读验证。
  35原条目+1预定温度替代候选、17个候选lag、9个报告period；这不是35项物理认证。
- M6三新fit的`mask-v1/{shared-zero,independent-zero,independent-real}/status.json`
  和manifest均COMPLETED；各12 epochs/1152更新、386726720参数、seed2021。
  13144728已完成（调度耗时54s；攻击脚本自身47.007s），输出为
  `results/completion/{mask-attacks-v1,mask-summary-v1}/`。12项正常重放全部exact；
  3个权重状态前后不变，6个残差+18个score数组先保存，再解析labels。
  八格汇总保留120行正常score、600行target-MSE、1920行配对probe、48行点指标、
  1248行事件结果、24行all13定位、7776行主contrast和3888行copy辅助contrast。
  这些是8格/3score对相同52事件、13部分定位事件的表行，不能当独立事件样本数。
  全部16份CSV实际行数与manifest一致，[独立科学审查PASS](reviews/mask-completion-results-audit.md)。
  三mask×三score×52事件的468个real−zero命中配对中，仅frequency/time的A212变化：
  从0变为128点中的1点命中，同时该格test2宏覆盖下降。全13部分目标检索指标contrast
  为0不代表完整排名不变。所有8格240个短probe命中100%，平均覆盖仅19.4%–22.5%。
- LP preflight13144554已COMPLETED（17.210s），observer输出/RNG与anchor重放exact，
  blocked attention mass为0；两fit batch梯度给出上述main/weak λ。来源为
  `results/completion/loop-v1/preflight/{manifest.json,strength.json}`及
  `experiments/completion/LOOP_FREEZE.json`，numeric/source冻结commit为`d07f1a3`。
  family13144730已COMPLETED（14:03:28–14:28:25 CST，1497s，exit0:0）。四必需fit
  各12 epochs/1152更新、386726720参数；reference重放exact，generic1首次平均密度匹配，
  未触发额外generic2/3。[独立终态审查PASS](reviews/loop-completion-results-audit.md)：
  全5格7200个score-probe行、5正常期、共同physical260/known342密度和全部contrast保留。
  主候选physical/time的16项门槛中8项失败、无未评项，结论STOP。128点probe的内部新增
  覆盖为0/15360；512点为193/107520=0.1795%，对reference仅提高0.01209个百分点。
  两长度的post128新增报警分别7.9980%/11.8978%，都超过5%上限。初始梯度预检不能
  代替这些效果证据；温和先验的失败不外推为所有强度/物理关系无效，不追加种子救援。
- CLEAN13144565已COMPLETED（13:48:28–13:54:57 CST，389s，exit0:0）。入口为
  `results/reproduce/hai-normal-2021-v1/{isolation.json,artifacts/data,artifacts/run,comparison}/`；
  314个检查名称唯一且全部exact，comparison SHA为
  `19da9858a3bdc97240fa95ad4a040215ba5c496a97f9f462cf83a3eea4139e35`。
  完整1152更新与选中epoch11/1056分别记录；389s是整个作业耗时。
  [验收摘要](CLEAN_RUN_VERIFICATION.json)、[Slurm凭据](receipts/13144565.json)与
  [独立审查PASS](reviews/clean-run-results-audit.md)均已保存。源隔离和fresh fit实际完成；
  环境未重装，人工跨成员重跑、其他seed/数据集/攻击与probe clean重跑尚无该条证据。
- CPU指标重放13145746已COMPLETED（25s，脚本23.691s，source `dd2134a`），入口
  `results/completion/attack-metric-replay-v1/`。冻结24个预测数组、原阈值与4个标签/元数据
  输入，重新执行同一评分实现，18/468/9/18行的四CSV及`label_audit.json`共5文件全部
  byte exact。零训练/模型forward/阈值更新，不读模型权重、raw features或train4；这是
  saved-prediction到指标的功能重放，不是新模型推理或独立算法实现。

- Fresh raw-attack13146068已COMPLETED（25s，source `e276a7a`）：读取两份原始HAI特征和
  两份独立标签，使用上述fresh CATCH权重/scaler/正常阈值。4项正常重放、2项原标签
  prefix重建和16项reference比较全部exact；6/156/3/6行四CSV也byte exact。结果为
  `results/reproduce/hai-attack-2021-v1/`，见[凭据与范围](RAW_ATTACK_VERIFICATION.json)。
  这补齐一个R50 CATCH seed2021的raw-normal→fresh fit→raw-attack→指标链；PCA/IF的
  clean证据仍是正常期。test1/test2是已看prefix，test2分钟标签原行序限制不变。

本轮打包13146283与包内重放13146376均已COMPLETED，分别73s/23s，exit0:0。
3,010个清单文件完成验证；16份mask、20份loop、5份指标输出逐字节重现，包前后未变。
本地下载归档SHA/大小匹配，bundled verifier通过，两Git仓库实际clone/checkout恢复、
158项source hash一致。见[交付凭据](DELIVERY_VERIFICATION.json)与[读者入口](READER_GUIDE.md)。
这些是相同锁定环境的CPU重放与Git恢复，不是新环境安装或新的科学重复。

主要合同入口：[SWaT](../swat/README.md)、[HAI expanded](../hai/EXPANDED_PROTOCOL.md)、
[早期21输入](../context/TRAINED_MASK_PROTOCOL.md)、[strict语义](../context/STRICT_MASK_PROTOCOL.md)、
[R50](../relations/PROTOCOL.md)、[攻击](../relations/ATTACK_PROTOCOL.md)、
[GDN](../relations/GDN_PROTOCOL.md)、[GDN seeds](../relations/GDN_SEED_PROTOCOL.md)、
[A40 reference](../evidence_paths/PROTOCOL.md)、[real3 factorial](../evidence_paths/FACTORIAL_PROTOCOL.md)、
[U3](../evidence_paths/CONTEXT_PROTOCOL.md)、[L29](../evidence_paths/RIDGE_PROTOCOL.md)、
[P4](../evidence_paths/PATH_PROTOCOL.md)、[SI4](../state_identity/PROTOCOL.md)、
[DC/AC](../evidence_paths/DC_READOUT_PROTOCOL.md)、[M6](MASK_PROTOCOL.md)、
[M6评价](MASK_EVALUATION.md)、[LP](LOOP_PROTOCOL.md)、[CLEAN](../reproduce/README.md)、
[semantic35](semantics/PROTOCOL.md)。实际数值与状态由相应manifest/完整CSV优先决定。
