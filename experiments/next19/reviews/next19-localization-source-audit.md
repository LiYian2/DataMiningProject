# Fixed-detector localization：独立源码审查

2026-10-19。结论：**SOURCE PASS，可以冻结后运行有界 CPU pilot；未发现需要修改
才能运行的阻断项。** 本审查不是实际结果验收，不认证真实680案例的数值重放、
GLRT晋级或任何新方法收益。没有SSH、真实缓存/权重/标签访问或神经推断。

审阅版本：

| 文件 | SHA256 |
|---|---|
| `localization_pilot.py` | `d7bcab1571d82df1c37a5e3cb350d28395ea5a0a1735afd7a2520dfe8b9cf8fd` |
| `LOCALIZATION_PROTOCOL.md` | `6d6a6fbd62823a451921343ac4b5694c38f1e84d32f5ee1cbd01e9a82d29e6b6` |
| `localization.sbatch` | `1190d41acc6e700a67b15482e89a5af877e713bd5ab02fd727adc1436619f1dd` |

位置为 `work/remote-files/experiments/next19/`。另阅读了实际被调用的
`evidence_paths/path_ridge.py` 与 `observability/common.py`；没有编辑这些源文件。

## 1. H 的方向、逆映射和 GLRT 数学

实现一致采用行向量：`e=x_T-XB-b`，`B` 为29×15，`H=I-B[:15,:]`。
目标扰动行向量 `delta` 的响应为 `delta@H`，因此第j个来源的响应是H的第j**行**。
`error@H.T` 的逐列投影正好对应这15行，并未把输入来源和输出残差目标转置混淆。

对原平均损失Ridge，令 `Omega=(C+.001I)^-1`。代码按**列**除以
`diag(Omega)[:15]` 得到 `Omega_TT D^-1`，与H一致。进一步：

- `A=[I;0]-B`，`A@H^-1=[I;-Q]`；
- `Q=(C_CC+.001I)^-1 C_CT`；
- `b@H^-1=mean_T-mean_C@Q`。

所以 full inverse 确为仅14个context条件预测的残差，不是新信息。代码和协议均
保留了这一限制；它是诊断对照，不是GLRT失败后的替换候选。`-B[15:]@H^-1`给出的
context到目标组合等效映射也符合行向量约定。这个不可识别性是预测器层面的
代数等价，不是已认证的工业因果关系。

`whitened=solve(G,H.T)` 与 `denominator=diag(H@whitened)` 给出：

`GLRT_j=(e G^-1 h_j^T)^2/(h_j G^-1 h_j^T)`。

这是允许正负幅度的一个方向上的白化残差能量消除量，分母是一次幂，不是幅度
估计平方所需的二次幂。`signature`同样是未白化的rank-one消除量。二者命名和
协议解释匹配；统计量不自动认证Gaussian误差、分布无关阈值或一般根因定位。

G由fit残差协方差加固定`0.01*trace/15`的对角加载得到。RMS控制用fit未中心化
二阶矩。所有目标保留；没有遇到小方差后加新floor或换伪逆的分支。fit残差均值
被记录，但当前实际贡献使用e本身，不对每个period/事件事后重心化。

## 2. 无标签几何和不变检测器

新拟合仅涉及正常train1/2各`[0,196608)`共393216点的均值、协方差和RMS。
源码没有调用攻击数据、标签、train4或新的context数据入口。

原`model.npz`及scaler不重拟合；所有检测继续使用原`mean15(e²)`、原pooled-calibration
q99及严格`>`。五个readout只产生排名贡献，均未被当作检测score或用于重新定义事件。
`contributions()`接收当前受扰残差，不接收clean残差，也没有用二者之差去解码来源。
clean仅用于历史重放及`delta@H`数学证书。

新算法会使用已知注入事件区间进行平均排名。这是固定评价接口，代码与文档均
披露其离线属性，不能报告为无需事件边界的在线定位器。旧680与train3已参与开发，
本轮没有把它们改称新holdout。

## 3. 历史数值重放路径

原`path_ridge.py`与`common.py`两个实际helper必须等于旧LOO manifest中的源哈希。
正常期沿用8192行BLAS块；注入保持2180行输入、原float32 `changed_window`构造、
原清零padding与原残差计算函数。

前置/过程检查实际包括：

- 五个正常残差数组与五个正常score数组，包含dtype，使用严格array equality；
- 原q99重新计算结果与保存阈值exact；原五期normal表字段exact；
- 每个680案例的完整event+132-tail score、clean score、报警布尔数组exact；
- 每例原raw事件通道能量、clean事件通道能量exact；
- 原case/response/score-summary三张表字段exact，CSV bytes另行记录。

全波形`delta@H`、单目标单位响应与矩阵重排等代数等式才使用
`atol=1e-12,rtol=1e-10`。这没有放宽历史预测、score、阈值或表格的重放要求。
失败会保留实际/预期数组，表格不等时也保留期望表；不自动改dtype或allclose。

这些是静态可执行检查；尚需真实CPU运行成功后才能写“原680检测不变已实测”。

## 4. 分母、强控制与晋级条件

源码从680规格检验600单坐标、80协调、四背景、两符号、五形态及全部T15。
最终`case_id×arm`唯一，3400行，每个case在五臂的`detector_hit`必须相同。
单坐标汇总对每臂保留600，形态120、目标40，并分背景和符号报告。

`ranking_rows()`先以原score确定是否命中。即使排名正确，未检测事件的jointHit
与joint support recall仍为0；没有只在detected子集上重新计算主要分母。
协调案例没有造一个单一target；保存名义/实际float32支持，召回针对实际非零支持。
若支持为全部15列，Recall@k只是k/15，协议已明确其辨别力限制。

GLRT是唯一候选；raw、RMS、signature、inverse均完整保留。主要门槛包括：

- 全600 jointHit1较raw至少多30例；
- 不低于RMS控制；
- 至少10/15目标不退化；
- 每种形态最多较raw损失6/120例；
- 所有历史重放和数学证书通过。

计数比较实现5个百分点边界，不受浮点`0.05`附近误差左右。RMS是实际强控制，
不是只比较raw便宣称传播结构有效。通过只写`FREEZE_NEW_STRESS`，不是成功；
若GLRT失败，没有晋升其他readout的代码路径。

## 5. Freeze覆盖、执行和验收注意

`required_paths()`实际列出**31个唯一输入、5个源文件**：

- DATA的status、manifest、columns、scaler和三个normal缓存；
- 原atlas的status、case_specs、directions；
- LOO的status、manifest、model、normal/threshold/case/curve/response/summary等11项；
- 五期LOO残差与score共10个数组。

所有旧LOO `data_hashes`项必须同时在新freeze中且hash相同。新freeze被前后核验；
旧LOO与atlas的specs/directions也要求逐文件hash相同。运行源码自身对hash核验
防止`--root`指向别处却运行不同wrapper。只调用两个已冻结的纯helper；未发现
隐式加载旧训练权重以外神经模型、额外数据或未列出的项目Python依赖。

CPU4核/8GiB/5分钟，内部240秒。无GPU资源申请，CUDA隐藏，不包含训练或forward。
失败保留phase、case、已完成检查/排名，拒绝覆盖输出，不自动重试。

**最终调用者仍须核对真实Slurm退出、`status=COMPLETED`、manifest及输入/源/输出
哈希后才能接受gate。** `gate.json`在最后一次freeze核验之前写出，单独看它不足以
认证成功；后验完整性失败会使status变为FAILED。这是验收条件，不是当前源码阻断。

## 6. 实际执行的微型检查

仅使用生成的137×29合成数据和3400行假结果表，无真实缓存或真实参数：

1. Python AST与`bash -n`通过；31输入/5源计数和唯一性通过。
2. 中等条件数合成Ridge验证H方向、精度矩阵公式、context-only逆映射和实际
   `delta@H`响应。H条件数约14.88。
3. 直接最小化一个方向的Mahalanobis残差，验证GLRT等于消除的残差能量。
4. 构造排名正确但漏检的事件，五臂joint指标均为0；全15支持案例Recall@3=3/15，
   单目标字段为null。
5. 完整600+80×五臂假表验证30/600提升可通过、29/600失败，且更强RMS会阻止晋级。

另一次任意满混合的合成矩阵H条件数约17882。额外检查“直接算出的两种逆残差逐点
allclose”在两个接近零的位置未满足同一容差，最大绝对差约5.89e-12；H和系数等式
本身通过。这不是本脚本的历史重放失败，而是未执行真实数据的补充数值示例，说明
不能把代数等价升级为所有重排逐点bit-exact。未修改源码或容差来绕过它。实际源码
保留H/G条件数，inverse也仅为对照；真实数学证书若失败，应按原合同停止。

最终判断：**可冻结执行，无必要的额外源码修改或测试网格。真实结果与科学晋级
等待实际作业及结果独立验收。**
