# Completion story review

2026-10-17。独立读取本地小结果和冻结协议；无SSH、重训练或攻击数据重分析。
本审查区分本轮研究是否足够收束与可复现交付是否已经通过。

## 判断

**新增GPU研究可以停止；完整交付检查仍需完成。** 现在能写出一个具体工业问题的
受控实证研究，不能写成已发明更优检测算法。继续做强度网格或增加失败候选的种子，
不会自动补足算法novelty，也违反本轮已冻结的停止规则。必要的fresh模型raw attack
lane仍可使用计算资源；它检验交付链，不承担寻找新正结果的任务。

主问题应保持为：**已有观测和过程关系何时能成为可靠的异常证据，而非仅让正常
信号更容易被重构？** 这个问题同时覆盖信息来源、模型依赖与实际评价，不需要
把全部探索拼成一个已被证实的因果机制。

## LP终态核验

读取`loop-v1/family_execution.json`及`loop-summary-v1`的gate、matching、density、
normal MSE、probe汇总、training assets与manifest；后者20个输出文件hash全部一致。
family为COMPLETED，scientific decision为STOP；四个新完整fit、一个复用reference。
没有密度匹配重试、攻击记录使用或train4使用。

- 主候选physical/TIME：16项中8通过、8失败。实现/重放、密度控制及三非校准期的
  正常FPR/MSE均通过；不是训练崩溃或正常性能灾难。
- step128新内部覆盖相对reference/shuffled/generic均提升0；step512仅提升
  0.01209/0.01674/0.00744个百分点，均远低于各5个百分点的门槛。
  主臂step512新内部覆盖本身约0.1795%。
- post128新增报警为7.998%/11.898%，均超过5%。两种长度hit仍为100%；
  “发现一次”明显不能回答“持续覆盖”。这些是完整窗口数字probe，不是物理
  攻击或在线时延测量。
- generic1实际密度差2.912813062e−6（0.0002913pp），不仅仅落入较宽的0.005容差。
  但匹配仅针对相同342边的pooled expected密度，不保证逐patch、逐query或邻接相同。
- physical相对reference的pooled expected密度只减少0.0196944pp；sampled密度反而
  略增约0.0221pp。干预有非零梯度且学习概率变化，但不能称形成了强稀疏结构。
  最终变化弱，使“物理语义无效”的机制否定站不住脚。
- full-role shuffle改变124矩阵项，保留260条惩罚边和度数多重集；并非所有边都错误。
  已知节点/豁免来自有局限的文档语义，不是经独立认证的物理因果图。

这支持**该具体软偏好在既定预算下未形成有用改进**，不是所有物理先验无效，
也不是各臂统计等价。保留自身content/RevIN路径后，图正则没有移除整窗平移
不变性的结构保证；这一点与弱干预结果相容，但不能单凭它断言完整失败根因。
只有一个训练seed和一种错组映射，不应产生显著性或一般泛化结论。

## 能成立的三项贡献

1. **来源与信息价值的可核查边界。** 手册审计、real/copy/noise/stale及单列归因
   区分文档映射、近似副本和相对base29的局部预测价值。10项恒定对应不具备
   lag/affine可识别性，温度替代更符合数据也不认证独立传感器。三context收益
   不能归给压力列；M6同合同real3未一致改善检测。这是对“加传感器”的具体
   证据要求，不是所有额外信息都无用。
2. **正常适应与异常保留的实际取舍。** LOO29的目标排除带来可解释的直接数字响应，
   却有正常工况偏差和漏掉真实事件的代价。CATCH在已看记录的覆盖及正常PCV02
   水平适应上保有优势。M6、state×identity、DC readout和LP回答不同受控问题，
   不能合并成一个objective不变的消融，也没有共同证明某个单一机制。
3. **把评价与可重建性接回运维问题。** AP、一次命中、内部覆盖、正常迁移误报和
   联合检索给出不同排序；种子稳定top1并不认证直接目标正确。跨阈值诊断解释
   正常偏差如何在更低校准阈值下显现，而非事后改阈值救候选。正常anchor实际
   raw→1152更新→评分314项精确通过，为这些实证提供可信实施基础。

这里的novelty主要是特定工业场景中匹配、可追溯的empirical insight及控制设计，
不是物理图、目标掩码、统计量预测或DC/AC分解的首创。PGRGAT、HEIGHTS和Garg等
先例已限制高层firstness；未共同复现这些方法，不能声称优于它们。实验数量和
失败数量本身没有研究贡献。

## 必须留下的限制与交付条件

M6/LP只有一个训练seed；普通CATCH三seed不能提供其交互效应的不确定性。
R50/C3/M6/LP是固定15目标全重构损失，P4/SI4是每例单目标损失，U3另拟合scaler
并裁边，LOO29是逐点Ridge；跨family差别不能统称纯结构效应。test1/test2已看、
train3已参与开发，不能变成新holdout；train4保持未用。52个事件仅13个具有T15内
部分直接目标，检索不是完整根因评估。离线覆盖、正常报警片段也不是实际工单成本。

完整交付的证据还需分开核验：fresh模型从raw重建并执行attack评分的入口；
已保存预测重新计算AP、event及all13等指标；包中labels/eligibility/columns、
source/input hashes和命令依赖齐全。正常clean run复用了披露的`.venv`，不是
新环境安装验证；同实现指标重放也不是独立算法复现。三者各自回答不同问题。

这些交付验证通过后可以结束资源使用；若失败，只修复可追溯的交付缺口，不重选
模型或放宽数值比较。无需为让故事显得“更novel”另开GPU网格，也不能在尚无
凭据时把研究STOP写成整个proposal全部完成或承诺课程分数。

证据入口：`outputs/catch-completion/results/completion/{semantics-v1,mask-summary-v1,
loop-v1,loop-summary-v1}/`，`outputs/catch-completion/results/reproduce/hai-normal-2021-v1/`，
`work/reviews/{semantic-results-audit,clean-run-results-audit,a40-results-audit}.md`，
`work/remote-files/experiments/completion/{LOOP_PROTOCOL,LOOP_DESIGN,NOVELTY_AND_CLAIMS}.md`。
