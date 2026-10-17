# 最终研究范围验收清单：尚未作最终通过判定

2026-10-17。只读原proposal与rubric，核对本地小型JSON/CSV/凭据；无SSH、训练或
新推理。当前LP采用父代理报告的14:03:28 CST启动快照，不能推断它已经完成。
本清单准备下一次独立验收，**不构成“无需继续研究”的提前通过票**。

原承诺：[proposal.tex](/home/leo/Documents/year4pj/dm/dm/proposal.tex)。合同和完整履约表：
[EXPERIMENT_CONTRACTS.md](/home/leo/Documents/Codex/2026-10-11/wo/work/remote-files/experiments/completion/EXPERIMENT_CONTRACTS.md)、
[REQUIREMENTS_EVIDENCE.md](/home/leo/Documents/Codex/2026-10-11/wo/work/remote-files/experiments/completion/REQUIREMENTS_EVIDENCE.md)。
先前[完成范围审查](/home/leo/Documents/Codex/2026-10-11/wo/work/reviews/completion-scope-audit.md)
保持原样；当时指出的缺口须由下面的实际证据关闭，不能通过重新描述原问题消除。

## 1. 四个具体缺口的当前状态

| 缺口 | 已实读的新证据 | 当前判定 |
|---|---|---|
| 手册35项状态清单 | semantic35的35原项+1预定替代、单位/来源/alias、常量和各期identity/affine/lag表 | 审计任务完成；不将未识别常量、别名或文档冲突认证为物理真值 |
| 同合同3mask×2input | 三新fit均COMPLETED/1152更新，八格表已生成；16份CSV实际行数与原摘要一致，12项normal replay exact | 实验与表齐全；独立M6解释审查尚待结束，不能据表存在直接宣称干预收益或稳定性 |
| CATCH-specific soft-loop | preflight输出/RNG与anchor exact，finite非零梯度、blocked mass为0；main λ=0.00030057065500668816已冻结于d07f1a3 | family13144730刚启动；四必需+最多两额外generic、匹配终态/效用门槛仍待结果 |
| raw→新拟合→normal score | CLEAN13144565完成389s；314个唯一exact检查；固定T15 full15 R50完整12epoch/1152更新后选epoch11/1056 | 此normal anchor已通过独立审查；共享环境，未验证attack/probe、所有主表或人工跨成员执行 |

CLEAN独立审查见
[clean-run-results-audit.md](/home/leo/Documents/Codex/2026-10-11/wo/work/reviews/clean-run-results-audit.md)。
314检查的数值/结构精确一致不等于所有文本文件字节相等；来源/runtime manifest、CSV列序
和历史JSON runtime列的差异已经单列，不可将两个验收概念混用。

## 2. M6最终解读验收

- 核对8格共享T15、原29/scaler、50槽、12epoch/1152、seed/RNG和strict语义；独立mask
  的前向隔离不能被写成独立训练网络，all-token contrastive与共享参数仍存在。
- 52个事件在每格每score都保留；13个部分direct-target事件含miss，none fully covered。
  1248是8×3×52表行，24是8×3的all13汇总行，不是额外事件或独立重复。
- 主比较为三mask各自real−zero以及差中之差；real−copy另表。所有time/frequency/joint
  和两记录必须同报，不能从7776/3888条contrast中挑一个符号作为“方法成功”。
- 若观察到小效应或方向不一致，允许报告本单seed的有限阴性事实，不作等价或普遍无效结论。
  reference三seed方差、推理RNG、重复背景不能充当M6交互的不确定性。
- 只有拟将新的正面效应当主要研究结论时，才评估是否需要另冻结有限配对确认。
  不能无条件为每个阴性格补seed，也不能通过测试标签选score/threshold。

## 3. LP必须到手的证据与终止解释

| 验收项 | 应检查的证据 | 若不满足应如何记录 |
|---|---|---|
| 技术完整性 | family_execution全部动作完成、每fit完整1152更新/finite、选中权重、exact normal replay、源冻结与成本 | 失败/未完成是有效性问题；先保存现场并诊断，不能当先验负结果 |
| 干预定义与实际作用 | documented19节点、260/342边、完整角色shuffle含豁免、未知/self/padding免直接penalty；训练/selected关系密度和prior梯度 | 只证明observer存在不够；若惩罚无实际作用，不能宣称检验了有效结构约束 |
| generic控制 | 冻结normal-only匹配算法、各次λ/密度、所有尝试、MATCHED或UNMATCHED终态 | UNMATCHED是有限控制失败；不得称最近模型已匹配，更不得把差归因于物理语义 |
| 固定主候选 | physical-main/time唯一主候选；weak/shuffle/generic全表但不得替补 | 弱臂偶然较好只能作诊断，不能事后晋升来让故事成功 |
| 实用门槛 | 五期normal误差/FPR；480唯一probe的128/512内部新增coverage、post128、rank及全部分层 | hit不能替代持续coverage，720实际forward不能膨胀成720独立案例 |
| 有界结论 | 按原gate逐项PASS/FAIL及匹配限制解释科学STOP或确认资格 | 若只有匹配不可识别，结论是该设计未分离语义与稀疏，不能写“物理先验无用”；若其余实用门槛明确失败可支持不晋升该固定候选 |

LP通过预定门槛也只表示有资格考虑单独冻结的有限配对确认，不自动证明已看攻击的
泛化收益。LP未通过并不要求扩大λ、shuffle、模型或数据集网格；必须先区分“有效检验
但候选失败”“密度控制未识别”和“技术执行失败”。此处不预判将出现哪种情况。

## 4. 交付前的证据与可运行性

1. 本轮包实际完成内容核验；新CSV/JSON/NPY保留，原5训练+2攻击小表可按原路径读，
   两repo完整Git bundles可恢复；大权重只有来源SHA/大小，无原始数据或环境链接泄入包。
2. 在同锁定环境、包外fresh目录用包内原脚本重放两summary；原`output_sha256`中的CSV、
   loop `RESULTS.md`与JSON逐个字节一致；前后包内容不变，无`__pycache__`污染。
   这项目前只有脚本，尚无实际成功结果。
3. 保留clean运行和summary重放各自的声明边界。README说明raw下载/访问、锁文件、
   必要固定metadata、命令和已实测范围；不得把normal lane或保存结果重放写成全表fresh fit。
4. 最新claim→table→protocol→manifest链条与作业账本一致；没有用P4/DC/SI旧STOP代替本轮
   关闭，也没有把新任务完成反写为当时已经完成。

## 5. 允许停止计算探索的研究判断

最后审查应回答：原三个扩展是否都有直接且有效的证据；新增主要正面结论是否有足够
匹配对照与重复；负结果是否有干预有效性和停止依据；每项缩减是否仍明确列出。
这与“新方法必须获胜”无关，也不需要不可能的普遍novelty证明。

可用不超过三个问题贯穿最终故事，但结论必须等待实际结果：

1. 额外工业观测对固定目标究竟提供什么独立信息，文档映射与正常信息收益有哪些边界？
2. 给定这些信息，频率关系与文档结构约束是否改变其利用方式，效果能否与副本/普通稀疏区分？
3. 正常拟合或关系变化是否转化为可用报警与可支持的检索，而不仅是更低MSE或更稳定rank？

报告的新意应是本项目具体的受控经验事实和可反驳机制链，而非把“重构好不保证检测好”
这一一般原则写成首创。实际意义可落在信号整合、结构知识选择、误报/覆盖取舍及排查
证据；没有现场部署证据时，不宣称减少了工业事故、人工工时或达成在线延迟。

若上述科研与可运行性条件全部满足，可单独认可“当前范围不再需要容器探索”。原完整
target-only/real/copy/noise交叉、所有变体三seed、SWaT完整CI/CD及有效4096性能点、完整
loop/root-cause真值仍是明确缩减或不可支持项，不能为了签字改成已做。报告/海报/答辩、
成员理解、人工跨成员重跑和披露仍是课程交付；本清单不制作这些成品，不替成员认证贡献，
也不承诺评分。**当前最终研究范围验收仍为待完成。**
