# Whole-project independent acceptance

2026-10-17。审查者：proposal_audit。本文替代旧审查中的**当前状态判断**，不改写
`completion-final-acceptance-checklist.md`、此前各候选的STOP或冻结实验合同。

## 最终结论：限定研究与技术交付通过，可以结束计算探索

**在已公开缩减的研究范围内，不再需要新增GPU研究实验。** 这不是因实验很多、
失败很多或能够重新包装故事，而是原主问题的三个关键环节已有实际、有对照的
证据：额外工业观测有什么可识别的信息；CATCH的关系方式/过程先验是否把它变成
操作收益；检测与检索的不同指标是否支持同一个判断。M6和LP补的是原proposal
实际缺少的神经网络实验，不是以更多文字替代实验。

**限定范围的研究与技术证据交付可验收。** 代表性的fresh raw→attack计算链、
本轮证据包、包内可移植summary/原指标重放、本地完整性校验与两Git bundle恢复
均已有实际通过凭据。raw和portable各有独立结果审查；本审查另核对实际小输出、
恢复树158个源文件和两Git状态。没有遗留必要的GPU研究、模型推理或CPU重放作业。
报告、海报、答辩、贡献/AIGC披露和人工跨成员运行没有因代理审查而完成。

可接受的结束陈述是：**“限定范围的研究和技术证据交付完成，可以停止继续占用
计算资源；原proposal的缩减项和课程人工交付仍明确保留。”**
不可写“原proposal全部完成”“课程A+已保证”或“已提出更优的新检测器”。

## 审查依据与独立性

本次重读了原`/home/leo/Documents/year4pj/dm/dm/proposal.tex`的研究与交付承诺，
课程`work/research/7-02. Project_Assessment_Rubrics(2).txt`，completion的
`EXPERIMENT_CONTRACTS.md`、`REQUIREMENTS_EVIDENCE.md`、`NOVELTY_AND_CLAIMS.md`、
`READER_GUIDE.md`，以及semantic/M6/LP/CLEAN/story/code-delivery独立审查。
当前实际状态另以本地`outputs/catch-completion`中LP family/gate、CLEAN比较凭据
和CPU指标重放manifest/comparison为准。旧状态说明不推翻实际终态。

这是本地小文件和科学范围审查，没有SSH、重新训练、读取全部raw数据或重载大权重。
此前M6/LP的独立数值审查负责完整表重算，本审查不声称又独立重算一遍所有数值。
我参与了部分研究脚本和新raw-attack入口的实现；因此raw-attack数值正确性的
独立验收必须以context_value的源/结果审查和实际运行凭据为依据，不能仅靠本人的
代码判断。共享环境运行不是新的环境安装、OS访问轨迹或另一个人类成员的重跑。

## 原先的必要缺口是否真正关闭

| 必要问题 | 实际证据 | 本次判断及保留边界 |
|---|---|---|
| 原手册35对应点是否只是假定 | `semantics-v1`保留35原条目、1个文档预定温度替代、六raw哈希、意义/单位/范围/出处、fit选择的−8…8秒lag及其余期报告 | **逐项审计工作完成**。10项恒定关系不能识别affine/lag；别名和温度对应/范围冲突未强行认证。已核查不等于35对物理等价。 |
| 原CATCH输入×mask交互是否被其它模型或不匹配探索替代 | M6六主格为base29+zero/real3×frequency/shared/strict-independent；两copy3辅助格另表。三新增fit各1152更新，初始化/目标/scaler/窗口/50槽一致。八格normal/probe/attack表完整；12正常重放exact，全部52事件/13部分目标含miss | **最小完整预算交互缺口关闭**。实际最大绝对AP交互约0.003883，单seed且方向不一；不证等价。base29≠pure-target、copy3≠旧copy21；有效可训练容量仍有差异。 |
| 原CATCH-specific soft-loop是否真的实施并有合格控制 | LP source `d07f1a3`，reference重放及physical/shuffled/weak/generic1四个完整fit，均12轮/1152更新。五期正常和480唯一probe/模型×3评分保留；generic1首次按normal密度匹配，无额外fit；完整角色置换控制 | **有界soft-loop比较完成**。family为COMPLETED，主候选physical/TIME为STOP。不能用其它D→Z关系模型或selected-target网络替代该项；本轮已没有这个替代问题。 |
| 源码是否只能依赖旧训练产物运行 | CLEAN job13144565从六raw重新对齐/fit scaler/cache，重新fit R50 CATCH、PCA/IF，五期normal评分；389秒，314唯一exact，选中epoch11/1056而训练确实完成1152更新 | **正常anchor从raw到训练/评分的隔离运行完成**。共享`.venv`、同硬件环境；不能扩为所有攻击或所有variant的fresh复现。 |
| AP/event/localization是否只有保存的结果表 | job13145746，24保存预测数组+原标签/eligibility/阈值重新执行原评分链；18 metric、468 event、9 all13、18 byrecord及label audit共5文件byte exact；25秒，无fit/forward；job13146376再从包内执行，5文件仍exact | **已完成指标功能与包内执行重放**。这是同一指标实现，不是独立实现或fresh model攻击计算。 |
| 真正检测流程能否由raw走到报告的一个代表性攻击结果 | `reproduce/attack.py`冻结`e276a7a`，job13146068实际COMPLETED25秒；fresh正常model/scaler/阈值，重建原两前缀，预测先保存再解析label；16唯一exact、4 normal/2 label精确、4CSV byte-equal | **实际数值验收与独立结果审查PASS**。这是代表性CATCH完整计算链，不能扩为全部variant或新环境重现。不是靠保存旧预测替代fresh forward。 |
| 包是否真的能由读者校验、恢复和执行 | job13146283打包并核验3010文件；job13146376用外部locked环境和包内source实际重放16 M6+20 LP+5指标文件，41输出全byte exact，包前后不变；本地两Git bundle恢复、158源hash和clean树已实核 | **已完成有界交付验收**。guide给出实际数据/源恢复/环境/fresh命令；摘要重放与原评分重放分别执行。没有把源文件存在当成运行成功。 |

这些项目均已有各自范围的执行与审查证据。尤其CLEAN的314科学exact
不等于每个manifest/运行时间文件byte exact；最小包中缺少旧权重/大型数组时，历史
`compare.py`不能凭digest重新执行全部314检查。fresh `run.sh`不依赖这些旧字节。

## 主故事是否完整、有insight和现实意义

主线可以直接沿原proposal的问题推进：**额外观测和过程关系什么时候能成为
可靠的工业异常证据？** 实际场景是可以接入更多传感器/内部控制量，但正常工况
也会移动；仅“预测更准”或“攻击期间响过一次”不能决定部署是否有用。

最多保留三个RQ，每个都已有可失败的检验，而非根据结论临时命名：

1. **额外观测在固定目标上增加了什么信息？** 手册语义、正常条件预测、
   real/copy/noise/stale与单列归因把“更多维度”“重复读数”和局部增量信息区分开。
   U3的TIT01 MSE改善42–75%主要来自回水箱温度，适用对象是base29而非全部86字段。
   同一screen的train3自身q99误报约0.28%→2.60%，已经否定把预测收益直接当检测收益。
2. **CATCH的关系/信息路径能否把信息转成持续、可校准的异常响应？** M6在3种mask
   ×5正常期中加入real3后，15目标平均MSE均略升0.35–1.38%；这不证明所有目标变差。
   同时短probe命中100%，覆盖却只有19.4–22.5%。LP的语义先验对照保住正常门槛，
   仍不能改善持续覆盖。LOO29、target-path、DC/AC和state×identity提供相邻而有区别
   的诊断：不能合并成一个目标函数不变的纯架构消融，更不能共同证明单一根因。
3. **怎样判断实际报警和排查线索可靠？** 已看真实事件的AP、命中、内部覆盖、
   正常迁移误报及含miss的联合检索并不等价。LOO29 test1 AP约0.6622，高于CATCH
   time三seed均值0.3492；CATCH却命中14/14而LOO11/14，覆盖48.58%对28.20%。
   这保留了CATCH的现实价值。13个部分直接目标事件中12个top1跨CATCH训练seed
   相同，其中11个未命中文档直接目标；稳定性本身不能认证解释正确。

以上不是“复杂模型无用”或所有指标都不可信。它给读者一个具体可检验的工程判断：
字段来源/信息、模型实际使用、正常迁移、异常内部覆盖与报警后线索分别需要证据。
普通CATCH的正常水平适应和部分事件覆盖优势，与简单LOO的部分记录AP优势同时保留，
因此主故事不依赖新模型必须获胜，也没有围绕一个极窄失败样例自行闭合。

可辩护的novelty是**文档约束的工业案例中，匹配关系干预与强简单对照揭示的具体
实用取舍和失败边界**，以及把信息价值、响应和检索分开验证的实证组织。它不是
一般命题“重构好不等于检测好”的首创，也不是物理图、目标掩码、统计量预测或
DC/AC分解的首创。已有PGRGAT/HEIGHTS/Garg先例已在台账中限制firstness；未在共同
合同复现这些方法，不能声称超过它们。实验数量、负结果数量和代码规模不计为novelty。

## LP负结果足够停止什么，不足够否定什么

实际门槛有16项：实现/正常重放、密度控制、3非校准正常期FPR/MSE共8项通过；
两长度分别相对reference/shuffled/matched-generic的内部覆盖增益共6项及post128
两项失败。step128为0/15360内部新增报警；step512为193/107520，增益相对三个
控制分别仅0.01209/0.01674/0.00744个百分点，远低于预定各5个百分点。
post128为7.998%/11.898%，超过5%。这不是训练失败或未完成训练被误当负结果。

generic1实际密度误差2.912813062e−6，匹配并未因宽容差而失效；但只匹配342条
已知非自边的pooled expected密度，不等于局部query/patch分布一致。physical相对
reference的这一密度仅减少0.0196944个百分点，仍接近0.5；温和干预不是强结构。
完整角色shuffle改变124矩阵项并保留260惩罚边及度数多重集，也不是每条边都错误。

因此LP支持停止**这次强度规则和预算的固定主候选**。它没有证明所有物理先验无效，
也没有充分否定更强结构约束。若最终报告要主张“强结构在此任务也没有用”，必须
另行预注册并实测真正有足够幅度的干预；当前不作此主张，就不需要为完成课程项目
追加强度网格。weak不能在主臂失败后晋升；三seed重复失败候选也不能自动修复其
机制解释或带来算法novelty。LP数字probe包含超物理范围的阀门扰动，应明确为
响应测试，而非物理攻击仿真或在线报警延迟测量。

LP按预定门槛在normal/probe阶段停止，**没有新的真实attack评价**；P4/SI4等被门槛
拒绝的候选同样不能补写攻击AP或称其已在全部真实事件上失败。停止规则回答的是
是否值得晋升候选，不是用合成扰动替代真实攻击结论。继续已失败候选的test评价
不属于当前必须补的工作；若报告将先验优劣解释为真实攻击AP排序，就需要另一个
明确、有界且不择优的评价合同，或撤回该主张。

## 原proposal中仍未完成的命名承诺

“明确缩减”必须留在报告或补充材料，不能写成“全部完成”。以下边界目前不构成
继续占用GPU的必要理由，但会限制能够写出的结论：

| 原命名范围 | 实际保留的缩减 | 哪种新主张会重新需要实验 |
|---|---|---|
| SWaT完整CI/CD/full机制格 | SWaT做发布复现、RevIN/窗口/失效；HAI早期21输入249更新机制格。M6没有full-budget fully-connected格 | 宣称已在SWaT完成全部关系机制对比，或对全连接作同预算优劣结论 |
| target-only/real/duplicate/noise×3 mask全部交叉 | 早期四输入、pure-target边界、C3 real/copy×2、M6 base29 zero/real×3+copy辅助；全预算noise/pure-target跨3mask未做 | 对完整原网格下所有输入方式作系统交互/普遍鲁棒性结论 |
| 所有报告比较均3seed、paired SD | 普通CATCH及若干baseline/动态分支重复；M6/LP和失败候选为单seed，reference/RNG方差不能代用 | 晋升某M6/LP方向为稳定方法改进、声称显著/等价；届时需要成套匹配重复，而非择优补一个赢家 |
| SWaT L/2,L,2L有效性能曲线 | 1024/2048有效，4096失败现场保留；窗口变化伴随参数变化 | 宣称完整三点性能趋势或纯窗口长度因果效应 |
| prior强度与错误分组敏感性 | main与main/10、一种完整角色shuffle、首个normal密度匹配generic | 宣称强度/错误率普遍稳健或强图机制已被否定 |
| 完整target/loop定位 | 全52事件，只有13个具有T15内部分直接目标；无事件完整named-target覆盖 | 宣称完整根因定位、完整loop准确率或attention提供因果认证；当前数据不能补造真值 |
| single-command跨成员全部结果fresh rerun | 正常anchor与代表性CATCH raw攻击链已fresh验证；其它主表有分级重放和历史源/资产，非全部fresh统一入口 | 宣称所有主表从raw一条命令重跑，或组员已独立安装并运行 |

train1/2限定段、train3开发、test1/test2已见、train4未用的角色必须维持。
不为制造新holdout结论而打开train4，也不以已经看过攻击标签选择新score/融合权重。
两个HAI视图不是两独立数据集。R50/C3/M6/LP full15 objective、P4/SI4 selected-target、
U3不同scaler/行支持及LOO逐点模型不能混成一个公平排行榜。

## 最终交付的必要验收门槛

下列交付验证均已有实际记录，不是新的研究探索，也不再保留CPU交付pending。

| 验收门槛 | 必须读取的凭据与硬条件 | 当前状态 |
|---|---|---|
| Fresh raw攻击链 | job13146068实际COMPLETED25秒/0:0；fresh normal/state/source绑定；4 normal replay exact、2 raw label prefix exact、16唯一比较exact；2 residual+6 score先落盘再label；6/156/3/6表行完整；4CSV byte-equality也为true | PASS |
| Raw独立结果审查 | context_value的`raw-attack-results-audit.md`核验34源码hash、receipt/freeze/state绑定、16唯一检查、4CSV实际bytes/hash、all52/all13含miss分母及逐事件完整排名/检索公式 | PASS |
| Completion capsule | job13146283实际73秒/0:0；3010列单文件、763665574字节，14权重文件明确排除，无raw；包内两Git bundle核验，root f3d1d73与CATCH 26ca0ae；本地解压后同计数完整验证 | PASS |
| 可移植summary与原指标重放 | job13146376实际23秒/0:0；包外locked环境、`-B`、fresh外部输出；16 M6+20 LP（含RESULTS.md）+5原指标输出全byte-equal；包前后verify且不变；独立portable结果审查确认 | PASS |
| 本地完整性和源恢复 | `local-verification.json`及`git-restoration.json`实际成功；root f3d1d73/CATCH26ca0ae，30/24可达commit，父gitlink正确、两树clean、158源hash匹配；我另外重新hash全部158文件并读Git状态 | PASS；没有新环境安装/本地训练 |
| 最终交付入口 | 包内根README优先链接READER_GUIDE，提供主表→输入/命令/预期输出/tested scope及数据/恢复/环境规则；已核对包外`DELIVERY.md`与`DELIVERY_VERIFICATION.json`，五份伴随凭据实际size/hash一致，明确关闭冻结快照CPU pending | PASS（导航、当前状态与命令范围）；不把saved tables称为sample-data exception |

此次没有需要数值救援或重新选模的失败验收项。未来若读者在另一环境复现不一致，
应记录真实差异、修复依赖或实现问题，不放宽阈值、改变标签或重新选seed。
**本次无必要的新增GPU研究训练、重复推理或CPU重放；可以结束容器计算探索。**

## 课程交付与rubric边界

Code优秀档的文字要求是完整workflow与可复现报告结果，及清楚的数据/环境/命令；
它不是“文件很多”或“哈希正确”。本轮补fresh raw攻击链正是为关闭代表性检测
workflow的实际缺口。即使通过，也必须在交付矩阵区分：fresh raw训练/评分、
保存预测的评分重放、保存表的汇总重放和历史证据。不能承诺所有探索神经模型都
在新环境从raw重训一次，也不必为每条历史探索追加GPU重训来满足审查。

Report/Poster/Q&A/Peer部分仍需人类实际交付与掌握。研究材料已经支持清晰的问题、
方法、对照和有界结论；它没有生成课程成绩，不能替代海报排版/讲解、按证据作答、
成员贡献和AIGC来源披露。原proposal跨成员独立运行没有人类成功凭据，仍应列为未做。

正文可用四张主图组织证据，而非逐任务日志：①字段来源/条件价值与M6桥接；
②正常迁移与异常内部覆盖的CATCH–LOO取舍；③M6/LP匹配控制及明确负结果；
④AP/命中/覆盖/联合检索不同结论和代表事件。其它失败族、完整分母/成本/复现凭据
放补充材料，并保留每个实验合同。已有故事足够支撑6–10页有分析的课程报告；
这不是宣称报告/海报已经完成，也不是保证原创算法或发表级firstness。

## 最终判定记录

- 科研范围：**ACCEPT WITH EXPLICIT SCOPE / STOP NEW GPU RESEARCH**。坚持本文及原
  REQUIREMENTS_EVIDENCE中公开的缩减与claim边界；不得将描述性单seed结果升级为
  普遍方法优越性或物理机制否定。这些是结论适用范围，不是等待额外实验的条件。
- 技术交付：**PASS**。实际raw链、包、portable replay、本地完整性与源恢复均通过；
  不等于全部variant fresh rerun、新环境安装或人工跨成员复跑。
- 全部原proposal：**NOT FULLY FULFILLED**；保留上表命名缩减，不能偷偷删承诺。
- 课程人工交付：**NOT ASSESSED AS COMPLETE**；评分和成员理解不由代理验收保证。

### Raw运行实际凭据补记

我独立重新计算了新raw结果`comparison.json`及四个小CSV的SHA256，核对16个检查名
唯一且全部exact，四CSV为6/156/3/6行且byte-equal。comparison摘要为
`1f081292bbd6a3ff776bf56b65cd561c99c59db8fd67888fff9faedd29862a4e`。
job13146068凭据记录14:53:29–14:53:54 CST、25秒、A40/gpu3-6、source e276a7a；
manifest记录程序内部18.67秒，两者是不同计时范围而非矛盾。selected-state digest
与已实测CLEAN一致；零训练/阈值更新，未读取历史模型/数组，train4未用。
4个normal重放最大差为0；两个原标签前缀hash匹配。test2仍仅认证原行序与分钟时间戳
一致，不能独立认证亚分钟顺序。源码作者本人的这些检查不代替独立审查；context_value
随后完成的`work/reviews/raw-attack-results-audit.md`已PASS，另核对34源码hash和全部
逐事件检索公式及分母，未发现额外GPU验证需要。两份审查均区分remote大数组记录
验证与本地小文件实际重hash，不将其冒充独立重算全部AP。

### CPU交付实际凭据补记

job13146283（source f3d1d73）在cpu1-102实际15:00:57–15:02:10 CST运行73秒；
dependent job13146376紧接15:02:10–15:02:33运行23秒，两者COMPLETED/0:0。
归档为573865063字节，记录SHA256
`6bc61b0fcff2b0eabfa7505ffe53926be943bfa4088be284e9e3b6eb01d77826`；manifest摘要
`02300130a139aa0f83e97a371f50bfe3b06d009da8c731980946266c55fd00b6`。
我在本地小文件中核对archive/verification/receipts与replay结果相互一致，并重新
hash全部41个下载后的重放输出，全部等于期望/原输出记录；检查名唯一，无缺失。
分解为16个M6、20个LP、5个原指标重放输出。replay comparison摘要
`8222f90d327556b332ce212df786a54c6834b9bdfa36f842978a9bf89f39243d`。

记录中bundle前后均verify且不变、errors为空、没有raw读取/权重加载/fit/阈值更新。
指标重放会读取所打包预测数组，完整性检查也会hash这些数组；“CPU无需模型训练”
不能错误写成“完全不读取数组”。大型archive完整性与Git恢复由父代理本地执行，
本人的41小输出核验不替代那项检查。最终审查作为**包外完成凭据**归档，不能
声称它已包含在冻结f3d1d73的不可变capsule中。

### 本地恢复与最终签字

本地`local-verification.json`与远端verification计数、头指针、LP STOP和CLEAN exact
一致。`git-restoration.json`保存了实际clone、detached checkout、gitlink、HEAD、
状态及commit计数的命令/returncode；全部成功。2026-10-17 07:08:00 UTC记录的
恢复位于`outputs/catch-completion/git-restoration/dm`。我另读取两树实际HEAD及
`git status --porcelain`，重新hash记录中的158个source文件，并核对capsule的
manifest digest；全部与凭据相同。没有重跑全archive哈希、训练或安装新环境；
父代理的完整性执行与我的小源核验在这里分别标明。

已读research_extension的[portable独立结果审查](completion-portable-results-audit.md)，
它另外核对41唯一输出与原输出的实际bytes、
SHA和大小，37 CSV合计31596行，以及五子命令exit0、前后verifier与manifest关联。
这些checks没有改变冻结科学源或不可变capsule。包内旧README/guide记录打包前的
pending属于历史快照；包外本次成功凭据关闭该状态，不倒填或覆盖快照。

最终live入口`experiments/completion/DELIVERY.md`和`DELIVERY_VERIFICATION.json`
也已核对；后者列出的5份伴随凭据均实际重hash/size相符，保留原proposal未全部
履约、新环境/人工复跑未验证及本最终审查不在冻结包内的false状态。它没有用
打包成功推出新算法、全量fresh重训或课程交付已经完成。只需维持这份包外当前
状态说明，无需为了更新历史pending文字重打包或重跑科学实验。

**最终签字：科学研究与限定技术证据交付PASS；无需进一步容器/GPU探索。**
原proposal全部履约和人工课程交付不在此PASS范围内。剩余工作是将已有证据清楚、
诚实地制作成课程报告/海报与答辩材料，并完成实际成员贡献及披露，不是继续寻找
一个更好看的模型胜利。历史审查、源冻结和已失败候选保持原记录。
