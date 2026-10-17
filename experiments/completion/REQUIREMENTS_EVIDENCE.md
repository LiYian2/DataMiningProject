# 原 proposal → 证据 → 尚缺工作

审查日期：2026-10-17。原文：
`/home/leo/Documents/year4pj/dm/dm/proposal.tex`。本表保留原文的命名承诺，不用后续
探索数量抵销未做的原实验。实验可比性与合同编号见
[EXPERIMENT_CONTRACTS.md](EXPERIMENT_CONTRACTS.md)。

**当前不能写“全部 proposal 已完成”。** 35项语义审计已完成；最小mask补格正在训练；
CATCH-specific soft-loop与clean raw运行尚待完成。过去P4、DC/AC、SI4的STOP是
各自冻结候选的科学结论，不是整个项目完成证明。

状态含义：**完成**指对应的有界证据已实际形成，包括负结果；**明确缩减**记录原范围
没有全部执行及理由，不等于给原承诺打完成勾；**待完成**指必要工作仍需实际输出。
本文只交付科研证据地图与技术重跑边界，不制作报告/海报成品或安排成员分工。

## 1. 证据索引

`P`表示项目根`~/dm`；`L`表示本地
`/home/leo/Documents/Codex/2026-10-11/wo/outputs`。旧结果原地保留。

| 编号 | 已读取的主要证据入口 | 用途与范围 |
|---|---|---|
| E01 | `L/swat/completion.json`、`published_protocol.csv`、`per_seed.csv`、`full/*/metadata.json`、`event_duration_audit.csv` | 10个已完成官方/简单基线run；发布与操作指标分离，35个标签事件 |
| E02 | `L/next-round/dm1-diagnostic/results/swat/full/catch-score-norevin-diagnostic-v2-2021/first_nonfinite.json`；`captured-mask-replay-full/result.json`；`repaired-controls/`；`window-4096-failure/`；`L/status-2026-10-13/results/swat/controls/` | 完整失败现场、修复匹配对照、窗口结果/失败；不是把组件风险当所有失败根因 |
| E03 | `L/next-round/`的HAI expanded/test2与SWaT fusion；`P/experiments/hai/EXPANDED_PROTOCOL.md`、`fusion/PROTOCOL.md` | 全86目标pilot/扩展与旧冻结test2、全局水平/简单融合；不同于后期T15 |
| E04 | `L/proposal-extension/results/context/`；`P/experiments/context/{RESULTS_AND_NEXT_STEPS,TRACKING_RESULTS,MASK_AND_ATTACK_RESULTS}.md` | 早期正常配对、条件Ridge/局部结构、跟踪IF、21输入249更新mask和评分/攻击审计 |
| E05 | `L/relations-extension/results/relations/{normal-data-2021,catch-context-2021,target-only-context-2021,baselines-2021,attack-evaluation-2021}/` | R50四输入full预算、纯目标正常边界、PCA/IF、20个固定攻击候选 |
| E06 | `L/relations-extension/results/relations/{gdn-2021,gdn-diagnosis-2021,gdn-seeds-2021-3021-4021}/`；`L/dynamics-extension/` | GDN适配/因果访问检查、self对照、配对seed；小context分支与D→Z软配对研究，后者不是CATCH loop |
| E07 | `L/observability-extension/`，特别是`results/observability/{hai-cpu-v1,swat-cpu-v1,full-context-information-v1,attack-check-v1}/` | 多时长/形态atlas、L15、PCA评分、225维增量信息与normal/attack差异 |
| E08 | `L/a40-evidence-paths/results/evidence_paths/{reference-2021-v1,reference-3021-v1,reference-4021-v1,reference-attacks-v1,inference-rng-v1}/` | 完整CATCH三训练seed、固定checkpoint推理RNG、全52/部分13定位与稳定性 |
| E09 | 同E08前缀的`{context-utility-v1,context-source-attribution-v1,context-diagnosis-v1,path-ridge-v1,ridge-attacks-v1}/` | real3对目标预测的价值与阈值/工况代价；匹配scaler的L29基线 |
| E10 | 同E08前缀的四个`factorial-*-2021-v1/`及`factorial-attacks-v1/` | C3四cell实测、normal/probe、全部12模型×score候选，60条检测contrast |
| E11 | 同E08前缀的四个`path-*-2021-v1/`、`path-diagnosis-v1/`、`dc-readout-normal-v1/`、`dc-readout-diagnosis-v1/`；bundle `summary/path_gate.json` | P4与DC/AC有效负结果、阈值/误差分解与停止记录；没有候选攻击结果 |
| E12 | `L/a40-state-identity/results/state_identity/{00,10,01,11}-2021-v1/`、`summary-v1/`、`use-audit-v1/` | SI4完整四格、19条件、600/80案例分开、固定权重功能使用与科学STOP |
| E13 | `L/catch-completion/results/completion/semantics-v1/{status.json,manifest.json,manual_semantics.csv,resolved_candidates.csv,pair_period_metrics.csv,candidate_summary.csv,fit_lag_sweep.csv,raw_inputs.json}`；[SEMANTIC_FINDINGS.md](SEMANTIC_FINDINGS.md) | 已完成35条原清单+1文档预定替代；单位/含义/来源与六raw哈希、normal-only数值/lag状态 |
| E14 | `P/experiments/completion/{MASK_PROTOCOL.md,MASK_EVALUATION.md,mask_closure.py,mask_evaluate.py,mask_summary.py}`；`L/catch-completion/results/completion/mask-v1/preflight/` | M6冻结设计与已完成preflight；三新fit/攻击/汇总仍待输出 |
| E15 | `P/experiments/completion/{LOOP_DESIGN.md,LOOP_PREFLIGHT.md,LOOP_PROTOCOL.md,loop_prior.py}` | 有界CATCH soft-loop设计、260/342边与文档组/豁免；代码或排队不是实测通过 |
| E16 | `P/experiments/reproduce/{README.md,contract.json,backbone_config.json,prepare.py,normal.py,compare.py,run.sh}` | 独立raw→normal score入口，显式metadata而非历史模型依赖；clean运行尚待实际成功 |
| E17 | `L/a40-evidence-paths/{README,REPRODUCE,CLAIMS_AND_EVIDENCE}.md`、`jobs-final.json`；`L/a40-state-identity/`及delivery核验；`P/experiments/completion/jobs.json` | 保存包/源哈希/成本/作业历史；精确表图重放已做，但与clean训练、跨成员独立运行不同 |

新结果提交后，父代理应追加E14–E16的成功manifest、状态、必要断言和输出目录，而不是
仅把这张表里的状态词改成“完成”。`jobs.json`可能滞后于最新调度，本文下面明确记录
所采用的父代理状态快照。

## 2. 逐项履约

| 原 proposal 的明确要求 | 证据与实际完成内容 | 状态、未完成项与解释边界 |
|---|---|---|
| 固定paper/code/data/preprocessing版本，公开差异 | E01/E02/E05/E08/E13/E17；paper v5、CATCH基准commit、HAI revision、runtime source、data hashes、锁文件 | **完成核心版本溯源**；现代Python/Torch与原作者环境不同，不能承诺跨硬件逐位训练相同；旧无root commit阶段靠snapshot/hash溯源，不捏造Git历史 |
| SWaT score与label脚本分别复现、对v5表格 | E01；各3seed、两套发布profile；发布score补尾与label阈值另表 | **完成**；匹配发布数值不是新方法成绩；常规正常q99主表不能拿来直接替代affiliation表 |
| PCA reconstruction、Isolation Forest基线 | E01/E03/E04/E05；各合同明确targets、scaler、fit与score方向 | **完成**；项目sklearn定义与论文TODS/Merlion不同，PCA确定性不伪造三seedSD |
| missing/constant通道、正常窗口/工况审计 | E02/E04/E07/E13；全86/225、重复行、拟合/迁移尺度及低变异目标 | **完成审计**；常量计数依赖fit区间与唯一值准则，早期159与后期158不能当全局矛盾或静默改数；不删除困难通道 |
| 验证手册35对应点的语义、单位、值、lag | E13；原35行完整，另1预定温度替代，−8…8s在fit选、其余期固定报告 | **审计工作完成，未全部认证**：10常量不识别affine/lag；P1_B2016别名仍未认证；DM-TIT02映射冲突保留；范围524320不猜编码。不得写“35对可互换真值” |
| HAI/End严格timestamp join、run boundaries、fit-only transform | E04/E05/E10/E13/E16；配对边界、每记录角色段和gap、cache哈希 | **完成已有实验**；CLEAN独立重建仍待完成。共享记录的paired view不等于独立新数据集 |
| 固定T用于loss/score/localization，context变化 | E04/E05/E08/E10/E14；T15固定和50槽控制 | **完成各family内部约束**；H86→T15、full15→selected-target是不同任务合同，不能跨族称只改context |
| full/channel-independent/fully-dependent CATCH机制比较 | E04/E02；HAI21输入249更新的4mask，strict三重训+all-open复用；SWaT另有RevIN/窗口检查 | **部分完成并明确缩减**：HAI有限budget机制比较已做；完整SWaT CI/CD对应训练未做，新M6也没有full-budget全连接格。不能写两数据集全套机制均完成 |
| target-only/real/duplicated/noise × band-specific/shared/independent完整交叉 | E05全频率mask下4输入，pure-target正常控制；E10 real3/copy3×2mask；E14补zero/real×3mask | **明确缩减、最小补格待完成**：不再执行原完整网格。base29≠target-only；新3copy≠旧21copy；纯target与noise没有full-budget跨3mask结论。缩减由冗余证据、早期无稳定收益与计算集中支持，不算原网格全部履约 |
| 比较real−control的AP差及跨mask交互 | E10四格完整固定攻击评价；E14统一八格汇总合同 | **C3完成，M6待完成**。C3最大绝对AP交互0.001274、覆盖方向不一致，属于单seed阴性观察，不证等价；M6须保留real−zero与real−copy两种不同contrast |
| 匹配目标/时间/scaling/backbone/update、记录参数差 | E05/E08/E10/E12/E14；初始化、训练顺序、更新数、梯度参数与内存 | **完成已执行的匹配family；新fit待验收**。固定mask的名义参数相同不等于有效容量相同；不同family不能仅因1152更新相同就归因于一个因素 |
| GDN时间域关系基线 | E06；author结构适配、edge-wise计算/梯度/因果历史检查，normal/attack与persistence | **完成适配基线**；不是原官方benchmark精确复现；5步因果预测与2048离线重构的信息访问和预算不同 |
| CATCH soft cross-loop penalty对比原模型 | E15设计与代码；no-prior可复用锚点需重放 | **待完成**。小线性局部先验和动态分支不能代替CATCH-specific问题；13144554仅为preflight排队，尚无λ冻结或训练效果 |
| group-size-preserving错误分组与density-matched generic sparsity | E15：19节点5组，physical/full-permutation260边，generic342边；密度按normal-val、最多3 generic尝试 | **待完成**。若匹配失败，需报控制不可识别/有限结论，不能把最近一次强行叫matched；也不能因generic更差省略其他尝试 |
| 文档分组、不用attack labels、unknown pairs豁免 | E13/E15：来源页/行、19节点组与FC↔LC例外，unknown/self/padding直接loss免罚 | **设计与文档已形成，实际干预待验收**。soft locality不是完整物理因果图；豁免直接penalty不保证共享权重对unknown输出毫无影响 |
| prior strength与错误分组敏感性 | E15冻结main/10弱强度、单一完整角色shuffle | **待完成且明确有界缩减**：两强度与一个固定错误map，不是强度曲线或错误比例鲁棒性曲线。弱臂不是见结果后可晋升的替代候选 |
| tracking-error/actuator-mismatch特征+IF过程基线 | E04：15目标、+6raw命令/+6真实Z−D/+shuffle/+noise，完整正常与攻击表 | **完成独立定义的过程基线**；非所引论文配方精确复现。给定Z时D和Z−D信息等价，改善只支持表示作用；IF不生成虚构残差定位 |
| checkpoint/score候选/事件聚合固定后比较time/frequency/joint | E04/E05/E08/E10；全部候选、`.05`固定权重、各自同cal规则 | **完成已执行family**；E14待实际评价。评分改善与关系学习改善分开；P4/SI4/LOO的time-only合同不能默认为也测了3 score |
| 文档事件定义eligible targets/loops、覆盖与排除、Hit@1/3/5、Recall | E04/E05/E08/E10；52完整事件、13部分direct目标(4+9)、排除proxy和命令替代 | **targets部分检索完成；loop完整定位明确缩减**。无事件全named-target覆盖，缺完整loop/root-cause真值，不从相关响应或attention补造 |
| joint detection+retrieval含miss；seed top-k Jaccard | E08三个完整CATCH训练seed与独立推理RNG；全52/部分13逐事件表 | **参考模型完成；全variant三seed未完成且缩减**。所有13包含miss；高rank稳定不等于正确；reference或推理方差不能借给M6/LP |
| 点AP、无point-adjustment F1、event recall与normal-hour假警 | E01/E03/E04/E05/E08/E10；固定阈值完整metric/event表 | **完成已执行检测比较**；同时报告内部覆盖。SWaT与HAI episode规则和warmup不同，不能无说明汇总成同一量 |
| SWaT按duration/window分层与L/2,L,2L | E01/E02；duration audit、1024/2048，4096现场/日志 | **部分完成**：三长度已尝试，4096不是有效性能结果；未得到完整三点有效曲线。参数量随窗口改变，不能写成纯时间尺度因果实验；失败不填零分 |
| normal/detected/missed/false-alarm案例；harmful context、misleading prior、wrong rank | E04/E05的4类离线case，E06/E09/E11/E12负结果/背景偏差，完整事件与所有目标表 | **已有案例证据完成；LP新案例待结果**。选择规则与全分母保留，case不代表总体均值；最高残差目标可能有响应但不是文档直接攻击目标 |
| 报告three seeds、paired differences与SD | E01 CATCH/IF；E06 GDN/self；E08 CATCH3完整seed；动态分支3seed单列 | **部分完成并明确缩减**：不对所有失败pilot/factorial补3seed；不主张这些单seed效应稳定/显著。新有用主候选若晋升，另冻结有限配对repeat，不能只借reference SD |
| event count/runtime/peak memory、保留failed runs与tuning logs | E01/E02/E05/E08/E12/E17，各manifest/history/status、作业注册表 | **完成已有记录**；训练、推理、启动/I/O、队列等待分别解释；job分配时长不是账单；新family须继续记录，旧失败不可覆盖 |
| offline HAI replay含signals/scores/thresholds/ranks | E05 `summary/replay`正常、A202检出但rank错、A209漏报、false-alarm案例；精确time score重建与PNG/PDF/选择规则 | **完成离线科研回放**；不声称实时在线演示、因果latency或交互产品；所有事件表独立于挑选案例保存 |
| code/env/manifests/config/checkpoints/logs支持single-command rerun | E17已有bundle/table重放；E16新增source-only raw→prepare→CATCH/PCA/IF→normal score入口 | **待实际clean运行完成**。旧trained checkpoints不是新clean执行依赖；转录的固定config/元数据是显式source资产。攻击评分与synthetic不在本次clean lane内，不可据normal成功宣称所有主表端到端实测复现 |
| 跨成员独立重跑、交叉审查 | E17及本轮独立审查；CLEAN将验证隔离执行 | **技术独立重跑待完成；人工跨成员重跑尚无证据**。代理隔离目录运行不等于另一组员已经成功运行。无需为此安排四人分工，但不能改写成已履约 |
| 预期贡献：复现审计、context/prior/scoring何时帮助或失败 | E01–E13已形成信息/关系/响应/校准/检索证据；E14–E16关闭当前命名缺口 | **已有可辩护经验贡献，整体验收待完成**。没有新SOTA检测器证据；新模块首创、物理因果和普遍无效均不在证据范围 |

## 3. 本轮新工作不会替换哪些旧结论

- P4 hidden-fixed失败的是自己的预定覆盖门槛；SI4的11改善normal MSE但19条件中11失败；
  DC/AC候选误报未过门槛。这些有效负结果保留，不因新soft-loop获授权而复活。
- 原四格C3已经完成一个真正的interaction检验；M6补充此前缺少的zero与strict-independent
  比较，不把C3阴性结果称为无效，也不把旧noise/copy格改名塞入新表。
- semantic35完整审计解决“未逐项检查”的工作缺口，不把数值近似强行升级成物理认证。
  新发现不回写旧输入映射、旧loop假设或direct-target真值来提高成绩。
- 观察到context有normal预测信息、模型确实使用某分支、扰动有单位响应，分别是信息、
  功能与代数证据；它们均不能替代独立normal误报与异常内部覆盖的实用门槛。

## 4. 当前待完成验收与状态更新方式

下列状态取自本次父代理的2026-10-17调度快照；本子审查没有SSH、训练或新的队列核验。

| 工作 | 快照状态 | 转为完成所需的最小证据 |
|---|---|---|
| semantic35，13144448 | **已完成**；本地status/manifest已实读 | 已有35行ledger、36候选、normal-only全表、六raw哈希与来源；未认证项继续保留 |
| M6，13144453 | **RUNNING，gpu3-6**；3新fit，preflight已完成 | 3个成功训练manifest/曲线/完整normal与240 probe；新runtime锚点重放；冻结3checkpoint/阈值后完成全3-score攻击；六主格+两copy辅助完整contrast与限制 |
| LP preflight，13144554 | **等待依赖** | 实际finite/gradient/结构/锚点检查、numeric λ冻结；随后4必需fit及最多2额外generic尝试，density是否匹配、关系干预是否实际生效、全部normal/probe门槛与STOP或有限repeat决定 |
| CLEAN，13144565 | **等待依赖** | 新目录raw6→cache/scaler→1152更新CATCH+PCA/IF→5期normal score成功；环境/输入/输出hash；独立compare的逐项差异与`all_exact`，明确已测只限normal lane |
| 最后独立完成审查 | **待上述实测后** | 原承诺未被删除；每个正面主结论有匹配证据和必要重复；每个未做项标缩减或待完成；story/claim→table可追溯，无需再为寻找胜出模型扩大计算 |

如果新候选失败且检查证明干预有效，记录其有界负结论即可关闭该候选，不需要继续
扩大seed/λ/模型网格。若generic密度控制没有成功，必须把“未识别物理语义相对稀疏的
独立作用”保留为限制；若replay/数值检查失败，则是未完成的有效性问题，不能当科学
负结果。若出现符合事前门槛的实用收益，只做另行冻结的有限配对确认。

本地图不以“GPU任务全空”“实验很多”或“故事能改写”为完成依据。完成的目标是一个
可追溯、可证伪、有边界且有现实解释的工业研究：额外观测提供什么信息，关系约束
是否利用了这些信息，它们是否转化为可靠报警与可支持的排查线索。
