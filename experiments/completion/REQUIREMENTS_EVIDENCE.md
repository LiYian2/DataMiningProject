# 原 proposal → 证据 → 尚缺工作

审查日期：2026-10-17。原文：
`/home/leo/Documents/year4pj/dm/dm/proposal.tex`。本表保留原文的命名承诺，不用后续
探索数量抵销未做的原实验。实验可比性与合同编号见
[EXPERIMENT_CONTRACTS.md](EXPERIMENT_CONTRACTS.md)。

**当前不能写“全部 proposal 已完成”。** 35项语义审计、最小mask补格及其攻击/汇总
已形成；clean raw→normal运行、M6和CATCH-specific soft-loop均已完成并通过独立审查。
LP主候选未过预定门槛，按合同STOP；CPU指标重放5文件byte exact。fresh raw-attack、
本轮包、41输出包内重放、本地完整性与两Git实际恢复均已通过；限定研究与技术交付
取得[最终独立验收](reviews/completion-final-acceptance.md)。P4、DC/AC、SI4和LP的STOP是各自冻结候选的科学结论，
不是整个项目完成证明；原范围缩减和人工/报告交付限制仍保留。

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
| E14 | `L/catch-completion/results/completion/mask-v1/{preflight,preflight-slurm-transfer,shared-zero,independent-zero,independent-real}/`；同前缀`{mask-attacks-v1,mask-summary-v1}/`；`P/experiments/completion/{MASK_PROTOCOL.md,MASK_EVALUATION.md,MASK_EVALUATION_FREEZE.json}` | 三新fit各1152更新；12项exact正常重放；3cell×3score=9个新候选全部评价；八格汇总含120正常/1920probe/48点指标/1248事件表行及24行all13定位，16份CSV实际行数与摘要已核对；独立科学审查PASS，见`reviews/mask-completion-results-audit.md` |
| E15 | `L/catch-completion/results/completion/loop-v1/{preflight,reference,physical,shuffled,physical-weak,generic1,family_execution.json}`、`loop-summary-v1/`；`P/experiments/completion/{LOOP_DESIGN.md,LOOP_PROTOCOL.md,LOOP_FREEZE.json,run_loop_family.py}`；[独立审查](reviews/loop-completion-results-audit.md) | preflight及四必需fit、reference均完成，source `d07f1a3`；main λ=`0.00030057065500668816`、weak=main/10；generic1首次匹配、无额外fit。五格7200 score-probe行/五正常期/260与342边密度、全部对照保留；主候选16项中8项失败，科学STOP，独立审查PASS |
| E16 | `L/catch-completion/results/reproduce/hai-normal-2021-v1/{isolation.json,artifacts/data,artifacts/run,comparison}/`；[CLEAN_RUN_VERIFICATION.json](CLEAN_RUN_VERIFICATION.json)、[凭据](receipts/13144565.json)、[独立审查](reviews/clean-run-results-audit.md)；`P/experiments/reproduce/` | raw6→新scaler/cache→固定T15 full15 R50 CATCH+PCA/IF→五期normal已完成，389s；12 epochs/1152更新后选epoch11/1056；314个唯一exact检查，独立审查PASS。共享旧环境、未覆盖attack/probe或全部主表 |
| E17 | `L/a40-evidence-paths/{README,REPRODUCE,CLAIMS_AND_EVIDENCE}.md`、`jobs-final.json`；`L/a40-state-identity/`及delivery核验；`P/experiments/completion/jobs.json` | 保存包/源哈希/成本/作业历史；精确表图重放已做，但与clean训练、跨成员独立运行不同 |
| E18 | `L/catch-completion/results/completion/attack-metric-replay-v1/{status.json,manifest.json,input_sha256.json,source_sha256.json,inputs_to_package.json,comparison.json}`及5个重算文件；`P/experiments/completion/replay_attack_metrics.py` | 13145746已COMPLETED，25s，source `dd2134a`；原24预测数组、原阈值和4个标签/元数据输入，四CSV18/468/9/18行及label audit全部byte exact。零训练/forward/阈值更新；同一实现的功能重放，不是fresh attack或独立算法实现 |

E14/E15/E16/E18均按成功manifest、必要断言和实际输出更新，未只替换状态词。
`jobs.json`不能覆盖已形成的完整终态证据；现已补记所有完成作业。fresh raw-attack、
本轮打包与包内summary/指标重放均已实际通过，见下列E19/E20。

补充证据 **E19**：`L/catch-completion/results/reproduce/hai-attack-2021-v1/`、
[RAW_ATTACK_VERIFICATION.json](RAW_ATTACK_VERIFICATION.json)和[作业凭据](receipts/13146068.json)。
13146068于14:53:29–14:53:54 CST完成，source `e276a7a`；4正常/2标签/16比较exact，
四CSV byte exact。使用fresh参考CATCH的同一权重/正常阈值，补齐一个代表性raw链。
不增加训练或阈值更新，不覆盖其他变体、PCA/IF攻击重跑、新环境或新holdout。

补充证据 **E20**：[交付说明](DELIVERY.md)、[机器凭据](DELIVERY_VERIFICATION.json)、
[portable独立审查](reviews/completion-portable-results-audit.md)及[最终审查](reviews/completion-final-acceptance.md)。
打包13146283与重放13146376均COMPLETED，73s/23s；3,010个文件核验，41个输出byte exact、
包前后不变。本地归档SHA/大小一致，两repo实际恢复、gitlink/clean状态和158项source hash
验证通过。这关闭技术交付，不证明新环境安装、跨硬件或人工成员独立重跑。

## 2. 逐项履约

| 原 proposal 的明确要求 | 证据与实际完成内容 | 状态、未完成项与解释边界 |
|---|---|---|
| 固定paper/code/data/preprocessing版本，公开差异 | E01/E02/E05/E08/E13/E17；paper v5、CATCH基准commit、HAI revision、runtime source、data hashes、锁文件 | **完成核心版本溯源**；现代Python/Torch与原作者环境不同，不能承诺跨硬件逐位训练相同；旧无root commit阶段靠snapshot/hash溯源，不捏造Git历史 |
| SWaT score与label脚本分别复现、对v5表格 | E01；各3seed、两套发布profile；发布score补尾与label阈值另表 | **完成**；匹配发布数值不是新方法成绩；常规正常q99主表不能拿来直接替代affiliation表 |
| PCA reconstruction、Isolation Forest基线 | E01/E03/E04/E05；各合同明确targets、scaler、fit与score方向 | **完成**；项目sklearn定义与论文TODS/Merlion不同，PCA确定性不伪造三seedSD |
| missing/constant通道、正常窗口/工况审计 | E02/E04/E07/E13；全86/225、重复行、拟合/迁移尺度及低变异目标 | **完成审计**；常量计数依赖fit区间与唯一值准则，早期159与后期158不能当全局矛盾或静默改数；不删除困难通道 |
| 验证手册35对应点的语义、单位、值、lag | E13；原35行完整，另1预定温度替代，−8…8s在fit选、其余期固定报告 | **审计工作完成，未全部认证**：10常量不识别affine/lag；P1_B2016别名仍未认证；DM-TIT02映射冲突保留；范围524320不猜编码。不得写“35对可互换真值” |
| HAI/End严格timestamp join、run boundaries、fit-only transform | E04/E05/E10/E13/E16；配对边界、每记录角色段和gap、cache哈希；CLEAN从六raw重算相交和393216点fit scaling | **完成已有实验及CLEAN独立重建**；三新float32数组与scaler属性均exact。共享记录的paired view不等于独立新数据集 |
| 固定T用于loss/score/localization，context变化 | E04/E05/E08/E10/E14；T15固定和50槽控制 | **完成各family内部约束**；H86→T15、full15→selected-target是不同任务合同，不能跨族称只改context |
| full/channel-independent/fully-dependent CATCH机制比较 | E04/E02；HAI21输入249更新的4mask，strict三重训+all-open复用；SWaT另有RevIN/窗口检查 | **部分完成并明确缩减**：HAI有限budget机制比较已做；完整SWaT CI/CD对应训练未做，新M6也没有full-budget全连接格。不能写两数据集全套机制均完成 |
| target-only/real/duplicated/noise × band-specific/shared/independent完整交叉 | E05全频率mask下4输入，pure-target正常控制；E10 real3/copy3×2mask；E14已完成zero/real×3mask及两copy辅助 | **原网格明确缩减，最小补格实测完成**；独立解读审查PASS。base29≠target-only；新3copy≠旧21copy；纯target与noise没有full-budget跨3mask结论。缩减由冗余证据、早期无稳定收益与计算集中支持，不算原网格全部履约 |
| 比较real−control的AP差及跨mask交互 | E10四格完整固定攻击评价；E14八格`contrasts_main.csv`7776行与copy辅助3888行，覆盖点/事件/定位/normal/probe域 | **C3/M6计算和独立解读均完成**。C3最大绝对AP交互0.001274；M6为0.003883，覆盖方向不一致；均属单seed观察，不证等价。M6 real−zero与real−copy分表，部分目标检索指标contrast为0不等于完整排名不变，表行不是独立重复 |
| 匹配目标/时间/scaling/backbone/update、记录参数差 | E05/E08/E10/E12/E14；新三fit均seed2021、386726720参数、12 epochs/1152更新，初始化与旧锚点一致 | **已执行family的合同与实测记录完成；M6科学审查PASS**。固定mask的名义参数相同不等于有效容量相同；不同family不能仅因1152更新相同就归因于一个因素 |
| GDN时间域关系基线 | E06；author结构适配、edge-wise计算/梯度/因果历史检查，normal/attack与persistence | **完成适配基线**；不是原官方benchmark精确复现；5步因果预测与2048离线重构的信息访问和预算不同 |
| CATCH soft cross-loop penalty对比原模型 | E15 observer/RNG/梯度/锚点检查完成；四必需fit各1152更新，reference重放exact，normal及480唯一probe×3score完整 | **有界比较完成，主候选STOP**。16项门槛中8项失败：128点内部新增覆盖0/15360；512点193/107520，对reference只增0.01209个百分点；post128分别7.9980%/11.8978%超5%上限。仅为温和正则负结果，不据初始梯度声称强结构已充分检验 |
| group-size-preserving错误分组与density-matched generic sparsity | E15：19节点5组，physical/full-permutation各260边，generic342边；共同physical260同边比较；generic1仅按normal-val首次匹配 | **控制完成，保留尺度限制**。generic与physical平均密度差0.0002913个百分点；预定容差0.5个百分点约为physical−reference变化0.0196944个百分点的25.4倍，实际匹配远好于容差。局部query/patch未匹配，不能将平均匹配扩写为整个关系图相同 |
| 文档分组、不用attack labels、unknown pairs豁免 | E13/E15：来源页/行、19节点组与FC↔LC例外；normal-only训练/验证、五格全部密度输出保留 | **设计、实施与审计完成**。physical共同260边期望密度相对reference仅降0.0177446个百分点；soft locality不是完整物理因果图，近0.5的温和变化不是强稀疏；unknown/self/padding直接免罚不保证共享权重对其输出无影响 |
| prior strength与错误分组敏感性 | E15冻结main与main/10、单一完整角色shuffle，四必需fit全部完成；generic2/3因首次匹配未触发 | **有界敏感性完成，原范围明确缩减**：两强度与一个固定错误map，不是强度曲线或错误比例鲁棒性曲线。weak不是见结果后可晋升候选；本轮STOP后不追加seed/强度/部分shuffle救援 |
| tracking-error/actuator-mismatch特征+IF过程基线 | E04：15目标、+6raw命令/+6真实Z−D/+shuffle/+noise，完整正常与攻击表 | **完成独立定义的过程基线**；非所引论文配方精确复现。给定Z时D和Z−D信息等价，改善只支持表示作用；IF不生成虚构残差定位 |
| checkpoint/score候选/事件聚合固定后比较time/frequency/joint | E04/E05/E08/E10/E14；全部候选、`.05`固定权重、各自同cal规则；M6新9候选先保存6残差+18score数组再读labels | **完成已执行family，含E14实际评价**。12项normal replay exact，3个模型状态前后不变；评分改善与关系学习改善分开，P4/SI4/LOO的time-only合同不扩写为3 score |
| 文档事件定义eligible targets/loops、覆盖与排除、Hit@1/3/5、Recall | E04/E05/E08/E10；52完整事件、13部分direct目标(4+9)、排除proxy和命令替代 | **targets部分检索完成；loop完整定位明确缩减**。无事件全named-target覆盖，缺完整loop/root-cause真值，不从相关响应或attention补造 |
| joint detection+retrieval含miss；seed top-k Jaccard | E08三个完整CATCH训练seed与独立推理RNG；全52/部分13逐事件表 | **参考模型完成；全variant三seed未完成且缩减**。所有13包含miss；高rank稳定不等于正确；reference或推理方差不能借给M6/LP |
| 点AP、无point-adjustment F1、event recall与normal-hour假警 | E01/E03/E04/E05/E08/E10；固定阈值完整metric/event表 | **完成已执行检测比较**；同时报告内部覆盖。SWaT与HAI episode规则和warmup不同，不能无说明汇总成同一量 |
| SWaT按duration/window分层与L/2,L,2L | E01/E02；duration audit、1024/2048，4096现场/日志 | **部分完成**：三长度已尝试，4096不是有效性能结果；未得到完整三点有效曲线。参数量随窗口改变，不能写成纯时间尺度因果实验；失败不填零分 |
| normal/detected/missed/false-alarm案例；harmful context、misleading prior、wrong rank | E04/E05的4类离线case，E06/E09/E11/E12负结果/背景偏差；E14遍历468个real−zero事件命中配对，E15全部target/background和post128对照 | **已有案例及本轮完整对照证据完成**。M6唯一命中变化A212仅新增1/128点且该格test2宏覆盖反降；LP命中100%不代表内部覆盖。选择规则与全分母保留，case不代表总体均值；最高残差目标可能有响应但不是文档直接攻击目标 |
| 报告three seeds、paired differences与SD | E01 CATCH/IF；E06 GDN/self；E08 CATCH3完整seed；动态分支3seed单列 | **部分完成并明确缩减**：不对所有失败pilot/factorial补3seed；不主张这些单seed效应稳定/显著。新有用主候选若晋升，另冻结有限配对repeat，不能只借reference SD |
| event count/runtime/peak memory、保留failed runs与tuning logs | E01/E02/E05/E08/E12/E17，各manifest/history/status、作业注册表 | **完成已有记录**；训练、推理、启动/I/O、队列等待分别解释；job分配时长不是账单；新family须继续记录，旧失败不可覆盖 |
| offline HAI replay含signals/scores/thresholds/ranks | E05 `summary/replay`正常、A202检出但rank错、A209漏报、false-alarm案例；精确time score重建与PNG/PDF/选择规则 | **完成离线科研回放**；不声称实时在线演示、因果latency或交互产品；所有事件表独立于挑选案例保存 |
| code/env/manifests/config/checkpoints/logs支持single-command rerun | E17已有bundle/table重放；E16实际raw→prepare→CATCH/PCA/IF→normal score，314项唯一exact；E18从saved predictions重算5个指标文件全部exact | **该normal anchor clean执行与指标功能重放已完成**。新拟合不依赖旧trained checkpoint；旧模型只在run成功后compare读取。固定metadata/config是显式source资产；E19已关闭代表性CATCH raw-attack链；synthetic和其他主表尚无本lane端到端保证；E20的41输出包内重放及本地Git恢复均通过；同helper重放不是独立指标实现 |
| 跨成员独立重跑、交叉审查 | E17及本轮独立审查；CLEAN从committed source导出新目录，fresh fit成功、独立代理审查PASS | **技术隔离重跑与独立审查完成；人工跨成员重跑尚无证据**。共享既有环境、未重装OS/venv；代理执行与审查不等于另一组员已经成功运行。无需安排四人分工，也不能将该承诺改写成已履约 |
| 预期贡献：复现审计、context/prior/scoring何时帮助或失败 | E01–E13信息/关系/响应/校准/检索证据；E14/E15关闭有界mask/soft-loop缺口，E16/E18强化技术可重跑性 | **现有限定下研究证据与技术交付均通过独立验收（E20）**。无需为制造赢家增加GPU探索；贡献是可追溯机制/评价审计，不是新SOTA检测器或新模块首创。物理因果、普遍无效、全proposal履约和课程分数均不由这些实验保证 |

## 3. 本轮新工作不会替换哪些旧结论

- P4 hidden-fixed失败的是自己的预定覆盖门槛；SI4的11改善normal MSE但19条件中11失败；
  DC/AC候选误报未过门槛。这些有效负结果保留，不因新soft-loop获授权而复活。
- 原四格C3已经完成一个真正的interaction检验；M6补充此前缺少的zero与strict-independent
  比较，不把C3阴性结果称为无效，也不把旧noise/copy格改名塞入新表。
- semantic35完整审计解决“未逐项检查”的工作缺口，不把数值近似强行升级成物理认证。
  新发现不回写旧输入映射、旧loop假设或direct-target真值来提高成绩。
- 观察到context有normal预测信息、模型确实使用某分支、扰动有单位响应，分别是信息、
  功能与代数证据；它们均不能替代独立normal误报与异常内部覆盖的实用门槛。

## 4. 当前验收结论与状态更新方式

下列状态由本地实际输出/哈希、独立代理审查和父代理2026-10-17的Slurm完成凭据共同支持。
M6/LP、fresh raw-attack与portable的独立审查均PASS；本地恢复与最终范围审查也通过。
最终队列无剩余作业。原文中明确缩减/人工交付项仍保留，不由本轮计算量抵销。

| 工作 | 最终状态 | 实际证据及边界 |
|---|---|---|
| semantic35，13144448 | **已完成**；本地status/manifest已实读 | 已有35行ledger、36候选、normal-only全表、六raw哈希与来源；未认证项继续保留 |
| M6 fits13144453；评价/汇总13144728 | **实测COMPLETED**；新三fit各1152更新；后一个作业54s，攻击脚本47.007s | 12项normal replay exact；3权重状态不变；16份汇总CSV行数/hash已核对。已保存120正常score/1920probe/48点指标/1248事件/24 all13表行及全部contrasts；独立科学解读审查PASS；最大绝对AP交互0.003883，覆盖方向不一致，所有部分目标contrast为0；不宣称交互稳定、等价或实用优势 |
| LP preflight13144554；family13144730 | **COMPLETED，1497s，独立审查PASS，科学STOP**；14:03:28–14:28:25 CST，source `d07f1a3` | reference及四必需fit完整；generic1首次平均密度匹配，无额外fit；全部7200 score-probe行、正常/关系/背景/目标对照及16项门槛保留，8项失败、0未评。温和实际作用与平均/局部匹配边界已定量说明，不做重复训练救援 |
| CLEAN，13144565 | **COMPLETED，389s，314/314唯一exact；独立审查PASS** | 新raw6、scaler/cache、完整1152更新与选中epoch11/1056、PCA/IF、五期normal score/阈值/完整选中tensor均有证据。`CLEAN_RUN_VERIFICATION.json`及receipt可追溯；只关闭该normal lane，不扩大为全主表或人工跨成员重跑 |
| CPU指标重放13145746 | **COMPLETED，25s，五文件byte exact**；source `dd2134a` | 原24数组/阈值及4个标签/元数据输入闭合；18/468/9/18行四CSV与label audit逐文件一致。零模型forward/训练/阈值更新；仅同一已冻结实现功能重放，不能替代fresh raw-attack |
| fresh raw-attack13146068 | **COMPLETED，25s；4normal/2label/16比较exact，四CSV byte exact** | E19代表性CATCH链实际完成，独立结果审查另存；仍使用已看prefix/相同环境，PCA/IF clean仍限正常期 |
| 本轮证据包/包内重放 | **COMPLETED，E20独立验收PASS** | 3,010清单文件核验；41输出实际byte exact，包前后未变；本地归档SHA/大小、bundled verifier及两Git恢复/158项source hash均通过。相同环境重放，不是新环境训练 |
| 最后独立完成审查 | **限定研究与技术交付PASS，见E20最终审查** | 原承诺未删除；正面主结论有匹配证据和必要重复；未做项标缩减或待完成；story/claim→table可追溯。现有限定下无需额外GPU研究探索；课程成品、人工跨成员重跑/理解仍单列，不为寻找胜出模型扩大计算 |

如果新候选失败且检查证明干预有效，记录其有界负结论即可关闭该候选，不需要继续
扩大seed/λ/模型网格。若generic密度控制没有成功，必须把“未识别物理语义相对稀疏的
独立作用”保留为限制；若replay/数值检查失败，则是未完成的有效性问题，不能当科学
负结果。若出现符合事前门槛的实用收益，只做另行冻结的有限配对确认。

本地图不以“GPU任务全空”“实验很多”或“故事能改写”为完成依据。完成的目标是一个
可追溯、可证伪、有边界且有现实解释的工业研究：额外观测提供什么信息，关系约束
是否利用了这些信息，它们是否转化为可靠报警与可支持的排查线索。
