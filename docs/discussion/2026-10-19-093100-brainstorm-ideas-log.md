# Ideas Session — 2026-10-19 09:31 Asia/Shanghai

User: 那继续探索其他有潜力的方向吧，别太局限在这个分支。结合 proposal 和已有结果，找动机明确、可能有实际改进和 novelty 的方向继续做，需要短 GPU (单次≤30min)就申请 debug 节点。需要长时间使用GPU再通知我

Assistant: 我会重新对照 proposal、评分要求和已有结果，找能带来实际改进、又有清楚对照的新方向。先做必要的文献与可行性检查；值得验证的短 GPU 实验会直接提交 debug，单次不超过 30 分钟，长任务再通知你。

Assistant: 这次继续使用 `brainstorm-ideas` 和 `hpc2` 的研究、算力流程。我会让三个已有子代理分别检查 proposal 缺口、相关文献和可实现的新方向；主线仍由我统一筛选、冻结实验并执行，避免重复旧分支。

## Phase 1 — proposal and prior evidence

Proposal read directly from /home/leo/Documents/year4pj/dm/dm/proposal.tex: frequency-dependent channel relations, context, structure and localization are independent extensions; fixed targets; normal-only fitting/calibration; missed events remain in joint localization denominators. Rubrics specify real problems, synthesis, critical evaluation and creativity; no guaranteed A+. Existing completed negative gates are preserved. Remote dm1 starts clean at b01c138, queue empty; live debug UP with A40 and 30min maximum.

Alternatives considered: temporal signed residual accumulation, sparse/dense readout, phase/time-alignment relations, and propagation-aware localization. Prior time-gap, PCA T², RMS scaling, DC/AC, state/identity, soft graph and conditional scale already cover substantial parts of the first two; do not retune them. Target-excluding LOO's fixed residual transfer gives an explicit localization model but has prior art. Frequency-specific linear predictors are circular time-domain filters, not evidence that a representation is universally superior.

Assistant: 目前有两个比继续改图先验更值得检验的问题：

- **关系异常**：如果每个传感器的数值分布和功率谱都正常，只是彼此错时，频率相关建模能否提供额外检测能力？
- **定位可靠性**：最大的残差可能出现在被牵连的变量上。能否利用已知的残差传播关系，更准确地找出最初被改变的变量？

前者直接对应 proposal 的频率关系主线，后者对应定位与解释。我会先用小型、可解析的模型和强对照验证，再决定哪些值得上 GPU。

Primary sources opened by parent: CATCH arXiv v5 https://arxiv.org/html/2410.12261v5 (20 Jun2026); authors' reported fine-grained frequency/channel mechanism motivates an independently controlled phase/timing question. MSCRED https://arxiv.org/abs/1811.08055 establishes correlation-matrix reconstruction prior art. The PMC LOVO article redirected to a browser check; independent literature agent retrieved the author institution PDF https://inldigitallibrary.inl.gov/sites/STI/STI/Sort_65397.pdf and is documenting RBC/GLRT overlap. No firstness claim from unavailable abstracts.

## Phase 2 — two bounded, independent pilots

Phase/timing: complete-window circular shifts preserve every shifted column's empirical values and Fourier magnitudes; simultaneous shift of all29 channels is a negative control. Compare global-scaled target-excluding frequency-specific complex Ridge with real-only, shared real/complex coefficients, the frozen time LOO and diagonal power profiles. Do not use phase randomization as a marginal-distribution certificate. Whole-window threshold has a new explicit normal contract; no reuse of old pointwise q99 as if matched. Circular wrap and noncausal window access remain limitations.

Localization: fixed LOO29 detector/threshold/alarm, one predesignated whitened residual-signature matcher, raw/RMS/plain matched/full inverse controls. Old680cases are development, not a fresh test. Full inverse can be equivalent to context-only prediction and amplify normal bias; signature overlap limits identifiable sources. Preserve all misses and context-fault ambiguity. The related LOVO/RBC literature limits algorithmic novelty; the opportunity is a controlled applied improvement and new reliability evidence.

Assistant: 文献和代码审查提示了两个重要边界：频谱关系检测、按残差传播做定位，都已有相关方法，不能直接声称算法首创。我们的重点会放在它们何时有效、何时失效，以及是否带来实际收益。

审查还发现共享复数频谱对照在 DC/Nyquist 频点的拟合目标与评分不一致；我正在修正，并加入移位接缝前后的对照，避免把构造伪影误当成改进。

Independent synthetic review verified the corrected shared-complex real block normal equations against explicit real time-domain design matrices (coefficient discrepancy about2.66e-15). The source now explicitly makes FFT endpoint predictions real and records paired clean/corrupt seam and away score changes. Gate comparisons use integer count boundaries. No real arrays or models were executed during these local checks.

Assistant: 第一项 CPU 实验已提交 debug（13200110），源码和协议已提交到 Git：`3117b71`。它会完整比较 512 个移位案例，包括“所有通道一起移动”的正常对照，以及恒定信号导致的零变化案例。

定位实验也已准备好，最后核对通过后就会提交；随后会用同一组案例检查固定权重的 CATCH，GPU 作业上限为 10 分钟。

Assistant: 时间关系的线性模型实验已完成，但没有通过晋级条件：频率复数模型的新报警率为 **12.7%**，低于原 LOO 的 **22.5%**；在正常 train3 上，窗口误报率仍达 **37.7%**。暂时不值得扩大训练或换参数继续试。

固定 CATCH 的同案例诊断会继续，它回答的是另一个问题：已有模型能否识别这种“单通道数值和功率谱不变、相对时序改变”的异常。定位实验 13200120 也已提交。

Assistant: 定位方向出现了实质收益：在不改检测分数、阈值和报警的前提下，联合“检测到且首位定位正确”从 **83.5% 提高到 96.8%**。不过，简单的残差尺度标准化也达到同样结果，暂时没有证据说明复杂的传播匹配更好。

我会冻结一轮新的弱偏移、卡死、丢值和双变量压力测试，检验这个收益是否稳健。GPU 诊断已在 **38 秒**完成：CATCH 对480个单通道移位均未新增报警，却对部分整体移位报警；循环接缝仍是重要解释限制，不能直接推成真实时钟故障结论。

Assistant: 定位结果还有一个值得保留的解释：在理想线性协方差条件下，传播方向匹配可以化简为残差尺度标准化；我们实际使用的正则化版本并不严格等价。这说明简单基线打平复杂方法并不偶然，也提醒我们不能把所有收益归给“建模传播”。

新的压力测试将专门检查弱故障、多变量故障及context失真，继续区分“推荐了哪个变量”和“找到了物理原因”。这部分只需短 CPU 作业，暂时不需要长 GPU 资源。

Independent results audit verified all163 manifest products across the first three experiments (221,715,307 bytes) and matching source/inputs. Localization main gain is concentrated:76/80 additional successes arise from FCV02Z/TIT02, with all16 original missed events onPCV02. This limits broad uniform-improvement claims. Current fixed readout and threshold remain unchanged for832 prospective development stress cases; no new holdout claim.

Assistant: 三个已完成实验的完整文件、分母和重放结果已经通过独立复核。定位收益主要集中在少数原来容易排错的变量，所以我不会把平均提升写成“所有故障都更好”。新压力测试固定了832例，并同时统计内部覆盖率、背景已有报警和真正新增的报警点，避免只用事件命中率讲故事。

Assistant: 新的832例压力测试已完成，定位收益在更弱偏移、卡死和置零场景中仍然存在：600个单目标案例的联合首位定位从 **2.0% 提升到20.3%**，RMS与GLRT再次打平；120个双变量案例中，RMS同时找对两者的联合成功率 **30.8%**，高于GLRT的21.7%。

同时，固定检测器只命中24.7%的单目标事件，平均内部覆盖率只有6.9%。因此这是一项有证据的归因改进，检测灵敏度仍是主要瓶颈。我正在把这种收益、简单基线优势和context歧义一起整理进完整研究故事，并核对最终包与Git备份。

Assistant: 最后复核还发现，新测试中部分收益集中在某个正常背景，因此目前应称为“开发数据上的压力测试收益”，不能直接声称跨工况泛化。已有证据足以把简单的尺度归因保留为实用基线，也足以说明复杂GLRT暂时不值得追加训练。

本轮四个作业都已结束，GPU作业实际占用了38秒；我正在完成证据归档、报告图和可恢复的Git备份。

## Final checkpoint — bounded exploration complete

Four actual jobs completed: phase CPU13200110(8s), localization13200120(7s), fixed-CATCH13200229(38s A40), new localization stress13200345(6s CPU). All complete denominators, old exact checks and final data/source hashes passed; independent reviewers accepted all196 output products across four packages. Phase remains STOP. GLRT passes both declared localization gates, while simpleRMS matches single-target success and wins11 additional paired cases. Weak-event detection/coverage remains inadequate, and target-only retrieval does not identify context origins. Keep these scope limits and all negative results. No long GPU allocation is required for this completed round; no train4 or attack labels were accessed.

Results, exportable figures, source/protocol/receipt/evidence ledgers and the explanatory matched-geometry derivation are in experiments/next19. The final Git bundle verification is a companion outside tracked source to avoid a self-referential commit hash. Next scientific priority, if separately frozen, is independent normal-period confirmation and attribution with a fault-candidate set that includes context; neither is claimed completed here.
