# Ideas Session — 2026-10-28

## User request

那你觉得目前这个故事和novelty够支撑A+吗？接下来最值得补哪些实验，才能把检测、定位和实际意义这条线讲得更完整？有明确价值的就继续推进。
然后你看看能不能通过本地的git或者是登录了的git推送到remote, 我懒得在课程临时hpc账号设置git.
https://github.com/LiYian2/DataMiningProject.git

## Initial response and confirmed context

我先核对 proposal、评分标准和最新证据，判断哪些补充实验最能加强“检测—定位—实际意义”这条线，再推进有明确价值的部分。我也会检查本机 GitHub 登录状态和仓库内容，尝试从本地推送完整 Git 历史，省去 HPC 账号上的配置。

我的初步判断是：现有工作已经有冲击 A+ 的研究深度，优势在于把复现异常追到了机制和数据层面；但还需要把这些证据收束成一条主线，尤其补强“报警后到底能帮助排查什么”。我会按研究构思、HPC 和 GitHub 技能里的相关流程推进，优先补独立确认和端到端评价。

评分标准里没有单列“算法创新”分数，更看重公平实验、证据解释、完整流程和答辩理解。现在最值得补的是两件事：定位收益在不用真实事件边界时是否还成立，以及检测、持续覆盖、正确定位在真实攻击中能否同时成立。这比继续加一个模型模块更能补齐故事。

本机 GitHub 已登录，你给的仓库是空的私有仓库，当前账号有写入权限。我会保留主仓库和 CATCH 的历史，并验证从 GitHub 新克隆后能取到所需的 CATCH 修改。

## Literature check

Garg et al., An Evaluation of Anomaly Detection and Diagnosis in Multivariate Time Series, https://arxiv.org/abs/2109.11428 : independent model/scoring evaluations are established prior art; useful diagnosis cannot be claimed simply from detection accuracy.
Unsupervised Process Anomaly Detection and Identification Using the Leave-One-Variable-Out Approach, Sensors25(7):2098, https://www.mdpi.com/1424-8220/25/7/2098 : LOVO and reconstruction-based contributions address error smearing. Search results and the INL author copy support this boundary; the publisher open returned429. No firstness claim for exclusion, normalization or residual-geometry attribution.

## Approved work made concrete

补充实验会固定模型、阈值和扰动设置，重点检查三个缺口：用报警时刻之前的固定长度残差做定位；在52个真实事件中报告检测与覆盖，并仅对有直接目标标注的13个事件评价定位；最后用此前未读过的正常记录train4检查误报和已固定的定位方法。所有结果都会保留，train4不用于重新校准。

GitHub首次推送已成功，正在做实际递归克隆验证。

追加实验的方案和代码已提交；针对时间范围、漏报计入分母、误报合并和数值精度的小型检查已通过。关键区别是：新的定位排名在每个时刻只看此前64个样本，不借用真实事件结束时间；CATCH本身仍按离线窗口重构，不能因此声称支持在线报警。

GitHub递归克隆也已验证通过，主项目历史和24个CATCH提交都能完整取回。

CPU作业已提交，正在核对旧结果并评估新的报警时定位指标；train4的文件来源和哈希已校验，数值只会在冻结协议的作业里首次读取。

这轮最有价值的答案不一定是指标上涨：如果原来的定位收益依赖知道完整事件范围，我们就需要收窄结论；如果在首次报警和新正常背景下仍有效，它才更接近可用的排查方法。

Source/protocol commits:49ac162 publication;abb44b9 protocol;11f045c implementation;16946a9 input/source freeze. CPU13378220 submitted after an empty-queue check. Train4 LFS pin and evaluation rules are in experiments/triage/PROTOCOL.md. Historical STOP decisions remain unchanged.

## Execution and interpretation checkpoint

CPU计算完成了，但在写入最后的确认记录时，我的代码没有把NumPy布尔值转成JSON支持的类型，导致作业退出。旧结果的865项精确检查已通过。我会保留失败目录，只修正序列化类型，在新目录重跑并比较结果；模型、阈值、指标和确认条件都不改。

CPU重跑已完成，先前保存的结果全部逐字节一致。固定权重的A40对照也已提交，硬上限10分钟，不做训练。我正在把结果整理成三层：是否报警、异常期间覆盖多少、报警时能否把排查方向指对，并单列每小时误报次数。

出现了一个重要的边界：不用完整事件范围后，RMS定位仍有收益；但冻结的LOO检测器在新正常记录上的点误报率达到25.1%，因此没有通过部署可靠性的确认条件。我们可以保留“排查方向更准”的结论，却不能据此说检测器已经可靠。我会把这段误报对应的正常偏移查清楚，作为实际意义和局限的一部分。

Actual CPU13378232 completed18s,892checks,30products locally verified. GPU13378239 completed72s,oneA40,no training,all allocation released. Train4 normal pointFPR:CATCH1.0462%,LOO25.1175%. LOO fit-RMS first-alarm jointHit1 on600new single perturbations:69/600 vs raw19/600; candidate fails its normal-FPR guard. Existing13partially annotated real attacks:LOO fit-RMS7/13 first-alarm top1 vs raw5/13; CATCH all3seeds0/13 atfirstalarm. These are exploratory real-attack summaries. The previous known-event readout cannot substitute for first-alarm support. Full tables preserve calibration-RMS and GLRT controls.

## Final research checkpoint

Availability inspection found that the offline2048 replay backdates scores to
points inside a window whose full input is not yet available. Only2/52 observed
attacks receive a score before their end under that configuration. This is a
configuration-specific timing bound, not proof that CATCH inherently cannot be
used online. A single fixed128-report historical-window screen was therefore
frozen before execution, with unchanged weights and normal-only calibration.

Normal-drift diagnosis13378334 completed12s. PCV02 contributes90.94% of LOO
false-alarm residual energy. Its last two normal blocks move from earlier means
near11.67–11.69% to12.26–12.27%, while prediction remains near11.8%. Earlier and
later signed biases cancel in the global mean, so the full-record average hides
the long local false alarms. All15 targets and eight blocks are retained; no
target deletion, recentering or threshold rescue was performed.

每128秒输出一次的对照也完成了，用时97秒。在统一暖机范围、保留全部52个事件的口径下，事件结束前可获得的报警从2/52提升到25/52；但一段正常验证期的误报率为2.62%，超过预先规定的2%，首次报警Top‑1也只有1/13。

这个结果值得保留：输出时钟确实改善了及时性，但没有同时解决误报和定位。该方案未通过完整门槛，我不会再通过调整节奏或阈值来把它“调过关”。

Screen13378472 executed5686forwards in97s, source746bdf2, with both prediction
records saved before reading labels. AP falls on both development attack files.
The previously untouched train4 is explicitly development for this later screen.
All93 manifest products across the four successful packages were downloaded and
SHA256 checked; the CPU-v1 failure remains intact. Source files were frozen and
committed before each job. The final scheduler snapshot has no queued jobs.

关键补充实验都已结束，已经把检测、定位、误报和输出时机之间的关系补齐了。现在我在整理可复核的结论，并完成GitHub的最终提交与克隆验证；不再追加没有明确问题的新实验。

Decision: enough controlled empirical/mechanistic depth to aim at Excellent
rubric bands, without a grade guarantee or algorithm-firstness claim. The useful
next deliverables are a coherent6–10-page report, poster, diagnostic case figure,
and human rerun/Q&A preparation. Preserve reduced proposal scope and all failed
gates; do not label a detector reliable simply because a rank or timely-hit count
improves. Final GitHub publication receipts live outside the repository to avoid
self-referential commit assertions. No further compute is required in this round.
