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
