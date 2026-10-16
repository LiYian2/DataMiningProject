> Latest continuation: paired context and GDN evidence now live in ../relations/RESULTS.md. This file retains the earlier bounded round. All10 paired-context jobs and the limited normal-only seed confirmation are complete; check context/jobs.json before new work.

# 当前状态 · 2026-10-16

**本轮物理特征、训练掩码、真实攻击和评分对照已完成。整个proposal仍未完成，没有独立验证的新优胜检测器。**

- 物理跟踪特征IF、原指令/打乱配对/噪声控制及六阀门时滞审计完成；没有稳定检测增益。
- 训练了4种名义掩码，诊断有限负值屏蔽后，又匹配训练3种严格掩码；每组249次更新。
  名义单位矩阵在被屏蔽边上仍分配24.38%注意力；严格排除为0。不同掩码性能仍接近。
- 全部52个攻击事件完成映射，13个部分覆盖的直接目标事件可用于检索评估。
  七个CATCH的时间评分Hit@1均0/13，PCA为6/13；分数和排名精确回放一致。
- 8模型×3种固定评分完成。PCA联合评分AP从0.448/0.287升为0.496/0.311；
  CATCH纯频域test2 AP升高同时事件命中15/38降至8/38，正常误报增加。
- 没有待完成的已提交作业；失败及全部候选保留。正常train4未使用；新test1/test2结果均探索性。
- 下一阶段先核实End上下文语义、扩大正常训练覆盖，再做真实/复制/噪声上下文的匹配训练；
  GDN、软结构先验、跨种子定位稳定性与最终离线回放/报告/海报仍未完成。

[本轮完整分析](MASK_AND_ATTACK_RESULTS.md) · [物理特征与时滞](TRACKING_RESULTS.md) ·
[proposal逐项清单](PROPOSAL_COVERAGE.md) · [作业及失败记录](jobs.json)

![评分与事件覆盖](figures/scoring_tradeoffs.png)
