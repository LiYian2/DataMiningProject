# 本轮研究与技术交付

2026-10-17。本轮语义审计、关系/输入对照、软回路先验及复现检查均已取得实际结果。
科学结论允许收束，无需为寻找正结果继续占用 A40。最终独立审查见
[完成审查](reviews/completion-final-acceptance.md)和
[可移植重放审查](reviews/completion-portable-results-audit.md)；原承诺逐项状态见
[proposal 证据地图](REQUIREMENTS_EVIDENCE.md)。

## 可以讲清楚的研究故事

**工业系统增加观测、学到跨变量关系、改善正常预测，并不自动带来可靠的异常证据。**
项目用 SWaT 复现和数值诊断建立可信起点，再用 HAI/HAIEnd 检验信息来源、模型使用、
正常工况误报、异常持续覆盖和报警后的检索线索。每一环有不同的证据和评价边界。

- **信息来源有价值，也有语义不确定性。** 35 项对应关系均已审计；局部预测收益主要
  来自特定温度量，不能由“维度更多”解释。10 对常量不能识别映射/lag，温度映射冲突
  保留。数值相关性没有被包装成传感器身份或完整物理认证。
- **模型使用信息与实际报警收益要分别检验。** 最小六格 mask/input 实验及两项 copy
  对照已补齐。real3 的收益小且方向不一致；全部关系方式的正常平均 MSE 略升。
  简单 LOO 对照与 CATCH 各有优势：较高点 AP 不保证更高事件覆盖，CATCH 的正常水平
  适应也有价值。稳定排名不认证直接攻击目标，更不认证完整根因。
- **直接改进尝试给出了有界的失败证据。** 软回路先验有错误分组、平均密度匹配和
  第二强度对照，主候选 16 条门槛通过 8 条、失败 8 条。physical/TIME 的 128 点数字 probe 新增
  内部覆盖为零；512 点为 0.1795%，对 reference 只增 0.01209 个百分点。实际关系概率变化温和，
  因而只支持该冻结设置的 STOP，不能推论所有物理先验无效。失败的 P4、DC/AC、SI4
  同样保留；不换标签、阈值或强度救回候选。

这是一项有机制对照和实际运维含义的实证研究，贡献在可复核的条件、取舍与反例。
没有形成已验证的新 SOTA 检测器，也不声称模块首创。完整数值、文献边界和图表入口见
[贡献与结论](NOVELTY_AND_CLAIMS.md)、[mask 结果](MASK_FINDINGS.md)、
[先验结果](LOOP_FINDINGS.md)和[语义结果](SEMANTIC_FINDINGS.md)。

## 实际完成的计算与验收

| 验收 | 实际证据 | 范围 |
|---|---|---|
| 从 raw 正常数据重新拟合 | Slurm 13144565，389 秒，314 项唯一检查全部 exact | 六原始 CSV → 新对齐/scaler → 完整 CATCH/PCA/IF → 五正常期评分；CATCH 共 1152 更新 |
| fresh CATCH 原始攻击推理 | 13146068，25 秒；4 正常重放、2 标签 hash、16 比较 exact；四表 byte exact | 使用上述 fresh 权重和固定正常阈值；两个已看 test prefix，全 52 事件/13 部分直接目标保留漏检 |
| 保存预测重算指标 | 13145746，25 秒，5 文件 byte exact | M6 三新格的 24 个数组 → AP/事件/检索；不训练、不推理 |
| 完整证据包 | 13146283，73 秒，3,010 个清单文件/763,665,574 bytes 核验 | 两个完整 Git bundles；不含原始数据、环境和 14 个神经权重文件 |
| 从包内代码重放 | 13146376，23 秒，41 个唯一输出 byte exact，包前后未变 | 16 个 mask 汇总、20 个 loop 汇总和 5 个指标文件；同一锁定环境 |
| 本地交付 | 归档 SHA/大小一致；bundled verifier 通过；实际恢复两仓库，158 项 source hash 一致 | dm 包内 HEAD 有 30 个可达提交，CATCH 有 24 个；gitlink 正确、工作区干净 |

逐项技术凭据为 [DELIVERY_VERIFICATION.json](DELIVERY_VERIFICATION.json)、
[正常重跑](CLEAN_RUN_VERIFICATION.json)、[攻击重跑](RAW_ATTACK_VERIFICATION.json)和
[作业记录](jobs.json)。CPU 汇总、保存预测重算、fresh fit 是三种不同的验证，不能互相替代。
reader 命令与数据下载说明见 [READER_GUIDE.md](READER_GUIDE.md)。

## 归档、版本与恢复

- 本地归档：`/home/leo/Documents/Codex/2026-10-11/wo/outputs/catch-completion/catch-completion.tar.gz`。
- 远端归档：`dm1:~/dm/results/completion-package-v1/catch-completion.tar.gz`。
- 大小：573,865,063 bytes；SHA256：`6bc61b0fcff2b0eabfa7505ffe53926be943bfa4088be284e9e3b6eb01d77826`。
- 包内根仓库：`f3d1d73f4fdc90cbc297687a7826028b9e4a1d14`；CATCH：`26ca0ae58905d133d53476fdd3f53172e8cdabf2`。
- 清单 SHA256：`02300130a139aa0f83e97a371f50bfe3b06d009da8c731980946266c55fd00b6`。

包是在最终验收前冻结的历史快照，里面 README/continuation 的部分“待验收”表述
已由后续成功凭据关闭。**不要改写包内文件**。本页、最终审查和交付凭据作为包外伴随
记录另行提交 Git。早期结果保留在各自 evidence-paths/state-identity 等包，不伪称本包
包含整个项目的全部大数组和权重。大权重仍在 dm1；本包记录其完整性元数据。

## 仍须诚实保留的边界

M6/LP 是单训练 seed；原 proposal 的全输入网格、全部变体三 seed、SWaT 全机制与有效
4096 窗口曲线没有全部完成。LP 没有晋升到真实攻击评价；不能写成真实攻击全面失败。
test1/test2 已看，train3 已用于开发，train4 未使用；13 个直接目标标签不是完整根因真值。
test2 分钟级标签沿用原行序，不能独立认证分钟内对齐。

fresh raw 攻击链仅覆盖代表性 CATCH；PCA/IF 的 fresh 验证限正常期。
现有环境中的技术隔离重跑不等于新环境安装、跨硬件一致或另一组员亲自成功重跑。
原始数据和部分权重/准备数组被有意排除，所有历史表不能仅凭此包一条命令从 raw 重训。

课程报告（正文 6–10 页）、海报、Q&A、组员运行与理解、贡献和 AIGC 披露仍需完成。
下一步应把这些证据压缩成主文、关键图表和答辩解释；不以更多 GPU 网格替代写作与理解，
也不承诺课程分数。容器可以释放；本轮没有剩余必要训练、推理或探索作业。
