# SWaT 每种子原始小证据

2026-10-31 为回应 [issue #1](https://github.com/LiYian2/DataMiningProject/issues/1)
补入 Git。文件此前已在本机 `outputs/swat/`，没有丢失，也没有为本次整理重新训练。
36 个原始文件共 62,233 bytes 均逐字节复制；来源、SHA256、大小和核查结果见
[MANIFEST.json](MANIFEST.json)。本目录没有数据集、检查点或大规模逐点数组。

| 入口 | 内容与使用边界 |
|---|---|
| [published_protocol.csv](published_protocol.csv) | 官方 score/label 两套发布协议，各 2021/2022/2023 三种子；保留补零尾部与 label anomaly ratio |
| [per_seed.csv](per_seed.csv) | 共同操作性评价：10 个 run，统一正常校准规则，无 point adjustment |
| [summary.csv](summary.csv) | 上表的均值、样本标准差及 run 数；多行 CSV 表头属于原文件格式 |
| [completion.json](completion.json) | 10 个 run 的完成状态 |
| `full/<model>-<seed>/metrics.json` | 每次运行的完整标量指标；其中 `published` 与共同评价字段分开 |
| `full/<model>-<seed>/metadata.json` | 数据 SHA、Python/PyTorch 等环境、上游脚本 SHA、配置、作业和资源记录 |
| `full/<model>-<seed>/events.csv` | 每次运行全部 35 个连续标签段，包含漏检和内部覆盖 |
| [event_duration_audit.csv](event_duration_audit.csv) | 标签段时长与窗口尺度诊断 |
| [long_event_diagnostic.json](long_event_diagnostic.json) | 最长事件的事后诊断；移除该事件的数字不能代替主 benchmark |

本次核对 180 个 `per_seed` 字段、21 个发布协议字段与逐次 `metrics.json` 一致，
72 个 `summary` 统计值与每种子表一致，10 份事件表均为 35 行。这里验证保存证据的
一致性，没有重跑模型，也没有声称对历史原始逐点分数重新计算全部指标。

## 发布协议与共同评价要分表

发布协议三种子均值 ± 样本 SD（从原表计算，0–1 尺度）：

| 协议 / 指标 | seed 2021 | seed 2022 | seed 2023 | 三种子均值 ± SD |
|---|---:|---:|---:|---:|
| CATCH score / ROC-AUC | 0.345570 | 0.347998 | 0.346410 | 0.346660 ± 0.001233 |
| CATCH label / affiliation F1 | 0.756331 | 0.730474 | 0.727128 | 0.737978 ± 0.015982 |

此前 `0.75633` 接近论文 `0.755` 的叙述指 **seed 2021**，不能当成三种子平均结果。
论文数值及版本来自当时冻结的 `metadata.json` / [protocol.json](../protocol.json)，
本次没有重新检索论文版本。现代运行环境与作者原环境不同。

共同评价中的 CATCH-score ROC-AUC 均值为 **0.344326 ± 0.001237**，与发布协议的
**0.346660 ± 0.001233** 属于不同尾部处理/行支持，不应混用。共同 AP 为
CATCH-score **0.158265 ± 0.004200**、IF **0.733402 ± 0.005287**，PCA **0.717431**。
PCA 的正常点误报率同时达到 **71.4505%**；AP 高不能自动称为更可用的报警器。
逐次阈值、误报与事件覆盖仍应一起报告。

CATCH score、CATCH label、IF 的种子均是 **2021/2022/2023**；PCA 为 full-SVD 的
一次确定性拟合 **2021**，不制造 PCA 的跨种子 SD。它们与 HAI 参考的
2021/3021/4021 是不同实验。三个种子反映同一数据下训练/随机算法变化，不是三个
独立工厂或数据抽样置信区间。sklearn PCA/IF 是独立指定的简单对照，并非论文所用
TODS / Merlion wrapper 的精确复现。
