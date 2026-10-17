# CATCH：目标身份与可见工况的四组对照

这是上一轮 A40 研究之后独立冻结的一轮正常数据实验。先读 `RESULTS.md`
与 `STORY_UPDATE.md`，再查 `PROTOCOL.md`、`FREEZE.json` 和 `jobs.json`。
本轮已完成。候选11改善正常预测，但未通过误报与持续覆盖门槛，停止追加训练。
`DELIVERY_PLAN.md` 记录课程交付与独立复现尚需完成的工作。

四组分别是共享目标占位符、加入显式目标身份、加入其他通道的绝对窗口统计、
同时加入两者。所预测通道的直接内容与自身统计始终被排除。四组使用同样的
初始参数、训练窗口/目标顺序和计算预算，完整组合11是预先指定的唯一晋级候选。
旧 hidden-fixed 与435参数的 LOO29 Ridge 是外部参照。

## 证据范围

- 每组从随机初始化完成12 epochs /1152 updates，按 validation1/2 MSE 选权重。
- 五个正常期、680个固定人工扰动案例全部保留。门槛使用其中600个单坐标案例；
  80个协调扰动单独报告。四个背景和一个训练种子不提供独立样本显著性。
- 每组阈值仅来自 calibration1/2 pooled q99；train3 是已观察的发展数据。
  本轮没有读取攻击数据或 train4，也不改写旧轮次的停止判决。
- 实际替换目标值、四格初始化/RNG/参数匹配、有限梯度、严格掩码和 checkpoint
  精确重放构成完整性检查。它们不证明新的模型优于简单方法或有因果定位能力。
- 新增9,216参数，名义总数386,735,936。启用分支的有效容量仍有差别；ID-off
  仍可能通过既有索引和缺失位置获得身份线索。

## 保存与重放

远端项目：`/hpc2hdd/home/aiaa3111_l02_011/dm`，通过 `ssh dm1` 后 `ssh docker`
进入用户分配的8核 A40 容器。训练脚本及输出采用不可覆盖目录；当前项目不要
重复运行已完成入口。所有重计算应使用独立目录和已批准的计算资源。

分发包保留本轮正常残差/分数、案例表、训练曲线、运行状态、源码、冻结输入的
元数据和两个外部参照。四个大型 checkpoint 留在远端，各自 SHA256 来自训练
manifest；完整训练数组沿用上一轮证据包。`BUNDLE_MANIFEST.json` 区分已分发文件
与远端权重，不能把只保存摘要称为已分发权重。

在解压目录运行 `python3 verify_bundle.py`（Python3.11+）可核对所有已分发文件的
大小/SHA256、完成状态、案例数量和停止判决。`git/dm.bundle` 和
`git/CATCH.bundle` 保存两级Git历史；例如可在新目录运行 `git clone git/dm.bundle
dm-restored`。CATCH内容另从其bundle恢复到父仓库记录的gitlink提交，普通文件复制
不能代替这一步。大权重、环境和原始数据不在Git内。

图在 `results/state_identity/summary-v1/figures/` 与 `figures-extra/`。后者完整呈现
三个正常时期的误报以及固定权重接口使用检查，避免只展示通过误报门槛的train3。
独立结果审查见 `source/experiments/state_identity/reviews/state_identity-results-audit.md`。

只重建表格不需要 GPU 或 checkpoint。将包内 `source/`、`prepared_inputs/`
和 `results/` 的内容分别拼回一个独立的项目根目录，保留路径和冻结文件原样；
把已有 `results/state_identity/summary-v1` 改名保存，然后在匹配的 Python 环境
中运行 `experiments/state_identity/analyze.py` 和 `figures.py`。分析器核对来源
哈希、四组顺序/初始化、所有案例及保存分数，不做新 forward 或阈值重选。
源码 `FREEZE.json` 中未分发的训练数组仅在训练入口校验，表格重放不会读取它们。
上述独立目录重放已验证：24个CSV、4个判决/检查/说明文件及5幅PNG逐字节相同。
`DELIVERY.md` 和 `replay-verification.json` 记录验证范围，原分发归档保持不变。

完整重训还需既有正常对齐数组、backbone配置、初始化摘要和固定探针；入口是
`pilot.py --preflight` 及 `pilot.py --arm 00/10/01/11`，逐个选择一个arm。
它不是仅从公共原始数据开始的独立复现证明。环境锁与运行 manifest 记录版本，
跨GPU逐位一致性未获验证。

本轮使用 Codex 和三个子代理辅助设计审查、文献核对、实现、实验与证据整理。
这不替代组员独立复跑、理解方法和按课程要求披露 AI 辅助。
