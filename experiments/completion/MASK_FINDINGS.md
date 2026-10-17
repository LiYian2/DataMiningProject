# 六格关系／输入对照：已完成结果

2026-10-17。冻结设计见 `MASK_PROTOCOL.md`，评分冻结见
`MASK_EVALUATION.md`。三次新拟合完成于 Slurm 13144453，攻击评分与汇总
13144728 完成，54 秒、退出码 0:0。原五个锚点保留，无覆盖或重新挑选。

## 回答了什么

在相同 R50、T15 全目标重构损失、初始化和更新预算下，加入固定三个 End
字段相对零填充的效果，是否依赖 frequency/shared/strict-independent mask？
结果补齐了这一有界比较。三个 mask 下的检测变化都小，方向并不一致；没有
出现足以支持晋升为改进检测器的统一优势。这是一个种子的描述性结果，不能
推出输入或 mask 等价、真实效应为零，或频率关系一般无用。

六主格均保留原 29 个输入；zero 额外 21 槽全零，real 加入固定 3 个 End
字段、另 18 槽全零。因此 zero 不是纯 target-only。frequency/shared 的两个
copy3 格作为独立辅助控制，real−copy 不与 real−zero 混为同一效应。

## 检测变化有多大

下面是 TIME 主展示中的 **real−zero**。AP 为原始 0–1 尺度的差值；覆盖变化
为百分点。每个模型／评分使用自身正常 calibration 的 q99，规则相同，数值
阈值并不强制相同。完整三种评分和两个 copy 控制均在保存表中。

| Mask | test1 ΔAP | test2 ΔAP | test1 Δ事件宏平均内部覆盖（pp） | test2 Δ覆盖（pp） |
|---|---:|---:|---:|---:|
| frequency | +0.003582 | +0.001369 | +0.1698 | −0.1277 |
| shared | +0.001431 | −0.000077 | −0.1184 | +0.0894 |
| independent | −0.000301 | +0.000683 | −0.2625 | +0.0662 |

三种评分、两条记录、三对 mask 的最大绝对 AP 差中之差为 **0.003883**
（test1/TIME，frequency 的 real−zero 减去 independent 的 real−zero）。
旧 real−copy 对照仍单独报告；不能借普通参考模型的三种子 SD 给这些交互
建立置信区间。全部正常期、240 个旧数字扰动、全 52 个事件和所有部分定位
指标保留，没有按攻击 AP 选择候选或再调阈值。

一个完整遍历得到的例子特别直观：3 masks × 3 scores × 52 events 的
real／zero 配对中，唯一事件命中翻转为 frequency/TIME/test2 的 **A212**。
它长 128 行，real 报警覆盖为 1/128（0.78125%），zero 为 0；copy3 同样
只命中 1 行。frequency-real 的 test2 事件宏覆盖反而由 30.0955% 降至
29.9678%。因此新增一次“命中”并不能证明额外真实信息带来了持续检测收益。
该事件不在 13 个部分目标可评价事件内；84 行 first-hit offset 来自离线、
含未来样本的窗口，不能称在线检测延迟。

mask 本身也有指标取舍：zero 条件下，independent 的 test1 TIME AP
0.363671 高于 frequency 的 0.342481，但事件宏覆盖 47.5381% 低于
48.5320%，命中从 14/14 变为 13/14。test2 也没有统一支配关系。
这些观察不构成基于已见攻击选择 independent 为赢家的理由。

## 正常预测、扰动与检索

train3 全 15 目标平均 MSE 的 zero→real 为：frequency
0.016746→0.016914，shared 0.018107→0.018301，independent
0.019266→0.019344。早期简单 Ridge 中局部目标的额外信息价值，不能直接
等同于这个神经网络、共同尺度和全目标目标函数下的收益。

每格 240 个中央 128 点数字阶跃均被命中，但新增内部报警覆盖仅约
19.4–22.5%。这组旧 probe 的 `new_alarm_coverage` 使用完整注入区间；
不要把它叫作新 soft-loop 实验两端各裁 32 点后的 `interior_new_coverage`。
这些依赖同一模型和背景的数字扰动不等同于独立物理攻击样本。
每格 96 个阀门 probe 中，30 个使数值越过 0–100 的物理范围；这些案例
保留在完整分母中，不能作为可实际实施攻击的证据。

所有 real−zero 部分目标检索差值均为零，包括逐个 eligible event、分记录
及合并 13 事件的 Hit/Recall/联合指标；漏检仍进入分母。TIME 联合命中
top1 为 1/13。这个结论只覆盖相应 top-k 指标，不表示完整 15 目标排序逐项
相同，也不表示已认证根因解释。13/52 事件只有部分直接目标覆盖。
实际上，468 个 real／zero 配对中有 226 个完整排序改变，eligible 子集
117 个配对中有 57 个改变；top-k 指标不变不代表模型解释逐项不变。

## 有效性与停止边界

- 所有八格均完整训练 12 epoch／1,152 updates，使用正常验证 MSE 选中
  epoch11。它们位于预算后端，不能证明已充分收敛。
- 相同 386,726,720 个实例参数；初始探针中 frequency/shared 有梯度参数
  369,948,992，independent 为 369,923,392。相同名义参数量不等于相同
  有效容量。
- strict-independent 在指定固定权重／窗口上替换额外输入后目标输出精确
  不变。共享权重与保留的全 token 辅助损失仍可产生训练层面影响，因而
  independent-real／zero 的小差异不违反该 forward 隔离检查。
- 新评分完成 12 项精确正常重放；6 残差数组和 18 评分数组全部在读标签前
  保存。两个攻击前缀此前均已看过，本次是探索性补齐，不是新 holdout。
- 不追加三种子或扩大输入网格。现有结果支持报告有界比较及指标取舍，
  不支持稳定 superiority／equivalence 主张。原 proposal 的纯目标／noise
  全交叉和 SWaT 完整机制对应仍明确缩减。

证据入口：`results/completion/mask-summary-v1/` 的 `metrics.csv`、
`contrasts_main.csv`、`contrasts_copy_auxiliary.csv`、
`events_and_localization.csv`、`localization_all13.csv`、
`normal_mse.csv`、`partial_shift_all240.csv`、`training_assets.csv`，以及
`results/completion/mask-attacks-v1/{manifest,replay,prediction_status}.json`。
这些表保留全部格和分母；本说明没有替代原始表。独立审查见
`reviews/mask-completion-results-audit.md`。
