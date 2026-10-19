# 固定 CATCH 相位诊断：独立源码审查

审查日期：2026-10-19。结论：**未发现阻断执行的实质源码错误；可以进入前置冻结与有界运行。** 这是静态结论，不是实际数值重放通过。未 SSH、未读真实数据数组、未执行模型或训练；只读源码、历史小型 JSON 和源码归档，做 AST / `bash -n` 检查。

## 审查绑定

| 文件 | SHA256 |
| --- | --- |
| `phase_catch.py` | `f758295649ab40cfee2df0bb65468fc9bc39fe96b4ca815df1b8455abeaeb7f2` |
| `PHASE_CATCH_PROTOCOL.md` | `4b1085e456a949e98988456fd14f9c58b130ce68492f03e2cc78be2c765f37e5` |
| `phase_catch.sbatch` | `5584d447605d7e2ba19820ede1184f0945b1507e2b3c100044a065f925568601` |
| 复用的 `phase_pilot.py` | `01acb3660053563459d2f43db41856db7731917ab099853b49747e6ff1b1795e` |
| 复用的 `PHASE_PROTOCOL.md` | `2e82066857e25ee67b410359bb3829b5137ba5c4b8b15767497bfd8b6d312384` |

读取了 `context_factorial.py`、`reference.py`、relations 的 `common.py/train_catch.py`，以及 context 的 `trained_mask.py/trained_mask_model.py/strict_mask_screen.py/scoring_ablation.py` 和归档 CATCH 模型/attention。五个实际推理、mask 与评分 helper 的当前字节与 `inference-rng-v1/source` 归档相同。历史 reference 小 manifest 确认 checkpoint `95b178…a8f7d`、初始状态 `8813e8…3c589`、参数 386726720、完整训练 1152 updates、选中 epoch 11、torch `2.13.0+cu126`；未把选中状态说成最后一步状态。

本次检查时 `PHASE_CATCH_FREEZE.json` 尚未出现。故尚不能签署具体来源清单或全部输入 hash 已齐备；父任务应在 CPU 产物完整之后生成并核对清单，再提交。源码会拒绝缺少实际导入 helper、输入集合不一致、hash 改动或 checkpoint 不符，结束时再核验。

## 核对结果

- **分母和次数。** 四个正常段各 16 个完整 2048 窗，train3 为 61 窗，共 125 次。固定八窗 × 四个位移 ×（15 单目标 + 1 全29通道）给 512 cases，含 480 targeted 和 32 common；总计 637 forwards，不重算 clean probes。三种评分产生 1536 行，`(case_id, scoring)` 唯一。完整目标秩保留，common 的目标秩和 joint 指标为 null。
- **输入和正常锚。** 复用固定 float32 缓存前29列；构造实际模型输入时额外21列明确置零，而不是误用缓存里的额外实测通道。目标仍为前15列。先要求五个残差数组及十五个历史 point-score 数组 `array_equal`，任何不符落 actual/expected 并失败。旧 helper 把 float32 残差暂转 float64 后再存 float32，新代码直接存 float32；数值等价，最终仍由实际 exact 检查把关。
- **初始化、RNG 和严格 attention。** 用原 `initial_model(config,'frequency')`，核初始 digest，严格加载固定 checkpoint。每次调用使用原公式 `2021+record*100000+absolute_start//2048`，batch size=1，eval/inference mode。512 个 changed 与对应 clean 的 CPU/CUDA 前后 RNG digest 必须同时相等。Gumbel 硬 mask 可以随输入变化；代码保留其 hash、shape、非对角密度和 change fraction，没有把同 RNG 误写成同图。三个 softmax 之前沿用严格禁止边 hook，三个 attention 输出逐次核禁止边质量恰为零；自环必须为1。
- **评分含义。** 沿用 `energies` 的 float64 时间平方残差；频率项来自残差的 256宽、32步长 patch FFT 幅值及几何覆盖次数，不是全窗功率或学习到的 mask。joint 固定为 time + .05 frequency。新窗口统计先对每个目标沿时间均值，再在15目标均值，CPU/GPU顺序一致。三项分别用 pooled cal1+cal2 的32个窗口 q95 和严格 `>`；不会从 probe 标签或排名择优选择阈值/评分。
- **扰动和 seam。** 直接复用 CPU specifications/intervene/certificate，保留全512案例，包括低激励/零剂量；逐列 multiset exact 和 Fourier magnitude 相对误差证书均保留。seam 已改为 `(t-shift+64)%2048<128`，精确128点；changed 与 clean 使用同一掩码算 seam/away 差值。common 的残差额外与 rolled-clean 比较，score 不变性仅测量，不作为 CATCH 必须满足的断言。
- **无拟合与现场。** 没有 optimizer、backward、权重更新或任何真实 attack/train4 读取。权重/注册 buffer 的 state digest 和全部 requires_grad flags 前后相同，梯度均为空；RevIN 每次推理更新的暂存均值方差不属于“冻结训练参数”的承诺。每个 forward 前原子保存输入、RNG 和 checkpoint 身份；异常保存最后现场及已产生的表。新目录拒绝覆盖，Python 540s、shell TERM 560s/KILL 580s、Slurm 600s 有界，无自动续跑。
- **来源闭环。** 新清单绑定原正常缓存/metadata、reference checkpoint/config/thresholds/20数组、CPU status/manifest 及全部 CPU manifest outputs；另通过 CPU 原 freeze 核 CPU 来源和旧输入。导入项目源码、全 CATCH baseline 子树、六个 phase 文件、pyproject/uv.lock 纳入新 source map并归档。执行前后 hash 校验，出现晚导入且未冻结的项目源码也会失败。

## 运行结果应如何解释

1. `COMPLETED` 只证明这套诊断和完整性检查完成。CATCH 无新 promotion gate，CPU candidate 即使 STOP 也不因此复活。
2. 新窗口 q95 与历史逐点 q99 使用不同单位和工作点，不可直接比较报警率；16窗验证段的 FPR 每个报警跳6.25个百分点，32 calibration 窗不构成条件校准或独立样本保证。三个分数全报，time 是预声明主分数。
3. 输入的整窗功率保持，不保证局部 patch 统计、相位关系或 CATCH 输出不变；圆周 seam 是人工边界。seam 能量占比不能单独证明新增边界效应，更不是物理因果或真实网络延迟攻击证据。
4. 这里的 CATCH 保留当前目标输入和 RevIN，CPU线性预测器排除当前目标；双方容量、训练目标也不同。可比较固定模型的行为，不能把差异单独归因为频率建模架构。只有一个训练 seed；推理 RNG 配对不能充当多种子验证。train3 已是 development，非未见测试。

无需为本次静态审查追加新模型、阈值或参数。实际验收仍必须逐项确认20 exact、637次/512案例/1536行、全部数值有限、严格禁止边、配对 RNG、状态和来源 hash，并保留失败记录。
