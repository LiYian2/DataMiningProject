# 条件尺度CPU pilot：独立源码审查

2026-10-18。只读审查 `experiments/reopen/scale_pilot.py`、`SCALE_PROTOCOL.md`、`scale.sbatch`，对照历史 `path_ridge.py` 与原LOO manifest。不运行数据、训练、forward或额外夹具，不SSH，不改源码/旧协议。实现者的小夹具与未来正式运行应分别记录，均不能由本静态审查替代。

**结论：没有发现阻断运行的实现问题；以下最终源码可纳入冻结并提交一次普通CPU Stage1。** 程序落实了唯一real候选、强简单控制、每臂单一pooled q99与三非校准期最坏FPR门槛。正常阶段通过仍只是进入固定680探针的资格，不是检测改进结论。

独立读取本地字节所得最终SHA256与实现者报告一致：

| 文件 | SHA256 |
|---|---|
| `scale_pilot.py` | `5a8410cb0b9148da5406a442cb999ded39b8c854c1f25450257e3c66e486edf1` |
| `scale.sbatch` | `360dc8c12c814bca052d9fadd8471bbd4768ba9b26bd6a3bbe8a9c47d772120b` |
| `SCALE_PROTOCOL.md` | `fdc2fb53cb9c1f3f541d8f7c7852164a47fc612e8289616b9f3805b10dfdfcb3` |

## 信息访问与LOO复现

| 核对项 | 源码结论 |
|---|---|
| 输入范围 | 明确21个输入资产：7个正常预处理资产、4个旧LOO资产、10个旧正常残差/分数。没有攻击、train4或atlas读取；旧manifest中的atlas哈希不被跟随。数组用`allow_pickle=False`加载，metadata解析为JSON；`scaler.pkl`只作字节哈希，不反序列化。 |
| 原始数据合同 | 原float32、50列、前29列15目标+14context；fit各196608点，共393216；两validation/两calibration各32768点，train3为124928点，五期共256000点。旧LOO的目标顺序、输入顺序、period和对应数据哈希均检查。 |
| LOO固定性 | 只加载旧`model.npz`的float64系数/截距/fit_examples，不调用fit；29×15系数自身对角精确零。历史8192行分块、float64矩阵乘法/截距/减法顺序一致。五期残差和分数要求`array_equal`，旧pooled q99也要求精确一致；失败即停止，不放宽容差。 |
| 条件输入 | `context_for`只复制第15:29列，当前目标、目标历史/窗口统计、残差、文件ID、时间戳均不进入网络。全部15单目标及all15的+7 fixture检查两神经臂尺度不变；constant由固定fit向量定义。 |
| 部署期变化 | 没有滚动残差反馈、在线优化、重新拟合scaler、支持度拒判或按当前目标修改尺度。LOO的其他目标预测可受某目标改变影响，协议没有把它称为因果隔离。 |

这里证明的是**直接数组访问排除**。14个控制量可能通过物理闭环或衍生信号间接含目标信息；真实异常也可能改变它们。固定context的数字扰动检查不认证外生性、真实异常下尺度不变或因果定位。

## 三臂配对、损失与选权重

- fit-q90仅由冻结LOO在两段fit上的绝对残差生成，固定`max(q90,1e−6)`；无validation/calibration/train3参与该向量拟合。网络训练响应为`abs(residual)/fit_q90`，不把正常目标监督响应误称泄露。
- `constant`固定该15维向量；`real/rolled`具有相同2031参数、初始state与Adam设置。`rolled`在每个fit片段、每个正常评估片段内部独立roll2048行，不跨记录或split，不丢样本。它是人工对照，可保留缓慢工况信息，不能解释成独立噪声或部署方案。
- 每臂重新启动`default_rng(2021)`；两臂初始state显式加载并验digest；每epoch顺序哈希在结束后必须相等。无dropout、BatchNorm、scheduler或训练数据驱动结构变化，实例化网络消耗不同Torch RNG不改变加载后的配对state。
- 393216/1024=384次更新/epoch，每臂完成12epoch=4608次更新。pinball τ=.9符号正确；训练按全部点/15目标平均，validation对float32元素loss作float64求和再除完整元素数。
- checkpoint只按validation1+2的平均pinball选择，严格小于才替换，故相等保留更早epoch。calibration/train3虽已载入缓存，未进入损失、选epoch或训练更新。所选、最后state和优化器保存，不能将选中epoch误报为实际总训练量。
- 正值实现是`softplus(logit).clamp_min(.05)`，与协议一致；不是加`.05`。记录float32表示的真实floor后计算floor占比，避免把浮点表示差异误判成未到下限。

原LOO曾在同一fit段拟合，因此此处训练使用其in-sample残差，不是out-of-fold估计。这不是部署目标泄露，但训练条件尺度可能偏乐观；独立calibration角色及完整正常表仍必要，不因此获得条件覆盖保证。

## 阈值、分母与晋级门槛

`thresholds`在三臂五期分数全部完成后统一构造：每臂仅取**calibration1+2拼接的一次q99**，随后同一标量用于五期，报警为严格`score > threshold`。没有逐目标报警阈值、逐期阈值或test后校准。原LOO保留自己的原始分数/阈值，仅作为外部参照。

新分数严格为`mean_j[(residual_j/scale_j)²]`，15目标分母固定。所有五期点都评分，没有接受/拒判筛选。原残差设为只读并在末尾复核数组digest；四种读出共用相同残差计算MSE/bias，MSE不变是设计不变量，不是预测改善。

`gate`正确限定`validation1, validation2, train3`：

1. real每期FPR≤2%。
2. real三期最坏FPR≤原LOO三期最坏FPR。
3. real最坏FPR相对constant和rolled各自最坏FPR分别改善至少20%；control为零时失败，不把0→0称20%改善。
4. 只有real可晋级。两种负对照成绩好不改变候选身份。

输出正常表预期 **20行**，MSE表 **300行**，尺度表 **225行**，全部5期和15目标保留。报警episode计算在每期两端补False，能够处理首点/末点报警与零报警，最大连续报警长度按1秒/点给出；不会跨文件连成事件。

资源晋级时必须同时验收 `status=COMPLETED`、完整manifest、`stage1_pass`、checks与最终哈希。`gate.json`在最后输入/源码核验之前写出，后续完整性失败会留下它并将status标FAILED；**不能仅凭一个gate.json提交下一阶段**。这是使用约束，没有必要为此增加产品化执行框架。

## 源、输出与超时

源freeze为本轮3文件、旧Ridge源码/协议、pyproject和uv.lock，共7项；输入freeze精确21项，遗漏或额外键均失败。程序前后核验所有源/输入字节，另核freeze自身digest，归档源码并记录Git HEAD、Python/NumPy/Torch/pandas、NumPy构建信息和Slurm ID。

新输出目录必须不存在；旧结果不写入、不覆盖失败目录。初始/selected/last state、优化器、训练轨迹和批序digest、fit-q90、原残差/分数、新尺度/分数、全部表、门槛、runtime与SHA清单均保存。训练/验证异常尽力保存`failed_state.pt`中的模型、优化器、梯度、RNG、阶段/arm/epoch/batch、当前输入/响应及traceback；验证阶段保存的记录/起点对应实际validation批次。旧LOO非精确重放时另外保存actual/expected残差与分数NPZ。新增异常路径不改变成功路径的训练或评分数值，不自动重试或调整参数；现场保存自身失败时仍重新抛出原异常。

实现者报告最终AST/bash和小夹具检查通过，包括首批NaN、预算异常与旧8192行/尾块重放规则；本审查核对了相应控制流，但没有独立执行这些夹具，不能将该报告写成已完成正式数据运行。

sbatch使用普通CPU `i64m512u`、4核、8G、20分钟，无GPU。脚本CUDA环境为空且张量在CPU，线程数固定4/interop1。19分钟预算在主要阶段和训练batch检查；单次数值库调用不可抢占，真正硬上限仍由Slurm负责。SIGTERM/INT/USR1尽力写失败状态；硬杀可能只留RUNNING和最后已写epoch，协议明确不能当成功。8G内存与当前小网络/数组量级相称。

## 正式运行仍须验收

本审查没有证明CPU BLAS会逐位重现历史结果，也没有证明训练能在预算内完成；正式作业中的精确重放/有限值检查和调度凭据负责这些事实。必须确认两臂各4608更新、初始与12次批序配对、五期旧残差/分数/q99精确重放、尺度排除检查、21个输入和7个源前后哈希、20/300/225表行数和每臂唯一阈值。

即使Stage1通过，仍可能通过放大尺度掩盖目标异常；Stage2持续覆盖、内部覆盖、post132、联合Hit@1与全部协调案例必须另外完成。没有必要在运行前增加模型网格、攻击评估或消耗train4；若Stage1失败，按冻结合同停止。
