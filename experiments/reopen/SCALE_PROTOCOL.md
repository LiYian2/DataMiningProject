# 冻结 LOO 的条件尺度：有界 CPU pilot

2026-10-18。运行前冻结的新候选；不改变旧 DC、SI4 或其他候选的停止结论。问题是：**在预测完全不变、全部点仍接受监测时，真实控制上下文是否比常量通道重权重和错位上下文更有效地分配正常报警预算，并保留持续异常证据？** 条件分位数/异方差校准已有先例，本实验不主张算法首次、conformal 保证或课程分数。

现有普通 LOO 的三期非校准 FPR 约 .3082%、.3235%、.3418%，已经很低。支持度审计中，train3 共同14维 context 仅 .0584% 点越过既定距离门槛，而 PCV02 的正常偏差几乎全部处于支持内。支持度不是该问题的现成解答；本候选不用拒判删点。

## 数据、预测与精确重放

- 只读 `results/relations/normal-data-2021` 的原 float32 `train1/2/3_real.npy`、列/清单/状态及 scaler 哈希。前29列为原15目标和14控制上下文。既有 scaler 不重拟合；不导入新的 End 特征。
- LOO 只加载 `results/evidence_paths/path-ridge-v1/model.npz`：29×15 float64 系数、15截距，自己的目标对角系数必须精确为0。原393216 fit 行及 manifest、数据哈希必须匹配。**不重新拟合 LOO。** 其余当前目标可能影响某目标的预测，所以这是同期目标排除预测，不是认证的物理因果隔离。
- fit 是 train1、train2 各 `[0,196608)`，共393216点。validation1/2 各 `[198656,231424)`；calibration1/2 各 `[233472,266240)`；train3 `[0,124928)`。五期共256000点，保留全部15目标。原验证、开发数据已被查看，不称新盲测。
- 原运算逐8192行把29输入转换成 float64，执行矩阵乘法与截距，再以 float64 目标减预测。必须逐元素精确重放五期旧 residuals、scores 和 pooled calibration q99；不改成整个时期或1024行 BLAS，不以 allclose 放宽失败。数组不精确时先保存 `failed_loo_replay.npz` 的实际/参考残差与分数及period，再停止。运行时 BLAS/Python/NumPy 版本写入凭据。fit residual 用相同8192行规则生成。
- 运行只读明确 allowlist 中的正常资产。**不读取 train4、任何攻击、atlas/case_specs/directions。** 旧 manifest 内含 atlas 哈希只是历史元数据，程序不跟随该路径。Stage1不加载 CATCH 权重或执行 CATCH forward。

## 唯一三臂与配对训练

记冻结残差为 `r_j=y_j−g_j(x_−j)`，`a_j=max(q90_fit(|r_j|),1e-6)`，单位为原 fit 标准化单位。三个臂共享全部残差与 fit 行：

| 臂 | 尺度 q_j | 目的 |
|---|---|---|
| constant | 固定 a_j | 控制普通通道重权重 |
| real | a_j × max(softplus(MLP(c)_j), .05) | 唯一可晋级候选 |
| rolled | 同结构，context 每片段独立循环移位2048行 | 检查实际行对齐是否提供收益 |

`c`严格只取原第15:29列，共14维；不含任一目标当前值/历史/窗口统计、残差、记录ID、时间戳或支持距离。控制器变量未获物理外生认证。循环移位分别在两个 fit 片段及每一个 validation/calibration/train3 片段内操作，不跨split、记录或边界，不丢行；它保留缓慢工况信息且使用片段的人工环绕，不能称纯噪声或可部署在线方法。

两神经臂为 CPU float32 `Linear14→32, ReLU, Linear32→32, ReLU, Linear32→15, softplus, clamp_min(.05)`，各2031参数。目标响应 `|r|/a` 从 float64 转为 float32；pinball τ=.9，所有点/目标等权。输出恢复到 float64 尺度后计算分数。固定 seed2021，相同初始 state，分别重新启动同一 NumPy default_rng(2021) 生成每epoch置换，保存12个批次顺序哈希。batch1024，每epoch384次更新，12epoch/4608更新；Adam lr=.001、默认 betas/eps、weight_decay=0，无 scheduler、早停、dropout 或参数搜索。全部epoch完成后，仅按 validation1+2 全部点/目标的平均 pinball 选最小epoch；相等时取更早epoch。单元素 pinball 为 float32，validation 求和为 float64。

`clamp_min(softplus, .05)` 是明确下限，不是 `softplus+.05`。fit-q90不足1e-6的目标仍保留且显式标记。所有15目标、全部与单独目标+7的 fixture 都必须使真实/错位尺度逐元素不变；常量尺度按构造不接受当前目标。原 LOO 的对角排除与原始预测不变是不同于“标准化报警不变”的性质，不能混称。

## Stage1：正常数据门槛

分数 `s(t)=mean_j[(r_j(t)/q_j(c_t))²]`。**每臂只在 pooled calibration1+2 上取一次 q99**，严格 `score>threshold` 报警，再应用五期。禁止逐期校准、部署期残差反馈、改变阈值分位数、删PCV02或选择错位臂。旧 LOO 使用原始分数/阈值作为额外参照，不是第四个训练臂。

只有 real 满足全部条件才允许申请下一阶段：

1. validation1、validation2、train3 各 FPR≤2%。
2. 上述三期最坏 FPR 不高于原 LOO 同三期最坏值。
3. 同一最坏 FPR 比 constant、rolled 各自同三期最坏值降低至少20%。控制值必须大于0；0→0不能记为20%改善。
4. 所有输入/源哈希及精确重放、配对初始化/批次和目标排除检查通过，预测残差和全15目标 MSE 不变。

程序输出全部五期四种分数的 FPR、报警点数、最大连续报警时长、episodes/h（原正常采样1秒/点，每期单独计连续段）；三臂×五期×15目标的尺度分布与下限占比；四种读出×五期×15目标的相同原预测 MSE/bias。MSE不变是构造及残差完整性不变量，不是提升。零报警期episode数和最大长度记0。保留完整点数，不只计算已接受点，Stage1不拒判。

`gate.json` 是资源晋级规则，不是显著性检验。若为 STOP，保留完整负结果，不改候选、预算、q90、floor、context子集或门槛求过关。单种子及已见正常时期不能证明一般稳定性。

## 预先冻结的 Stage2 合同（本脚本不实现，也不读取）

仅Stage1通过后另写/冻结独立入口，沿用原680案例与原评分函数，600单坐标、80协调分别报告，尺度和所有阈值不再拟合。若未运行，明确保持 pending 而不是假定成功。

- 坐标 step128、step512 的平均**新增完整区间覆盖率**各自不低于原LOO−.05，且不低于原CATCH+.20。
- 坐标 step512 的去除132点后的内部新增覆盖同样满足上述两个界限；事件命中不能替代它。
- 坐标 step8、ramp512、sine128 各自平均新增覆盖不低于原LOO−.10；五种形态各自平均 post132 新增报警≤.05。
- 全600坐标案例的联合 Hit@1 不低于原LOO−.05，包含漏检，保留全部15目标、4背景、正负符号及形态分层；不能通过压低某目标的正常权重而隐藏其异常。
- 80协调案例完整保留。它们没有唯一局部根因真值，不外推单目标尺度/LOO排除性质；新增覆盖仍按完整原分母报告。
- 全部Stage1+Stage2门槛通过后才考虑另两种子；只允许真实context候选晋级。任何新操作性拒判均须先单独冻结：每正常期接受≥95%、报警∨拒判≤5%，展示拒判持续长度；支持外异常不计检测成功。当前pilot没有拒判臂。

这检验有效正常报警预算是否保持异常证据，而不是证明工业故障原因、独立跨域泛化或新的SOTA。相同context对应不同正常关系时，尺度头可能只能扩大容忍区间，并同时削弱同幅异常的检测；保留该可证伪风险。

## 冻结、执行与保存

父任务在运行前生成 `experiments/reopen/SCALE_FREEZE.json`，格式为两个映射：`source_sha256: {根相对路径: SHA256}`、`input_sha256: {根相对路径: SHA256}`。可用 `python -B experiments/reopen/scale_pilot.py --list-freeze-paths` 查看**精确**路径集合；不接受遗漏或额外路径。输入集合只有7个正常预处理资产、4个LOO状态/模型/阈值资产、10个五期残差/分数。源集合为本轮三文件、旧path_ridge.py与协议、pyproject.toml和uv.lock。旧源码只作审计来源，不导入其atlas逻辑。程序运行前后核验全部文件以及freeze文件本身；复制源、freeze并记录Git HEAD及运行库版本。

从远端仓库根目录、已有 locked `.venv` 和 `logs/` 运行 `sbatch experiments/reopen/scale.sbatch`。普通CPU分区 `i64m512u`，4核、8GiB、20分钟硬上限，无GPU；内置19分钟预算在主要阶段/训练batch检查。`CUDA_VISIBLE_DEVICES`为空，所有张量显式CPU；不自行装包。正常量级预计为分钟，实际时间、峰值RSS及全部epoch时间写入结果。

输出 `results/reopen/conditional-scale-v1` 必须不存在，失败也不覆盖重试。保存初始、selected/last state及优化器、每epoch训练/验证损失和顺序哈希、所选epoch、fit-q90、五期原残差/分数、三臂尺度/分数、完整小表、阈值、gate、runtime/config和SHA清单。失败写 `status=FAILED`、当前阶段/arm/epoch/batch、traceback；训练/验证异常另存 `failed_state.pt`，含当时权重、优化器、梯度、batch输入/响应、训练行索引与RNG状态，只在失败时落盘，不自动重跑。已完成候选失败门槛则为 `status=COMPLETED, stage1_pass=false`，二者不能混淆。硬系统杀死可能留下 RUNNING 状态和最后epoch现场，须配合Slurm exit code判定，不能伪造成功。

复现不需要重拟合旧模型或读取原始攻击。原数据不复制入输出，正常预处理数组按哈希绑定。训练响应及上下文内存为数十MB，正常残差/三臂尺度为数十MB量级；输入使用mmap，低于8GiB预算。静态/小夹具检查不等于正式运行验收。
