# Stage A保存预测：全目标响应诊断

2026-10-18。Stage A已经COMPLETED且科学STOP：本次不是新候选或补救门槛。
只回答“opposite-group响应小是否伴随其它目标同样弱响应”，不设置新晋级条件，
不拟合、不模型前向、不GPU，不据结果继续graph训练。

唯一数据源为 `results/reopen/graph-stage-a-v1` 保存产物。读取256个corrupt与32个
clean NPZ中的 `prediction` 成员（float32、2048×15），不读取其input成员；使用保存
的calibration_denominator.npz、cases.csv、target_responses.csv和graph_certificate.json。
不打开原normal-data特征、权重、train3/train4或任何攻击数据。输入哈希校验会读取
Stage A全部已保存产物的字节，但不跟随其input/source清单打开外部原始文件。

按原certificate为每条命令划分15个目标，互斥且穷尽：

- same_group：该命令真实组的4目标。
- opposite_group：另一个六节点组的4目标，与原1024条响应相同。
- other_known：PC的3目标加CC的1目标，共4。
- unknown：原未分组目标3个；“unknown”表示手册映射未知，不表示无物理联系。

全部256×15=3840条都保存，零响应也不删。差值保持原float算术：corrupt预测转float64，
减clean float32预测；对每列分别平方、mean、sqrt，不改为可能改变归约顺序的跨列
运算。分别计算全2048点、前768、内部512、后768点RMS，各自除以同一个已冻结的
目标正常calibration RMSE。分母不重估、不加epsilon、不按命令或结果重标定。

在任何描述性结论之前，按(case_id,target_index)对齐原1024条opposite-group行，
逐字段精确重放RMS、ratio、pre/inside/post RMS及全部原metadata，使用round-trip
CSV读取及check_exact，不用allclose。字段相同与CSV字节相同分别记录；失败保存
实际/参考表并停止。保存源cases的其它剂量/范围/RNG信息于3840行全表。

完整输出period×stream×command×sign×group×segment分层，以及目标、背景分层和
全组汇总；报告案例数/目标案例数、RMS及归一化RMS的均值、中位数和最大值等。
组有4/4/4/3个目标，比较带分母的均值，不能将总能量直接作为组间效应大小。
保留全部15目标、2period、2stream、4命令、两符号、8背景；不挑最大方向作新gate。
同一训练权重及重叠背景不是独立重复；遥测数字扰动与工程分组不是物理因果证明。

父代理生成 `experiments/reopen/GRAPH_RESPONSE_FREEZE.json`：source_sha256恰为本协议、
graph_response_audit.py和graph_response.sbatch；input_sha256为Stage A status/manifest及
其manifest列出的**全部输出**。可用 `--list-freeze-paths` 获取精确清单。开始/结束
同时核验本轮冻结哈希和Stage A的旧输出哈希，原STOP必须不变；前置提交由父代理负责。

从远端仓库根目录提交 `sbatch experiments/reopen/graph_response.sbatch`。debug CPU4核、
8GiB、3分钟，无GPU；150秒内部信号截止。新目录 `results/reopen/graph-response-audit-v1`
拒绝覆盖，异常保存FAILED/phase/case与已完成行，不自动续跑。预计仅数秒至数十秒，
以实际日志为准；Slurm强杀仍须检查exit code，不凭部分文件宣称完成。

产物：3840行全表、1024行精确replay、四份完整分层表、checks、原gate副本、描述性
RESULTS.md、manifest和源快照。manifest明确model_forward=0、new_gate=null及原STOP。
现有Stage A、旧失败族和冻结包均不改写。
