# Stage A 执行补充：按用户要求使用debug A40

2026-10-18，用户在资源询问中明确回复“申请debug节点任务”。此指示替代原
`GRAPH_PROTOCOL.md` 中等待容器的执行地点要求；原科学协议、实现及哈希不修改。

实际在dm1读取Slurm配置：debug为UP，MaxTime=30分钟，GPU节点gpu3-9具有
8张类型为a40的GPU；提交前用户队列为空。当前申请仅1张A40、4核、32GiB内存。
使用新入口 `sbatch experiments/reopen/graph_debug.sbatch`。

原 `graph_run.sh` 继续拥有新建输出目录、285秒内部中断、290秒TERM/300秒KILL
及失败现场逻辑。Slurm总上限6分钟为进程启动/只读凭据及终止清理留出空间，
不增加科学前向数量或300秒计算预算。运行前后仍核验原66份源码和20份输入。
原输出 `results/reopen/graph-stage-a-v1` 必须不存在，不覆盖任何旧尝试。

运行时仍须确认A40、原Torch版本、全部旧正常残差/分数的精确重放；硬件或重放
失败就保存现场并停止，不因换队列放宽容差。358次固定权重前向、256案例、
1024条目标响应、四个period/stream门槛全部保持原合同。

调度入口另保存 `results/reopen/graph-debug-allocation-JOBID.json`，记录Slurm分区、
节点、核数、GPU分配、根Git提交及原freeze与新增launcher的SHA。
新增入口和本补充必须先提交，再调度；结果及回执随后另提交。
本次申请不自动预订后续训练；通过只表示可以另审查/冻结匹配训练对照。
