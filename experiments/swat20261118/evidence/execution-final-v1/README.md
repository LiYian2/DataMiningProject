# SWaT 两模块执行总账与资源验收

已完成。冻结 `execution.py` 直接在 A40 容器运行，绑定 calibration v2 最终包及独立审计、bridge summary 及独立审计四份真实成功收据，未通过 tsp 自我排队。完成收据 SHA256 为 `e1f1f989ecd997ed108503eff232b260b6a1a1d39c5013c4879855c0001fc128`。本目录只保存元数据和小证据；未加载科学结果数组或复制模型权重。

独立验收重新核对提交、wrapper、原始 signed tsp E-Level、全部小原件 SHA，并用区间合并及起点计数重新计算占用与并发。共 63 个 tsp 提交：62 个真实执行 wrapper（52 COMPLETED、10 FAILED）及 1 个未启动取消（CANCELLED_BEFORE_START）。15 个最终新 fit（calibration 6、bridge 9）全部成功；bridge 的 3 个既有参考身份未再次计入训练成本。三份完整队列快照均无运行或排队任务；保留历史 finished 行 CPU/GPU0/GPU1 为 94/388/412。

| 资源 | 累加 worker-hours | 非空区间并集（小时） | 最大并发 wrapper |
|---|---:|---:|---:|
| GPU0 | 76.773926 | 36.674126 | 3 |
| GPU1 | 78.188185 | 38.811704 | 3 |
| CPU 队列 | 0.141168 | 0.141171 | 1 |

两卡合计 154.962111 GPU worker-hours；按卡合计的活动设备区间为 75.485830 device-hours。前者包括共卡任务重叠，不能称为独占 GPU 小时；后者也不是利用率积分。wrapper 均限制 2 threads，CPU 队列时间不等于实际 CPU core-hours。统计包含失败、退役、烟测和审计 wrapper，排队时间、旧参考训练、控制器驻留与无关项目不计入。直接总账收尾本身也没有另造 tsp wrapper。

10 个 FAILED 原样保留：2 个被替代的 bridge v1、3 个 score released 数值失败、2 个 label v1 recorder 错误及 3 个终止的 stable v1；合计 21.316599 worker-hours 已计入上表。唯一未启动取消是 GPU1 task391，认证 administrative receipt 证明无 wrapper、无执行区间、账本计入运行时间为 0。原始 `-15` 与兼容的 `%256=241` 均保留，未把信号退出写成成功。

资源采样覆盖 2026-11-18T12:42:52.371277+00:00 至 2026-11-20T03:55:45.317113+00:00，共 1,567 条、3,200,150 字节。目标间隔 90 秒，实际中位数 90.152120 秒、最大 90.452057 秒；没有 >180 秒的长间隔或 observation_error。末样本距最后 CPU 审计 wrapper 结束 38.017791 秒，末端未覆盖 GPU wrapper 时间 0.000000 秒。采样器在总账完成后自行退出，锁已释放且无匹配进程；finalizer 也成功终止。

| 设备级抽样值 | GPU0 | GPU1 |
|---|---:|---:|
| memory.used 最大值（MiB） | 44,354 | 39,506 |
| GPU utilization 非加权样本均值 | 94.929% | 97.401% |

以上是整张设备的抽样值，包含其他任务，不能解释为本模块独占显存、连续峰值或吞吐提升。此采样器没有连续 CPU/cgroup 内存/throttle 记录，也不据离散功率样本推算总能耗。

12 个 calibration/evaluation 短工位均与各自两条长 bridge fit 完整重叠，身份、实际终态及至少 10,240 MiB 准入条件已核对；各次准入后恢复 2 slots。bridge 后续两次第三推断工位另保存 [原始准入记录](bridge-evaluation-admission.json)，包含 12,448 MiB GPU 和 168,480 MiB 主机余量门槛。无队列配置在本次收尾中被改变。

Slurm debug A40 job14017927 单独计 50 allocated GPU 秒、100 allocated CPU 秒，不能重复加三条 main/batch/extern 会计行，也未混入容器 worker-hours。两 profile 的本 PID 测量、驱动差异与条件见 [原验收](../inference-memory-debug-v1/README.md) 和 [本地原会计副本](references/slurm-accounting.psv)。

- [逐任务表](execution-jobs.csv)、[完成收据](execution-complete.json)、[独立复算](VERIFICATION.json)、[小检查结果](acceptance-checks.json)。
- 完整队列：[CPU](execution-queue-cpu.txt)、[GPU0](execution-queue-gpu0.txt)、[GPU1](execution-queue-gpu1.txt)。
- [153 个小原件清单](MANIFEST.json) 记录原始路径、大小和 SHA；所有字节已逐项核验。
- [保留文件位置与完整 SHA](retained-remote-files.json)：原始资源 JSONL 和账本恢复快照均留在共享盘，未放入 Git。
- [直接收尾命令及状态](finalization/command.json)、[收尾事件](finalization/events.jsonl)。

原资源 JSONL SHA256：`573cde4611d95b701d81cf683613bdd2540bac78e83e587bfe42f8efabb803f3`。账本恢复快照 SHA256：`580e03dc5ccb081036b96dfd916f0529659df38987c6b0c6119ae0f70569337c`。该快照为执行元数据，不是神经模型 checkpoint。

复核可将共享盘 JSONL 取到临时目录，运行 `python3 -B verify_execution.py --archive . --resource-log /path/to/resource-samples.jsonl`；`--self-test` 仅使用小解析夹具。科学包和原审计的完整性仍由已绑定的原生收据承担，此处未重复扫描权重或结果数组。
