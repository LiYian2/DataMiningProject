# A40 原生推断显存短测：已核验

Slurm **14017927** 在 `gpu3-9` 使用一张 NVIDIA A40、2 CPU、32G主存，两个 profile 分进程串行完成。主作业、batch、extern 均为 **COMPLETED / 0:0**；分配用时50秒。原生输出与远端 SHA 一致，stderr为空。未复制权重、scaler、RNG张量或任何SWaT数组。

| profile | 实际批大小 × L × C | 本进程 allocated 峰值 MiB | reserved 峰值 MiB | 本PID NVML样本最大 MiB | 原余量公式入口 MiB | 再加驱动余量后的入口 MiB |
|---|---|---:|---:|---:|---:|---:|
| score / stable | 32、15、27 × 2048 × 51 | 4352.44 | 5216 | 5538 | 8970.5 | 9995 |
| label / released | 64、56、39 × 192 × 51 | 3510.43 | 5246 | 5568 | 9008 | 10032 |

两份收据确认：原生 `detect_score`/loader未改，eval模式、无梯度、无optimizer、无allocator cap；FREQ计算在两profile都实际执行，score的权重仍为0。三个批次覆盖满批、正常校准尾批和测试尺寸尾批；两个调用全部使用synthetic值，未读真实测试数据。两种尾形状同进程保留缓存，可以比正式两阶段分进程占用更多reserved显存。

主指标来自当前进程的PyTorch allocator峰值；NVML只保留本PID样本，后者不是连续采样的绝对峰值。设备总占用/其他进程内存没有充当本进程指标。`verify_evidence.py` 独立重算所有高水位与余量，并检查原件/source SHA、synthetic smoke输入描述符、配置、真实批形状和Slurm终态。

debug与正式容器同为A40，Python3.13.16、NumPy2.5.4、Torch2.13.0+cu126、CUDA12.6、cuDNN91002、2线程一致；驱动分别是 **575.57.08 / 570.195.03**。已冻结公式为 `max(reserved峰值, 本PID NVML样本最大) + max(25%, 1GiB) + 2GiB共载缓冲`。因驱动有差异，本次建议另留1GiB，随后统一向上取整到 **10,240 MiB 当前空闲显存** 作为每profile的操作准入门槛。这额外1GiB是明确的保守调度余量，不是实测隔离出的驱动影响。

准入条件：实际启动前重新检查空闲显存，保持正式模型/批大小/精度/源代码不变，每卡最多一个额外短推断；如长fit验证或checkpoint阶段带来增长，再等待或增加余量。06:28 UTC只读容器快照为空闲15,764/15,512 MiB，但历史快照不能替代启动时检查。三批短测不保证所有未来峰值；GPU当时利用率已达99–100%，不能从内存余量推论吞吐提升。六模型和全部正常阈值门槛保持不变，正式tsp准入由root负责。

Slurm分配应单列 **50 GPU秒、100 allocated CPU秒**；实际TotalCPU为43.955秒。native receipt窗口和带同步观察器的推断秒数已保留，均不能代替整个allocation用时。本次直调无job.py wrapper，不会自动进入原tsp wrapper总账。

复核：

```bash
python3 experiments/swat20261118/evidence/inference-memory-debug-v1/verify_evidence.py \
  --archive experiments/swat20261118/evidence/inference-memory-debug-v1 --repo .
```
