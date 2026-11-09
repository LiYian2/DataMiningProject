# 本机计算环境记录

既有环境的登记与复用，不重建、不升级。用户已经授权本机GPU；不使用远程服务、
外部通知或云资源。声明式规格见 `env-spec.json`；spec hash 在下面按规范填写。
本文件同时是run-experiment技能的provider ledger，替代默认未提交的.aris路径。

## 文档执行验收

从任意目录原样执行下面一条命令：

```bash
bash /home/wrrr/files/DataMiningProject/experiments/relation_closeout/check_environment.sh
```

预期exit0，末行包含 `WITNESS closeout fixtures PASSED` 和RTX4060设备名；生成
`/home/wrrr/files/DataMiningProject/results/relation_closeout/doc-witness-v1/checks.json`，
其中status=PASSED、formal_data_used=false。检查仅用fixture999，禁止生成正式数据。
该输出路径须事先不存在，脚本不会覆盖；不应为了验收删除已有结果或擅改命令。

Codex沙箱看不到NVIDIA设备，执行这一条已授权命令时需要 `require_escalated`。
这不是驱动安装问题，不修改系统驱动或其他项目环境。若出现失败，报告原始失败，
不要即兴修复或启动正式训练。环境验收在独立新代理中按原样调用，主代理不能
自行把“能import”当成已通过此验收。

环境是只读的 `/home/wrrr/files/DeeplearningPJ/.venv/bin/python`，Python3.12.3、
torch2.7.1+cu126、NumPy2.2.6、SciPy1.18.1、sklearn1.6.1，einops0.8.1来自项目.cache。
本轮无需下载权重或安装依赖。CPU两线程，GPU一张RTX4060 Laptop8GB。
桌面占用约0.9GB，不能按“总占用必须小于500MB”误判为没有可用GPU；本轮沿用已有
小模型显存证据，并为较大配置做独立fixture检查/测速，不结束其他进程。

验证完成状态在 `ENV_VALIDATION.md` 与原始收据记录；本文件是调用说明，不自称验收
已经完成。不得在结果未知时标记ready。

### env: existing-local@532da155

how: adopt existing read-only venv; no installs or rebuild

tier: {cpus: 2, gpus: 1, gpu_memory_gib: 8}

validated: pending kernel witness and fresh agent-follows-doc; see ENV_VALIDATION.md

gotcha: use authorized execution outside the filesystem sandbox for CUDA device access
