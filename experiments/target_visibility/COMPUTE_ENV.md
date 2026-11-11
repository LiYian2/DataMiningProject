# 环境与原样文档验收

沿用 `../relation_closeout/env-spec.json` 的只读环境existing-local@532da155；包规格不变，不重建、不安装。Python3.12.3、torch2.7.1+cu126、NumPy2.2.6、SciPy1.18.1、sklearn1.6.1、einops0.8.1（project cache）。解释器 `/home/wrrr/files/DeeplearningPJ/.venv/bin/python`。此绝对路径是本机复用说明，不代表环境可移植安装已验证。

用户2026-11-11授权开展本探索。NVIDIA只在Codex沙箱外可访问，原样命令需require_escalated；沙箱内nvidia-smi失败不作为驱动损坏诊断，不安装驱动。2CPU threads；使用既有RTX4060 Laptop8GB，不终止其他进程。新4view路径的成本必须fixture实测。

从任意目录原样调用：

```bash
bash /home/wrrr/files/DataMiningProject/experiments/target_visibility/check_environment.sh
```

只生成fixture999/1000及新路径 `results/target_visibility/doc-witness-v2/checks.json`，末行应为`WITNESS target visibility fixtures PASSED ...`且exit0。脚本拒绝覆盖，不接触正式seed；失败时记录原错误，不自行修复/删除产物。独立新代理负责原样执行，主代理不自证文档可跑。

v1在隐藏目标的CUDA高级索引广播赋值处失败，无成功收据。v2仅将该替换改为显式target mask的torch.where；冻结前失败和旧freeze保留在evidence，科学合同未变。

先前task的doc-witness目录保留。主代理已观察GPU约1137MiB桌面占用，CUDA seeded matmul成功；这不替代本任务文档验收或fixture profile。正式状态见后续ENV_VALIDATION.md/原收据。
