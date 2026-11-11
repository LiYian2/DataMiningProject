# 已知关系任务：目标自身可见性

本轮授权、单因素合同、门槛和18fit上限见[PROTOCOL](PROTOCOL.md)。旧实验保持冻结。
使用[本机环境说明](COMPUTE_ENV.md)进行fixture验收，正式/重放需要同一环境及CUDA。

在项目根目录使用全新输出路径，不覆盖已有run：

```bash
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
export PYTHONPATH="$PWD/.cache/extension-a-deps"
VISIBILITY_PY=/home/wrrr/files/DeeplearningPJ/.venv/bin/python
"$VISIBILITY_PY" experiments/target_visibility/run.py --profile --out results/target_visibility/profile-v1
"$VISIBILITY_PY" experiments/target_visibility/run.py --out results/target_visibility/formal-v1
"$VISIBILITY_PY" experiments/target_visibility/audit.py --run results/target_visibility/formal-v1 --out results/target_visibility/audit-v1
"$VISIBILITY_PY" experiments/target_visibility/analyze.py --run results/target_visibility/formal-v1 --audit results/target_visibility/audit-v1/audit.json
```

上述run会重新训练，audit只重放checkpoint推断、经典拟合及指标。正式任务只有一次18fit矩阵；旧seed重跑属于复现，不是新确认。CLI不启动SSH/HPC/通知，也不安装环境。

报告主score为全部4通道joint；pair01是预设secondary，不能看到结果后切换主指标。两臂共同改变目标归一化合同，只有visible-fixed与hidden-fixed之间是单因素；原生own-statistics仅做fixture桥接，非第三训练组。

所有检查、原始失败、成本、完整指标和scientific STOP将保留。完整权重/score NPZ在忽略的results目录，小CSV/JSON与图另归档。新阶段plan存refine-logs/target-visibility，避免修改被旧closeout freeze引用的顶层EXPERIMENT_PLAN.md。
