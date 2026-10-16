# CATCH 复现工作区

本目录管理 Python 3.13 环境、依赖锁文件、兼容补丁、数据集和 HPC 作业脚本。
官方实现保存在 `CATCH/` Git 子模块中：
`https://github.com/decisionintelligence/CATCH.git`，上游提交
`3647c69be5eb56649b072596cf89098e689e20c3`。

## 环境

- Python **3.13.16**，由 uv 管理；`requires-python = ">=3.13,<3.14"`。
- PyTorch **2.13.0+cu126**，从 PyTorch 官方 CUDA 12.6 wheel 源安装。
- NumPy 2、Pandas 2、现代 SciPy、scikit-learn、Ray 和 Dash。
- 具体版本以 `uv.lock` 为准；原始 `CATCH/requirements.txt` 保留上游内容，
  请使用根目录 `pyproject.toml`，不要用上游旧依赖文件覆盖环境。
- `baselines` extra 将原始依赖中的 Darts 升级到现代版本，并安装 LightGBM。
  Reformer 是核心依赖，因为上游包的导入链也会加载它。

```bash
cd ~/dm
uv sync --frozen --extra baselines
uv run --frozen --extra baselines python scripts/prepare_catch.py
source .venv/bin/activate
```

PyTorch wheel 自带 CUDA 用户态依赖，无需加载系统 CUDA module。
登录节点没有 GPU，训练、推理和重型数据处理应使用 Slurm 计算节点。

## 数据

下载包：`dataset/CATCH_dataset.zip`。
解压布局：`dataset/anomaly_detect/data/*.csv` 及上游提供的元数据文件。
`CATCH/dataset -> ../dataset` 让官方入口直接使用同一份数据。
数据、虚拟环境、日志和实验结果已加入 `.gitignore`。

## 兼容补丁与 Git

`patches/numpy2.patch` 将 CATCH 和几个内置基线的 `np.Inf` 改为 `np.inf`，
兼容 NumPy 2，保留数值和模型算法。
`patches/slurm-gpu.patch` 让顺序评估后端将 `--gpus 0` 解释为 Slurm 分配中的
第一个 GPU，避免上游入口覆盖调度器的设备编号。
`scripts/prepare_catch.py` 可重复运行，应用补丁、检查/解压数据并建立软链接。

官方子模块保留原始历史，兼容修改保留在其工作树中；根仓库记录补丁。
重新克隆总仓库后，先 `git submodule update --init`，再运行 prepare 脚本。
当前只初始化并暂存总仓库；未设置作者身份或创建提交。查看修改：

```bash
git status
git -C CATCH diff
git diff --cached
```

## GPU 冒烟验证

```bash
cd ~/dm
mkdir -p logs
/opt/slurm/bin/sbatch scripts/smoke.sbatch
```

读取真实 MSL 数据，使用缩小模型训练一个 epoch，检查 score 和 label 推理、
输出长度及所有分数是否为有限值。日志写入 `logs/smoke-<jobid>.out/.err`，
通过后结果写入 `logs/smoke-result.json`。这项验证不代表论文指标已复现。

## 正式实验

从根目录提交作业，脚本激活同一个 uv 环境，并调用官方实验脚本与其原始超参数：

```bash
cd ~/dm
/opt/slurm/bin/sbatch scripts/run_catch.sbatch MSL detect_label
/opt/slurm/bin/sbatch scripts/run_catch.sbatch MSL detect_score
# 其他数据集使用上游存在的 <数据集>_script/CATCH.sh，例如 PSM、SMAP。
```

默认 A800 共享队列，单卡、8 CPU、32 GB 内存、4 小时。
可在提交时覆盖分区和时间，如 `sbatch -p i64m1tga40u --time=08:00:00 ...`。
结果位于上游使用的 `CATCH/result/`，作业日志位于 `logs/`。
现代环境会改变库实现、随机数和浮点计算行为；正式复现应记录数据集、种子、
超参数、依赖版本及指标，与论文结果逐项比较。

## 验证范围

2026-10-11 验证通过：Python 3.13.16、PyTorch 2.13.0+cu126，NVIDIA A40，
驱动 575.57.08，debug 作业 `12969697`。
MSL 全数据读取尺寸为 132046 × 56（包含标签）；取 1280 行训练、256 行推理。
一个 epoch、31 个 batch 正常完成，score/label 输出长度及有限值检查通过，
全部 15 个 label 指标和官方 CLI 加载检查通过。
`uv lock --check` 和 `uv pip check` 均通过。
完整日志见 `logs/smoke-12969697.out/.err`，机器可读结果见 `logs/smoke-result.json`。

目标是 CATCH 模型及官方评估入口在现代环境中可运行。
旧 TODS 第三方框架不在此迁移验证范围，所有基线的论文结果也尚未验证。
不要执行上游安装 TODS 的旧脚本来替换当前锁定环境。

官方参考：[PyTorch 安装矩阵](https://pytorch.org/get-started/previous-versions/)、
[uv 与 PyTorch](https://docs.astral.sh/uv/guides/integration/pytorch/)。

## SWaT reproduction

See [the SWaT protocol and commands](experiments/swat/README.md) for separate official CATCH score/label runs and the frozen-validation comparison with PCA reconstruction and Isolation Forest. Job IDs are in `experiments/swat/jobs.json`; outputs are in `results/swat/`.
