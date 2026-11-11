# CATCH 复现工作区

本目录管理 Python 3.13 环境、依赖锁文件、兼容补丁、数据集和 HPC 作业脚本。
当前科研进展、已完成实验和边界见 [CONTINUATION.md](experiments/CONTINUATION.md)。
官方实现保存在 `CATCH/` Git 子模块中，来源为
`https://github.com/decisionintelligence/CATCH.git`，上游提交
`3647c69be5eb56649b072596cf89098e689e20c3`。

## 从 GitHub 获取完整源码

```bash
git clone --recurse-submodules https://github.com/LiYian2/DataMiningProject.git
cd DataMiningProject
```

私有仓库需要当前 Git 客户端有访问权限。`main` 保存研究项目历史；同一仓库的
`catch-runtime` 分支保存完整 CATCH 上游历史及已固定的兼容修改，供子模块取用。
无需在 HPC 配置 GitHub 凭据；可以在本地克隆、提交和推送，再将源码或 Git bundle
传到计算账号。数据、环境、权重与大型结果另按读者指南恢复，不在 Git 中。

## 当前科研入口

截至 2026-11-11，报警时钟/预算、已知频率关系、相消、伙伴切换、GPU 确认、
符号与规模收束、目标自身可见性七组实验均已完成。完整入口和归档边界见
[已完成实验索引](experiments/RECENT_EXPERIMENTS.md)。各组源码、冻结配置、正负结果、
逐种子指标、训练曲线和校验记录均保留。最新结果见
[目标自身可见性诊断](experiments/target_visibility/RESULTS.md)。
本次只发布实验关键文件；课程报告已有版本保留，新增报告草稿留在本地。

## 此前科研记录

2026-10-31 的[配对三种子重复](experiments/repeatability/RESULTS.md)和
[固定报警后的变量排查](experiments/inspection_cases/RESULTS.md)已完成。
C3 的 TIME AP 交互在两个记录上均为两正一负；test1 内部覆盖交互有小幅一致收益，
同时保留误报负担。固定 CATCH 报警的 RMS 读出改善部分 Top1，但及时成功只有1/13，
Top5也未全面改善。所有种子、完整分母、失败与对照均已归档。

[课程报告与展示准备](reports/course/README.md)提供可编辑报告、图表、海报内容和证据入口；
这些是需成员核验与改写的辅助草稿。[成员 issue #1 的审查](docs/collaboration/ISSUE_1_REVIEW.md)
和[整体进度 issue #2](https://github.com/LiYian2/DataMiningProject/issues/2)支持后续协作，
[正文快照](docs/collaboration/PROJECT_PROGRESS_ISSUE.md)保留固定证据链接。

2026-10-28 的[报警时间、正常迁移和实际排查实验](experiments/triage/RESULTS.md)已完成。
RMS改善了部分固定LOO定位，但新正常期误报25.12%，迁移确认未过门槛；固定权重
每128秒报告使及时报警2/52→25/52，却降低AP且验证期误报超过门槛。正负结果均保留。
[主故事与后续课程交付](experiments/triage/STORY_AND_NEXT.md)说明贡献边界和报告重点。

2026-10-19 的[时序关系与定位实验](experiments/next19/RESULTS.md)已完成：
频率关系候选未通过固定门槛；固定报警后的 RMS 读出改善了受控扰动定位，GLRT
没有相对 RMS 的优势。检测漏报、事件内部覆盖不足及来源歧义仍然存在。
最新范围与状态见 continuation。
保留此前证据包和所有失败结论；下方“本轮完成”指 2026-10-17 的限定交付。

HAI 的复现入口、完整工作目录恢复方式和各项验证的实际范围见
[读者指南](experiments/completion/READER_GUIDE.md)。该入口从原始正常 CSV
重新准备数据并训练 CATCH/PCA/Isolation Forest；不依赖下文的 CATCH 数据压缩包。
计算请在已分配的 GPU 容器或普通 Slurm 计算节点中执行。

- [实验合同](experiments/completion/EXPERIMENT_CONTRACTS.md)区分不同训练损失、输入和评分支持。
- [贡献与结论](experiments/completion/NOVELTY_AND_CLAIMS.md)连接信息来源、正常适应、持续报警与部分目标检索。
- [proposal 完成图](experiments/completion/REQUIREMENTS_EVIDENCE.md)逐项保留完成、缩减和待交付事项。
- [运行记录](experiments/completion/jobs.json)与 [continuation](experiments/CONTINUATION.md)记录最新作业和下一步；以实际结果文件为准。

本轮输入/关系对照、语义审计和软回路先验已完成。软先验没有通过固定实用门槛，
不据此追加调参。正常数据 clean run、保存预测的指标重算和代表性 CATCH 原始攻击推理
均已通过；最后一项 16 个精确比较与四张 CSV 字节比较全部一致。证据包及本地恢复
验收通过，41 份包内汇总/指标逐字节重放成功，见 [最终交付](experiments/completion/DELIVERY.md)。
本轮无需更多 GPU 工作。课程报告、海报与人工重跑仍需完成；没有已验证的新 SOTA
检测器或课程评分承诺。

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
登录节点不运行训练、推理和重型数据处理。普通实验使用 Slurm 计算节点；
用户另行分配的 dm1 A40 容器可以按当前授权使用，调度方式见 continuation。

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

官方历史完整保留。已有兼容修改已提交到 CATCH 的 `dm-runtime` 分支，
提交为 `26ca0ae58905d133d53476fdd3f53172e8cdabf2`；根仓库记录该指针、
可读补丁和 `patches/catch-runtime.bundle`。该本地提交尚不在公共上游中。

GitHub 新克隆使用上面的 `--recurse-submodules` 即可。旧离线 bundle 或仍指向上游
的历史提交可继续使用以下恢复方式：

```bash
git submodule init
git clone https://github.com/decisionintelligence/CATCH.git CATCH
git -C CATCH fetch ../patches/catch-runtime.bundle refs/heads/dm-runtime
git submodule update --init --no-fetch
```

之后可运行 prepare 脚本；已应用的补丁会被识别。总仓库现已建立真实提交历史。
2026-10-17 检查确认旧 dm 和 dm1 的总仓库此前都只暂存过文件，没有 commit；
CATCH 官方历史则一直存在。诊断、备份与后续提交规范见
[GIT_WORKFLOW.md](experiments/GIT_WORKFLOW.md)。查看状态与历史：

```bash
git status
git log --oneline -5
git -C CATCH log --oneline -3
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
