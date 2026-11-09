# Extension A：最终有界诊断

先读[结果](RESULTS.md)，科学问题与18次拟合上限见[冻结协议](PROTOCOL.md)，
原计划见[EXPERIMENT_PLAN.md](../../refine-logs/EXPERIMENT_PLAN.md)。本目录保留正、负、
混合方向在两个固定规模上的全部结果，不是新算法搜索，也不自动启动后续实验。

## 环境与调用

沿用既有Python3.12/CUDA环境，[环境ledger与原样检查命令](COMPUTE_ENV.md)、
[实际验收](ENV_VALIDATION.md)和`env-spec.json`记录精确版本、spec hash与沙箱访问差异。
未安装依赖或修改其他项目环境。既有root Python3.13 uv.lock并非本实验环境。
CPU与CUDA不能假定随机数逐值相同；固定图适配在fixture上验证数值容差。

从仓库根目录设置：

```bash
export PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=2
export OMP_NUM_THREADS=2
export MKL_NUM_THREADS=2
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export PYTHONPATH="$PWD/.cache/extension-a-deps"
CLOSEOUT_PY=/home/wrrr/files/DeeplearningPJ/.venv/bin/python
```

以下使用全新输出路径；检查/运行不会覆盖原始收据：

```bash
"$CLOSEOUT_PY" experiments/relation_closeout/checks.py --out results/relation_closeout/repro-checks/checks.json
"$CLOSEOUT_PY" experiments/relation_closeout/run_neural.py --profile --out results/relation_closeout/repro-profile
"$CLOSEOUT_PY" experiments/relation_closeout/run_neural.py --out results/relation_closeout/repro-run
"$CLOSEOUT_PY" experiments/relation_closeout/analyze.py --run results/relation_closeout/repro-run
```

既有记录的保存输出重放，不进行神经重训练：

```bash
"$CLOSEOUT_PY" experiments/relation_closeout/audit.py --task neural \
  --run results/relation_closeout/closeout-v1 --out results/relation_closeout/repro-audit
```

原始测试已被使用，重跑这些种子是复现，不能称为新的盲确认。运行中若达到180s/fit
或3000s总训练上限，必须保留capped/未启动项；该重跑与已归档的平台结果不能等同。
不得通过重新生成freeze来绕过源码差异。新设置必须单独版本化；本轮没有自动重试。

## 构造与实现

`data.py`导入冻结A2生成器：positive/mixed与原stationary/opposing逐值相同，negative
通过positive的通道1整体取负增加。共享/分频段回归沿用冻结基线，只有已知符号与
总体协方差辅助函数适配三类关系；非特权回归仍只从正常fit学习。

`neural.py`固定真实图，同一规模跨条件权重初始化一致。small完全沿用先前小模型；
large只用协议预先给出的组合规模配置。尺寸、损失/评分、验证停止记录与参数量均
可复核。CATCH子模块及此前实验源文件未改。保留兄弟实验目录和子模块才能移植复现。

## 证据与图

原始权重和分数在忽略的`results/relation_closeout/closeout-v1/`，完整信号由冻结种子
重建并核对dtype/shape/byte hash。`evidence/`逐字节保存小JSON/CSV和日志；运行manifest
只覆盖原始产物，后续assessment、配对表和audit是额外产物，不能混为一份原始hash列表。

数值审计重建信号、重拟合经典模型、重放CUDA推理、核对阈值与checkpoint验证MSE，
独立重算AP/计数。它是同环境自动重放，不是独立人员复现或全流程重新训练。
新代理的环境文档检查同样不是独立科学复现。

图只读取已保存指标：

```bash
export MPLCONFIGDIR="$PWD/.cache/matplotlib"
export XDG_CACHE_HOME="$PWD/.cache"
/home/wrrr/anaconda3/bin/python3 experiments/relation_closeout/plot.py \
  --evidence experiments/relation_closeout/evidence/closeout-v1 \
  --out results/relation_closeout/replotted
```

作图使用既有Python3.14/Matplotlib3.11，不改神经运行环境。PNG供查看，SVG供矢量编辑。
完整实际运行状态与范围见[jobs.json](jobs.json)。
