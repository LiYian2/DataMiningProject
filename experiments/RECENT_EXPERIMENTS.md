# 已完成实验索引（2026-11-11）

以下保存本轮七组实验的源码、配置、冻结协议、作业记录、完整小型结果证据和主要图。
每组的 README 给出复现入口，RESULTS 给出正负结论、对照和限制；详细指标仍以
各组 evidence 下的 CSV/JSON 为准。当前各轮均已结束，本次整理没有运行训练或推断。

| 实验 | 复现入口 | 结果 | 保留范围 |
|---|---|---|---|
| 报警时钟与运行预算 | [README](operating_envelope/README.md) | [RESULTS](operating_envelope/RESULTS.md) | 报告周期、预算曲线、事件期限、确定性重放 |
| 已知频率关系 CPU 预实验 | [README](relation_ground_truth/README.md) | [RESULTS](relation_ground_truth/RESULTS.md) | 18 个小模型、简单基线、三种子、未通过的门槛 |
| 正负频率关系相消 | [README](relation_cancellation/README.md) | [RESULTS](relation_cancellation/RESULTS.md) | 开发与新种子确认、共享与分频段回归 |
| CATCH 收敛与伙伴切换 CPU 后续 | [README](relation_followup/README.md) | [RESULTS](relation_followup/RESULTS.md) | 12 次训练、伙伴开发/确认、共享并集和全连接对照 |
| GPU 确认与伙伴诊断 | [README](relation_gpu/README.md) | [RESULTS](relation_gpu/RESULTS.md) | 18 次多种子确认与 3 次伙伴诊断、全部训练充分性记录 |
| 符号 × 模型规模收束 | [README](relation_closeout/README.md) | [RESULTS](relation_closeout/RESULTS.md) | 三方向 × 两规模 × 三种子的全部 18 次拟合 |
| 目标自身可见性诊断 | [README](target_visibility/README.md) | [RESULTS](target_visibility/RESULTS.md) | 可见/隐藏配对、18 次拟合、原始失败与桥接限制 |

## 发布范围与复现边界

保留逐种子指标、阈值、训练曲线、运行清单、数据/权重哈希、环境与实现检查、
审计结果及 PNG 主图。数据集、神经权重、大型数组仍位于被忽略的本地 results/data
路径；仅克隆 Git 不等于取得完整重放资产。原始 manifest 保持不变，包含这些外部
资产的哈希；完整重放需要按各实验说明恢复相应文件或运行既有复现入口。

课程报告本次不更新；远端已有版本保留。唯一新增例外是
[收束实验计划](../reports/course/EXTENSION_A_CLOSEOUT_PLAN.md)：它是原始 source freeze
的精确哈希依赖，按用户确认原样保留。两份 refine-logs 实验计划同样是运行时冻结依赖。
报告整合草稿、自动审阅过程、重复快照、常规控制台日志和重复图片格式仅保留本地。
被保留的历史文档有时会提到这些本地产物；它们不属于本次公开归档。
PDF/SVG 可以用各实验原有绘图脚本重新生成。

本轮未发布的本地提交经过逐提交筛选，冻结源码与关键数值证据按原字节保留；
原始提交编号仍作为实验 provenance 写在收据和提交说明中，不代表这些原始提交
也已上传。完整旧历史留在本地分支 `local/archive-before-experiment-push-20261111`。
下表对应筛选后的实验提交；后续导航整理提交只更新索引和非冻结说明。

| 原始本地提交 | 发布提交 |
|---|---|
| `e1e8879` | `7aaf598` |
| `dbcd216` | `5674067` |
| `d6718cc` | `26ddf34` |
| `954928f` | `d08f2da` |
| `da5b451` | `6fa4282` |
| `5c1b8e4` | `5d41c2e` |
| `a833646` | `f12c2c3` |
| `061bc0a` | `04b57aa` |
| `729f465` | `c29c080` |
| `341ddab` | `da65fba` |
| `f902af8` | `7e4c96b` |
| `f9fdc36` | `4e78b6f` |
| `0922d7e` | `f6d9ad7` |
| `b86bc3f` | `34fd26a` |
| `74489eb` | `c9543a5` |
| `8efb7fd` | `c95236d` |
| `5bef039` | `275207a` |
| `d8cefae` | `ebe792c` |
| `8d15723` | `eda6a1b` |
| `bdfec7e` | `61060e4` |
| `f2d1f40` | `0c98e6c` |
| `fcc58d2` | `10ef46d` |
| `f7ecdbf` | `a2cdcb1` |
| `5498269` | `62ae20c` |
