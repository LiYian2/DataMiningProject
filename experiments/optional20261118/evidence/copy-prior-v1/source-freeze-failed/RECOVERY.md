# copy/prior v1 源码冻结失败与 v2 恢复

CPU tsp54 的 `opt-copyprior-source-freeze-v1` 于 2026-11-18 10:25:55 UTC 以 exit1 结束，耗时129.097493秒。此时尚未创建新 fit，也未进行新模型预测。控制器按失败门槛退出，原 job、submission、stdout/stderr、controller journal/status 均保留。

失败来自一项未被使用的前置依赖：15份 ordinary 参考的 `steps.jsonl` 不在主包直接 artifact 清单中。实际配对依赖 fit 的初始状态/顺序链；正常轨迹依赖已认证的完整 `history.json`。参考 step 日志的值从未被读取，因此修复移除该无用依赖，继续逐一认证所有消费的 fit/status/config/history、checkpoint SHA 和预测 manifest。没有把未知历史文件的新计算 SHA 当作旧的信任凭据。

修复提交 `7e753e23908ba438f537eded19f083e10890952c`；初始提交 `ffec30fe0d8e2b3d5c91bfaceacdf724d97e21a1` 保留。完整临时 fixture 已覆盖参考 steps 缺席，20项检查通过。另用修正版读取全部真实30参考身份（18copy、12prior）的 best/terminal 元数据，预检PASS；0模型forward、0预测数组解析。原始预检 JSON 绑定既有主/增强包SHA及所执行源码SHA。

v2 使用独立 `results/optional20261118/copy-prior-v2` 和 `opt-copyprior-…-v2` 任务名，科学设置不变。此目录只记录失败与恢复证据，不声称新18个fit已完成。MANIFEST.json记录11份原字节文件，归档传输及逐文件SHA均经本地复核。
