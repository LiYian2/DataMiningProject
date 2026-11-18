# SWaT recorder repair: independent bounded review

结论：记录器故障已用实际原生 `detect_validate` 和 `EarlyStopping` 复现；冻结 v2 的一行 `bool(...)` 修复及分离恢复方案通过本轮独立检查。此结论是软件/谱系验收，不代表六个新 fit 或其测试结果已经完成。

原生 float32 验证损失经 NumPy `mean` 后仍是 `np.float32`。第一轮 `best_score is None` 使 `selected` 成为 Python `True`；第二轮比较返回 `np.bool_`，JSON 序列化失败。float64 同样受影响；Python float 对照不受影响。错误发生在原生 EarlyStopping 调用和 history append 之后。因此改善或平局时 `best.pt` 可能已更新，但 `validation.jsonl` 只留下第一行，不能据此认定训练完成或恢复 optimizer/RNG。

两份实际 label 原件的 SHA、FAILED native/outer、exit1、异常文本与一行 JSONL 均核验一致。正常日志记录第2轮 validation 下降后保存 checkpoint，随后报错；仅读取小型原件，未读取残留权重。原 source 与原件保持不变。

独立回归覆盖 improving/tie/worsening 三种序列 × Python float/NumPy float32/float64 共9例。实际 v2 编译函数的递归字节码与独立从 v1 AST 构建的一行修复完全一致；另比较两种 NumPy dtype 的五轮 last-tie/patience。原生与修正版逐步模型、selected checkpoint、optimizer 状态和 Python/NumPy/Torch CPU RNG 相同。原测试只有一轮真实训练，并用 Python float 测平局，未覆盖第二轮的 NumPy 类型；本轮回归直接覆盖这一缺口。不能将 CPU 等价性外推成跨设备逐位复现。

v2 的三项 score stable admission 分别绑定原 released FloatingPointError；两项 label TypeError 记录为修复前证据，六个种子全部从初始化重训。新审计先验证相同数据、配置、正常边界和 MAIN identity，原 freeze 的成功 outer 与 commands、五份失败及全部输出、v2 唯一输入 freeze、目录/CLI/mode 和六份新 fit，再调用原独立算术审计。原 bridge 审计文件未改。4项 admission 测试包含缺项、篡改、错误模式、旧权重输入、错误模块和遗漏前驱成员的拒绝路径。

execution 的11项检查通过。新 v2 summary/complete/audit 的真实模块按 version 精确识别；旧失败、被终止的 stable 尝试和后续 v2 wrapper 均保留。唯一特殊记录是 GPU1 #391 未启动取消；远端 administrative SHA `35bdc706…`、submission SHA `b81ed652…` 与原归档一致。必须显式提供这份固定 SHA 收据，并确认无 wrapper/log、原 queued 行、成功移除且 `tsp -s` 仍为 missing-job。它没有伪造的执行区间、host 或 exit，计费0秒；其他缺 wrapper 一律拒绝。

所有新增审计执行均为 CPU/临时合成数据，未提交模型、未改变队列、未读新的攻击结果。人类 clean-checkout replay 仍独立待完成。
