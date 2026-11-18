# Copy/prior v2 启动证据

源码冻结 SHA：`76a3d078b17025ae542768d480fd646f3204e7ff6838664ff6cbebd94e28a6d7`。固定最终科学包为 `results/optional20261118/copy-prior-v2`。12个新copy与6个新置换fit已真实提交：GPU0 tsp257–265、GPU1 tsp271–279，各9个，沿既有FIFO且维持S4/S4/S2、每payload2线程。此为启动快照，非最终结果验收；快照时控制器状态为 `RUNNING` / `fits`，计数 `{'RUNNING': 8, 'QUEUED': 10}`。

成功的源码冻结任务是CPU tsp56 `opt-copyprior-source-freeze-v2-recovery1`，COMPLETED/exit0，耗时129.387641秒。实际argv已解析核对绝对路径，并固定父主包 `92ec410c60994cccdc1fd46adff4ad93c7f2818c5f2340165ea6833a1f512523`、原 `enhancement-v1` 包 `1b6a4793105c18e2c42b37721371acec2fee6c2c1d8d32615e820667bb5c3283`。

上一CPU tsp55启动因控制器字符串整体版本替换，将父包误写为不存在的 enhancement-v2，FAILED/exit1，耗时59.248592秒；当时未创建科学包或新fit。其原始命令、receipt、日志和controller源码/状态完整保留于 `failed-parent-path/`。恢复仅纠正操作路径并用独立source-freeze recovery1任务名，未改变模型、目标、种子、预算或阈值规则。更早CPU54的未消费step日志依赖失败见相邻copy-prior-v1证据。

38份原始小文件均通过传输包SHA与逐文件SHA/字节数本地复核。MANIFEST中的controller状态/journal为捕获时快照；后续运行继续，最终原件另行验收。
