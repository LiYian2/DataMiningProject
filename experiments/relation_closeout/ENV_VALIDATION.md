# 环境验收结果

2026-11-09；既有环境规格existing-local@532da155，未重建或安装依赖。

- 主代理seeded CUDA矩阵核函数成功：WITNESS CUDA kernel PASSED (16, 16)，RTX4060；trace259.72613525390625。
- 按run-experiment环境合同，由新代理environment_doc_check独立读取技能文档、provider ledger与调用命令。
- 原样执行 `bash /home/wrrr/files/DataMiningProject/experiments/relation_closeout/check_environment.sh`，exit0。
- 输出 `WITNESS closeout fixtures PASSED 6 groups on NVIDIA GeForce RTX 4060 Laptop GPU`。
- 收据status=PASSED、fixture_seed=999、formal_data_used=false；版本/设备/两线程与文档一致。
- 新代理报告未发现doc-vs-reality差异；没有自行修复、修改代码、安装依赖或访问正式数据。
- 此验收只证明本环境与小样本调用可用，不是正式科学结果的独立人员复现。

原始收据：[checks.json](evidence/doc-witness-v1/checks.json)。核函数输出：[log](evidence/kernel-witness.log)。

随后主代理完成双规模fixture测速：small234,256参数、7.50ms/update；large1,887,392参数、
9.71ms/update，约8.06倍参数量。最高PyTorch allocated显存约112.4MiB，不含驱动/上下文/缓存。
18个最长拟合纯updates估计约371.67秒，加上验证和评分预计约8–12分钟。原180s/fit、3000s
整轮训练预算不变；配置、停止规则与数据规模不变。允许进入已冻结的18次正式拟合。
