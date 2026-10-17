# 本轮交付与复核状态

2026-10-17。四组科学实验及补充诊断完成，候选11停止；没有剩余必要GPU任务。
tsp27–36、打包37及独立表格重放38均以exit0结束，最终队列 `run=0/3`。
既有heartbeat继续保持暂停，未新建聊天或自动跟进。

## 本地与远端

- 本地完整包：`/home/leo/Documents/Codex/2026-10-11/wo/outputs/a40-state-identity/`。
  先读 `RESULTS.md`、`STORY_UPDATE.md`；全部图在 `results/state_identity/summary-v1/`。
- 远端归档：`~/dm/results/state-identity-package-v1/a40-state-identity.tar.gz`。
  118,309,095字节，SHA256：
  `3542951f7f39a981d36211778878c8676e5a90913aba2d17649820457eb67ce9`。
- 本机对823个已分发文件、136,924,207字节逐一校验成功。四个checkpoint留在
  `~/dm/results/state_identity/{00,10,01,11}-2021-v1/checkpoint.pt`，哈希和大小在
  包内 `BUNDLE_MANIFEST.json`；不声称已下载或重新计算这些大权重哈希。
- 包内结果快照提交为 `08c8b8a5915c516aa64bf6b8c0ab5b7a0b17d783`；原始冻结代码
  `98f87ae`，重放脚本 `8c54a4d`。后续交付记录单独提交，不回写这个归档。

## 已验证什么

1. 原始训练和分析的有限值、目标排除、重放等检查通过；独立小表审查确认停止决定。
2. 已验证下载归档与823个包内文件的SHA256/大小，以及完成状态和案例分母。
3. `git/dm.bundle` 与 `git/CATCH.bundle` 分别在新目录成功clone，父仓库gitlink
   精确对应CATCH运行提交 `26ca0ae58905d133d53476fdd3f53172e8cdabf2`；历史分别
   为8和24个可达提交。交付完成后的父仓库Git再备份于本地交付补充目录。
4. 只从包内 `source/`、`prepared_inputs/` 和 `results/` 拼装独立目录，在容器
   CPU上重建24个CSV、4个判决/检查/说明文件及5幅PNG，逐字节相同。运行未读取
   完整训练数组、未做模型forward、未读攻击/train4；详情 `replay-verification.json`。
   PDF成功导出，但元数据含生成时间，因此未以逐字节相同作为检查。

## 尚未完成什么

本轮重放是保存证据的独立重算，不是从公共原始数据到训练结果的独立复现。
最小raw→prepare→train→score流程的整理和干净复跑，以及正式报告、poster、Q&A
仍需完成。原proposal未完成范围见 `DELIVERY_PLAN.md`，不标记为全部完成。

科学结论限于一个训练种子、四个已观察正常背景和冻结预算。停止候选11，保留
全部负结果；后续不以阈值改选、换格或延长训练来改写这一判决。当前可释放A40
容器；后续独立训练复现需要时再使用短时GPU资源。
