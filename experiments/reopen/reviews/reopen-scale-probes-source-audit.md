# Conditional scale Stage2：独立源码审查

2026-10-18。结论：**当前版本无剩余阻断，可冻结并执行有界CPU验证。**
这是源码/合同验收，不是实际680案例结果验收；必须由运行时的完整精确重放通过后，
才可报告Stage2检测结果。未SSH、未读取原始特征数组、未运行head/LOO实际推断或训练，
未修改三份被审源码及原SCALE_PROTOCOL。

审查绑定最终文件SHA256：

| 文件 | SHA256 |
|---|---|
| scale_probes.py | f61b92405931072b2dadafef8f88f6f2df63eba4bebb995bd17e1c88cc46f5c4 |
| scale_probes.sbatch | e1b97963a8febd2301c582418d466181984d4841566755a4d43fd25ec6be2034 |
| SCALE_PROBE_PROTOCOL.md | 961815b101f58406af0ec3535d73be7338df4597f04fdb6ea816f7f242c6f3fb |

## 已核对的关键路径

- **精确LOO锚。** `scale_probes.py:129` 正常重放复用Stage1的8192行float64残差
  计算，同时对原LOO及Stage1 residuals作dtype与array-equal核对。三种scale、四种
  score、20行normal表及四个q99均重放；阈值重算仅核验，不替换。案例路径
  `:359–362` 则保留旧 `path_ridge.predict` 的完整2180行矩阵乘法，不能与8192行
  正常调用混成一个“更方便”的运算。旧 `observability.changed_window` 保留float32
  注入与实际舍入。`:407–414` 在总体gate之前核对680行原cases、response及curves
  全部5个数组；CSV字段精确与CSV字节是否相同分开报告，数组不用allclose。
- **完整记录的尺度对齐。** 正常train3重放先计算完整 `[0,124928)` 的scale，head仍
  以1024行块推断，并与Stage1保存值精确相等。`:348`、`:376` 用完整train3的
  `np.roll(context,2048)`，对应源行 `(absolute−2048)%124928`，逐案例核验再从完整
  scale数组切片。没有局部2180点roll、重新估计尺度或改变批次布局。
- **评分与排除边界。** `:389` 直接调用原 `case_metrics`，分数为15通道平均平方
  标准化残差，阈值严格 `>`；事件覆盖、前5点、去除前132点内部、后132点、稳定
  排序与joint Hit@1定义一致。clean/corrupt共享同一时刻的scale。四臂原LOO预测
  不变，全部14context未改；600坐标案例另精确核对所选目标预测不变。80协调案例
  不冒充同一目标排除保证，定位字段为空但覆盖率案例仍保留。归一化response的
  单位已在协议与输出明确区别于原LOO，不能拿其响应减原注入量作为排除检查。
- **全分母。** `:172` 检查680顺序ID、600坐标/80协调、15目标、4背景、两符号及
  五形态。四臂2720行并逐项对应原spec，另输出目标/方向、背景、符号、形态分层。
  坐标每形态120案例，joint Hit@1分母600并包含漏检；协调案例不混入唯一定位指标。
- **门槛状态。** `:209` 与原SCALE_PROTOCOL逐项一致：2项完整覆盖−.05、1项内部
  覆盖−.05、3项其它形态覆盖−.10、5项post≤.05、1项600案例joint Hit@1−.05，
  共12项。三项CATCH+.20仍明确pending。任一已知条件失败为STOP/false；已知全过
  为WAIT_REFERENCE_ATLAS/null；没有overall PASS入口，也不允许constant/rolled替补。

## 审查中解决的必要项

父代理指出原稿只以目录名描述pending CATCH身份。作者已补固定checkpoint
`95b178…f7d`、原time q99 `.09169670033469621`、训练seed2021/1152更新/epoch11，
reference status/manifest/config/threshold四个小资产进入本轮freeze；同680case specs
和directions亦绑定固定SHA。`reference_identity.json`明确是元数据绑定，没有读取或
重新核验大checkpoint本体，更没有执行CATCH。后续GPU阶段仍必须核验实际权重、
正常重放及所冻结的B1/2048/50槽/原RNG合同，不能把当前pending改写成通过。
该阻断在上述最终SHA版本已解决。

Stage1 gate重算经JSON规范化后比较，避免tuple/list序列化差异；真实Stage1小文件的
schema与该路径相符。读取Stage1实际gate显示其正常门槛通过，但这不能代替Stage2
保留异常证据的验收。

## 本次实际执行的小检查

仅从AST抽取 `probe_gate`，用2400行虚构表（4臂×5形态×120）调用，不导入完整入口、
不读取真实probe或特征，不加载模型。已验证：

1. 12已知项全过仍为WAIT_REFERENCE_ATLAS且stage2_pass为null；3pending的passed全为null。
2. real的step512覆盖降到原LOO−.06立即STOP，3pending仍保留null。
3. post=.05可过，post=.0500001停止；没有百分比/比例单位混淆。

输入/source/Stage1输出的实际全量SHA核验与680数组重放由未来CPU运行执行。本次
不把静态一致性误写成它们已经通过。

## 运行与解释限制

普通CPU分区、4核8GiB、10分钟Slurm上限与9分钟主要阶段预算相符，CUDA不可见。
新输出目录拒绝覆盖；精确不一致写actual/expected或两张表，异常写FAILED与阶段/
case信息；最终完整性检查后才写gate。Slurm强杀仍须以exit code和产物共同验收，
不能只凭RUNNING或存在部分文件认定完成。没有训练、阈值更新或自动GPU追加路径。

本轮可证伪的问题是正常报警预算改善是否仍保留既定幅度的异常证据。极低正常FPR
本身不能证明改进，完整case覆盖与内部覆盖门槛正是必要约束。即使未来全部通过，
也只支持已见正常记录上的有界机制探索，不支持真实物理攻击、独立测试集、因果
根因或新算法首创结论。
