# 条件尺度 Stage2：固定模型、完整680案例与必要门槛

2026-10-18，在读取本候选任何probe结果前冻结。Stage1普通CPU作业13168863已完成，原LOO五期逐元素重放通过；真实context的三非校准期最坏FPR约.009155%，通过其独立正常门槛。**这不表示检测器成功。** 其固定q99为18.32234，校准尾部656点中652来自calibration2；持续异常是否被削弱必须用原定Stage2门槛检查。保留原 `SCALE_PROTOCOL.md`，不改已冻结方法或阈值。

## CATCH锚的澄清及分阶段计算

现有 `observability/hai-neural-v1` 的680 CATCH案例来自旧 `relations/catch-context-2021/existing` 权重；`path-visible-own` 是另一训练损失的模型。两者均不能替代原full15、1152更新、A40 seed2021的 `evidence_paths/reference-2021-v1`。后者现有240 partial shifts也不能补成680完整atlas。**本CPU入口不读取这些旧CATCH outcome、不训练或前向CATCH，不制造比较结果。**

原合同中三项“比CATCH至少高20个百分点”门槛保留，暂记 `PENDING_REFERENCE_GPU`。先计算所有12项可独立验证的必要门槛：

- 任一已验证必要条件失败：总体 `STOP`，三个缺项仍标pending，不能伪造为CATCH通过或失败。不存在为挽救候选而重训/换门槛的步骤。
- 全部12项通过：`WAIT_REFERENCE_ATLAS`，总体 `stage2_pass=null`；不得写PASS。届时须另行冻结并执行 `reference-2021-v1` 固定权重、同680输入的GPU前向及独立正常重放，才可补三项差值。

这是在probe结果前明确计算顺序及模型身份，不降低任何原门槛。CPU STOP无需为了一个已失败候选补参考GPU；若全通过，则补参考GPU是总体决定的必要工作。

未来参考在本次probe结果前已固定：`reference-2021-v1` checkpoint SHA256 `95b1788749f0bedad60d0f4d97ad275a21d6917bc85a88a63ea16f054c2a8f7d`，seed2021、1152更新、所选epoch11，time q99 `.09169670033469621`；case specs SHA256 `42ba588ab3a81f7c70ef42b398429456185002f450118eb40875e52d18d7d60a`，directions SHA256 `4886806f192a37fad244135087586be536a2fa3c7393dfe1824bf2e7267d9eaf`。参考status/manifest/backbone_config/thresholds四个小资产纳入本次freeze；CPU阶段仅核其manifest中的权重身份，不重新读取大checkpoint、加载或推断CATCH。输出 `reference_identity.json` 明确此界限。若后续需要GPU，应先验证实际checkpoint与该身份相同；使用原B1×2048×50、前29有效列加21zero、15目标time读出，case RNG `2021+300000+absolute_start//2048`，不再选择参考模型/分数/阈值。

## 固定输入与完整性前置条件

1. `results/reopen/conditional-scale-v1` 的status与manifest均须COMPLETED，status/manifest/gate均须Stage1通过；重算正常小表gate须精确相同。逐一复核其全部源、输入和68个输出的manifest哈希，包括两臂selected state及原始freeze文件。仅看gate.json不足以授权下一阶段。
2. 加载原 `path-ridge-v1/model.npz`，两个selected head与fit-q90，不重新拟合、不生成新epoch/种子、不改floor或阈值。selected state digest、epoch、validation loss须绑定Stage1选择记录；全程CPU，无梯度更新，最终复核权重与全部输入/源哈希。
3. 完整五期再验证原LOO residuals、四种分数、三种scale、原20行normal表与四个固定q99。LOO正常运算仍8192行；head仍1024行推断，float32输入/网络及float64尺度和分数与Stage1一致。重算q99仅用于验收，不替换所加载阈值。
4. atlas仅为 `observability/hai-cpu-v1/{case_specs.json,directions.npz}`。它们须与旧LOO保存的文件及data_hashes精确相同。全部680 case ID、600坐标/80协调、15目标、4背景、两符号和五形态均验证。无攻击CSV/标签、train4或新幅度/背景/形态。

## 案例构造及尺度对齐

直接复用已冻结 `observability/common.py` 的 `changed_window`、`case_metrics`，以及 `path_ridge.py` 的预测和response metrics。它们的顶层导入不读取数据；不调用任何fit、dataset或旧神经入口。

与原LOO一致：float32正常片段包含2048点窗口及前132点历史；只在15目标上叠加原定RMS=3标准化单位的扰动，保留实际float32舍入；其余14控制量完全不变，50槽中的尾21槽置零。一次2180行float64 LOO矩阵乘法与旧case计算保持一致，事件加后132点参与评分。固定阈值采用严格 `score>threshold`。

**真实/错位尺度均先在完整train3 `[0,124928)` 上按1024行计算并精确重放Stage1，然后按绝对时间切案例。** 错位输入在完整124928点中 `np.roll(context,2048)`，源索引为 `(t−2048)%124928`；禁止在2180点片段、单事件或尾部重新roll。逐案例记录并核验绝对索引。全部扰动仅改目标，所以14context与全部15尺度在clean/changed配对间保持相同；通过相同输入及确定性已重放尺度验证。600坐标案例还精确检查被冻结LOO的本目标预测未改变；协调案例不作该单目标保证。

三新臂分数均为 `mean((r/q)²)`，同一frozen q用于该时刻clean与changed；原LOO为不缩放残差。全部四种读出各保存680行cases、事件+132尾部score curves及全15通道事件平均能量。排名采用原评分函数稳定排序；联合Hit@1包括未检出案例。协调方向没有唯一定位真值，定位字段留空，不把它们丢出覆盖率结果。

原LOO的680 cases、实际response及case_curves所有5个数组必须精确匹配旧锚。CSV数值/字段逐项严格比较，CSV字节是否相同另记；数组按dtype及逐元素精确相等，不用allclose。失败立即保存实际/参考数组或两张表并停止，不自动再计算或改变算术。原LOO与新尺度臂的原始预测不变；归一化response指标单位为残差/尺度，不能把它与未缩放LOO的单位响应直接混称。`selected_response_minus_input_max_abs`在新臂比较的是归一化残差差与原注入量，**不是目标排除是否成立的检查**；目标排除有单独表。

## 原定门槛与完整分母

下列均仅对real作晋级判断，常量与错位完整公开，不择优替补。每个坐标形态120案例，全部坐标联合定位600案例；均包含未报警。数值单位为0–1比例。

| 必要条件 | 固定界限 | 本轮状态 |
|---|---|---|
| step128、step512完整新增覆盖，各自 | ≥原LOO−.05 | CPU验证2项 |
| step512去除前132点后的内部新增覆盖 | ≥原LOO−.05 | CPU验证1项 |
| step8、ramp512、sine128完整新增覆盖，各自 | ≥原LOO−.10 | CPU验证3项 |
| 五形态各自post132新增报警 | ≤.05 | CPU验证5项 |
| 全600坐标联合Hit@1 | ≥原LOO−.05 | CPU验证1项 |
| step128/512完整及step512内部新增覆盖 | 各≥CATCH reference2021+.20 | 三项PENDING_REFERENCE_GPU |

完整新增覆盖、内部覆盖、已有报警、onset5、post132、event hit及联合定位全部留存；事件命中不能代替内部覆盖。80协调案例保留全结果并单列；按目标/方向、背景、符号、形态输出分层，不缩小主分母。只做经验资源晋级，不做显著性或跨域/真实故障因果声明。全部Stage1+Stage2条件最终通过后，才考虑原定另两种子，当前入口不执行。

## 冻结、运行与产物

父任务生成 `experiments/reopen/SCALE_PROBE_FREEZE.json` 的 `source_sha256`、`input_sha256` 两个根相对路径→SHA256映射。`python -B experiments/reopen/scale_probes.py --list-freeze-paths` 从已完成Stage1 manifest生成**准确**清单：本轮三文件、旧Stage1源及原observability common；Stage1全部输入/输出和manifest/status/freeze；三atlas资产、五个LOO案例锚及四个CATCH参考身份小资产。清单拒绝遗漏、额外路径和路径越界，运行前后全部核验。只读已冻结资产，源码复制进新输出。

远端仓库根目录已有 `.venv`、`logs/` 下执行 `sbatch experiments/reopen/scale_probes.sbatch`。普通CPU分区i64m512u，4核、8GiB、10分钟硬上限，9分钟内部预算。无CUDA、训练或队列自动追加。预期正常重放与680个小矩阵推断分钟内，实际用时与峰值RSS记录。

输出 `results/reopen/conditional-scale-probes-v1` 必须新建。四臂各680行，共2720 cases/response，完整curves/energy、680行target-exclusion、normal replay、LOO exact replay、分层表、gate和完整manifest全部保存。先完成全部完整性核验再写最终gate；`status=COMPLETED`只表示执行完成，必须同时读取STOP/WAIT_REFERENCE_ATLAS决定。异常写FAILED、阶段/case ID和traceback，保留已写现场；精确不一致写failure数组/参考表。Slurm强杀可能留下RUNNING，须结合exit code；不宣称已完成。
