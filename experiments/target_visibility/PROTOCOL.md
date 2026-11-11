# Target visibility：已知关系下的单因素探索

2026-11-11，Asia/Hong_Kong。用户明确授权此探索，解除此前暂停仅限本轮；不重新开展B、mask sweep或规模搜索。科学背景为A closeout；旧源、失败和STOP保持不变。

## 研究问题与可支持结论

给定同一真实连接图和已知正常关系，预测目标是否可见，会怎样改变异常残差？主比较是 visible-fixed vs hidden-fixed；不是将原生own-statistics自重构直接与fixed-statistics留一预测比较。两臂均使用正常fit的目标均值/尺度，因此本轮因果因素是这个共同合同中的目标内容可见性。原生CATCH只作fixture eval桥接，不新增第三组正式训练。

C1：在此共同合同中，隐藏目标可能改善混合方向关系异常的可分性。若无改善，应如实记录；不能否定所有target exclusion。C2：若完整主评分不改善但pair-only改善，说明聚合与不可预测通道是本设置中的额外限制；secondary不替代主结论。无算法首创新颖性、工业泛化或唯一自重构捷径机理声明。

## 任务与数据

冻结复用relation_cancellation/data.py的A2机制及relation_closeout/data.py的negative扩展：4channels、128点整周期，两等功率频带；0/1为相关伙伴，2/3独立。条件positive(+/+)、negative(-/-)、mixed(+/-)。主异常relation_flip整体翻转通道1，保持各通道功率；amplitude2是幅度正控；pair_flip/nuisance_flip/common_phase90为良性对照。

新配对种子141111/142222/143333，fit/validation/calibration/test offsets为60M/61M/62M/63M。每格1024/256/2048/2048个窗口。旧测试draw不复用；新draw仍属于同一合成机制，不是新工业数据。禁止使用正式seed做preflight。

fit_statistics逐channel仅从normal fit float32记录计算mean与sqrt(var+1e-5)，存为固定buffers。校准和测试不更新统计。全部18拟合与所有normal-q95阈值完成、保存hash barrier后才生成任何test记录。

## 唯一变化与共同合同

每个window复制成四个target-view；每view只收集对应target预测和复频谱，拼回[B,128,4]。可见和隐藏都用同样4view计算与监督。目标RevIN mean/stdev两臂均固定为normal-fit值；其他channel继续原own-window RevIN。hidden在任何统计/FFT之前用固定fit mean替换目标。原目标只能用于loss标签和最终residual，不能通过input、RevIN、denorm、embedding/residual或伙伴多跳进入自身预测。

不加token、target ID、state、符号特征或新head。固定small CATCH：234256参数，真0/1图及所有self边，严格blocked-edge attention。固定图仍保留原mask RNG消费；图中有self边不等于hidden有目标信息。保留原三loss权重与optimizer顺序；频谱监督明确使用原目标经fixed target统计的FFT，不把隐藏后的零信号作为标签。

两臂同初始化、顺序、batch64、learning rates/optimizer、4view dropout形状及逐step种子；但停止时间可不同，非equal-update比较。输入伙伴仍有own-window归一化，因此隐藏模型没有获得全部原始伙伴幅度信息；这是共同合同的限制，本轮不另改变它。

## 训练、资源与停止

3signs × 2arms × 3seeds = **18 fits maximum**。min40/max200epochs；按all4 normal validation MSE选checkpoint。全4及pair0/1分别记录相对0.5%实质改善，二者都连续20epochs无实质改善才平台停止，避免独立nuisance的误差底噪掩盖相关对改善。逐channel验证误差完整保存。平台只是操作准则，不是全局收敛。

本机RTX4060 Laptop、2CPU threads、确定性FP32、禁TF32/AMP；warm-reuse既有Python3.12环境，不安装依赖、不SSH。每fit240s、整轮训练2700s的合作式wall budget，在batch和后续validation前检查全局deadline；单次已开始运算不能瞬时中断。新fit前不足5s记deferred。max_epochs/wall/deferred全部保留，不能晋升为充分训练结果。fixture profile先估计成本，超过预算不运行正式数据，先报告资源限制；不改变科学门槛。

## 指标与对照

主评分保持先前all4 time + 0.05 frequency（32点评分patch、stride16）公式，50%正例整窗AP；q95严格大于，normal calibration定阈。保存time、frequency、joint及全family指标；AP不是工业事件检出率。报告mean±sample SD、逐seed paired hidden−visible差和相对AP变化，不做3seed显著性或等价断言。

预设secondary为同评分逐channel分解及pair01 joint，单独阈值/表格，不能代替all4主评分。正常/良性FPR、Recall、配对新增报警、条件Wilson区间、每channel残差与prediction-follow诊断均保留。nuisance2/3在hidden下无伙伴，误差不可约；不能事后移除它们救主分数。

简单对照从同normal fit拟合：power、pooled ridge、band ridge、privileged known relation。shared-union的旧反例仍成立；本轮不测试伙伴图必要性。

## 预设判断

- 技术完整：18/18完成，全部dual plateau，actual target-replacement不变性、source/input/barrier及重放审计通过。缺失/封顶为inconclusive，不自动续跑。
- 任务正控：band/known主relation AP>=0.99、power AP在[0.49,0.51]，所有primary normal/benign FPR<=8%。8%是构造诊断线，不是工业部署标准。
- mixed ranking rescue：每seed hidden AP>=0.90且hidden−visible AP>=0.10；threshold rescue另要求mixed Recall>=0.90。
- positive preservation：每seed hidden positive AP不低于visible超过0.05；全负条件完整报告，不以任一漂亮条件替代mixed主问题。
- 良性稳定：hidden主score每个良性变换的paired新增报警<=5%；不是FPR净变化，FPR与此项分别判断。
- 历史模式桥接另列：每seed visible-fixed positive AP>=0.90且mixed AP在[0.40,0.60]。未满足则不能说本轮解释了先前own-statistics配置的失败，即使新配对比较有收益。

“matched-contract rescue”要求技术训练充分、任务正控、FPR/良性、mixed AP/Recall和positive preservation全部满足；历史桥接单列。实验运行完成不等于这些科学条件通过。成功也只支持此干预的作用，不能唯一归因一层或断言可泛化工业收益。

## fixture与审计

仅999/1000 fixture：两臂参数/初态相同；目标统计固定；hidden对任意目标替换的完整per-view output/spectrum/DC逐值不变，visible会响应；四view批量与分开调用的选择一致；visible-own与原生eval桥接；图隔离/blocked mass、finite gradient、CUDA重复、CPU容差。整合预测的其他target可以合法依赖被修改通道，不能要求整个四通道预测不变。

正式训练后重复每target实际替换检查，保存完整小表/原权重/score NPZ/预测hash。独立audit从生成器和checkpoint重放全部评分，独立AP/计数/阈值/summary重算；数值存在及同环境重放不代表跨人/跨环境科学复现。

本轮结束后只整合全部结果与不确定性，不自动开启目标/归一化/架构/阈值搜索。环境fixture失败保留原错误，修复前不得进入正式数据。
