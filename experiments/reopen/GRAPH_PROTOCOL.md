# Stage A：辅助遥测干扰与路径闭合，固定权重机制筛查

版本：graph-stage-a-v1，2026-10-18。状态：源码待独立审查和父代理冻结；尚未运行。
这是上一轮LP STOP之后单独提出的问题，不更改旧结果、门槛或协议。

## 问题及边界

普通CATCH是否会把单条辅助命令的局部数字失真传播到另一工程组的正常目标预测？
完整关闭跨组路径是否在实际三层网络中实现严格输入隔离？本轮只判断这个问题
是否有足够大的现存功能效应，值得另行审查训练方案。既不检验训练后效用，也不
声称物理分组方法首创、提升真实攻击检测、恢复旧持续偏移目标或构成独立测试。

所有前向使用唯一的 `results/evidence_paths/reference-2021-v1/checkpoint.pt`，训练seed2021、
386726720参数、原1152更新、原50输入槽和15计分目标。目标自身内容和own-RevIN统计
仍然可见；本设计不是target-excluding或source-closed目标预测。没有训练、反向、
阈值更新、最佳推理seed选择，也不读取train3、train4、任何attack数组或标签。

## 冻结与一次启动

父代理独立审查后生成 `experiments/reopen/GRAPH_FREEZE.json` 并提交源码/协议。
格式是 `source_sha256` 和 `input_sha256` 两个按项目相对路径索引的SHA256字典。
source必须包含本协议、graph_design.py、graph_stage_a.py、graph_run.sh、运行时导入
的项目Python依赖以及完整 `CATCH/ts_benchmark/baselines/catch/**/*.py`。
项目源码限于 `experiments/` 与 `CATCH/`；项目内 `.venv` 的第三方源码不进此清单，
另记录Python/Torch/NumPy/pandas版本及运行时根仓库Git HEAD。
脚本在开始和结束核验这些值，复制源码及输入JSON元数据；不复制大checkpoint。

input清单必须恰为以下20项，代码的 `required_inputs()` 是同一清单：

- `results/relations/normal-data-2021/` 中的status.json、manifest.json、columns.json、
  scaler.pkl、train1_real.npy、train2_real.npy，共6项。
- `results/evidence_paths/reference-2021-v1/` 中的status.json、manifest.json、
  backbone_config.json、checkpoint.pt，共4项。
- 同一reference目录的validation1/2及calibration1/2 residuals，共4项。
- 同一reference目录的validation1/2 time/frequency/joint scores，共6项。

只在用户恢复并授权的A40容器内，从项目根目录运行一次：

```bash
bash experiments/reopen/graph_run.sh
```

使用原 `.venv`，线程数固定4，Torch版本必须等于reference manifest；要求A40。
输出 `results/reopen/graph-stage-a-v1`。目录已存在即拒绝，包括FAILED目录；不覆盖、
不续跑、不自动重试。父代理负责执行与Git记录，本交付不提交远端作业。

## 真实接口与图证书

复用factorial导出的initial_model、原seed函数、energies及严格attention helper，
直接读取reference保存的config。读取原normal-data，经原 `inputs(...,'existing',...)`
复制为float32 C-contiguous、29:50归零；不调用会额外打开train3或新context的cache loader。
模型逐窗口B1前向，与旧infer相同的张量布局和残差减法。先对val1/2全部16窗口
逐字节重放旧残差及三种score，任何不一致保存实际残差并FAILED，不放宽容差。

支持矩阵 `A[i,j]` 表示query i读取key/value j，信息方向为j→i。原mask在FFT patch
上生成一次，连续三层使用同一mask，但后层读取已更新token。因此只禁止直接边
不足以阻断多跳传播。纯Boolean图证书在任何模型前向前生成：

- 原19个已知节点分为PC5、LC+FC6、TC6、CC2；FC↔LC手册联系通过合并组保留。
- naive图只禁止旧260条known跨组边、其余自由。260/260禁止关系可经两跳到达；
  这是可能可达性，不是实测传播。零padding也可在第一层接收信息。
- correct图四组内互通，10个未知原节点和21个padding各自self-only。82条known
  非self边加50条self，共132项支持；A²=A，因此三层和更长路径均不越组。
- wrong1在两个6节点组交换FCV01D/Z与FCV03D/Z，再交换FT02Z与FT03Z。
- wrong2交换FCV01D/Z与LCV01D/Z，再交换TIT01与LIT01。
- wrong图保持每个具名query的degree、组件大小、每6节点组4target+2command、全部
  六对执行器D/Z联系、未知/padding限制和多跳可达规模。它们是两个预定的部分错组，
  不是完整语义随机化。相对correct各改72项，相互改64项。三图都验证132项支持。

RestrictedMask是临时forward hook：原controlled_mask先完整采样29patch×50×50×2
个Gumbel logits，再返回 `M*A` 并同步last_mask；保留原对角self。它不注册参数，
不修改权重、FFT、归一化或decoder。原strict_attention在每层softmax前以`-inf`
屏蔽last_mask=0的条目，避免上游有限负数的泄漏。每层输入hook检查实际收到的mask，
输出hook检查结构禁止边和采样禁止边attention mass均精确0，三层调用次序为0/1/2。

## 闭合及卸载检查

使用validation1第一个完整窗口。对两条推理base2021/3021，先保存普通模型输出。
三张图依次临时安装，每张图都做以下检查，随后卸载：

1. 同一输入/seed下的受限sample必须精确等于普通sample乘A；CPU及CUDA前后RNG
   状态SHA匹配，证明没有通过减少Gumbel抽样改变后续随机流。
2. 依次保护四个已知连通块，替换所有块外列的整窗波形，包含所有未知变量、padding
   和其它组的目标。替换值是固定有限sine/cosine/通道偏置，不耗用Torch RNG。
   保护块原始输入保持原样；其最终prediction和residual必须array-equal，且三层
   forbidden attention mass为0。保存每个clean/changed输入与完整50槽预测/残差。
3. 块外预测与全局DC loss可以变化；不将其变化误报为跨块泄漏。训练期参数共享与
   全局DC仍可能耦合各组，推理输入隔离并不等于训练独立。
4. 卸载新增hooks后，以原输入和seed重放prediction、residual、frequency、mask、
   DC以及CPU/CUDA RNG，全部必须精确相等。原strict hooks保留到筛查结束。

共24次块外替换检查、6次卸载重放。它们检验具体有限输入，配合实际源码路径及
支持图证书；不以有限次检查单独宣称对任意软件实现的数学证明。

## 正常扰动与完整案例

使用validation1/2各16个不重叠完整窗口中的8个均匀位置，
`np.linspace(0,15,8,dtype=int) = [0,2,4,6,8,10,12,15]`；宽2048，正常区间
[198656,231424)。每个窗口分别使用inference base2021/3021，RNG公式固定为
`base + record*100000 + absolute_start//2048`。clean/corrupt前向均重置到相同seed，
输入尺寸/内存布局完全相同，并检验前后CPU/CUDA状态匹配。这是同一训练seed下的
推理流敏感性，不是两次训练重复。

只改四条未计分命令FCV01D、FCV02D、FCV03D、LCV01D中的一条；中央区间[768,1280)
共512点分别加正/负3个原始fit标准差。原scaler由train1/2各前196608点、共393216点
拟合。raw标准差严格定义为 `sqrt(scaler.var_)`（ddof0），标准化输入中的剂量为
`3*sqrt(var_)/scale_`。不把scaler.scale_无条件当标准差，也不重新拟合scaler。
零方差/float32舍入后零剂量案例保留，不更换通道。记录raw/标准化请求剂量、实际
浮点剂量和是否非零。15目标输入全部精确不变，原29:50零padding保持零。

从原float32 fit缓存提取四命令最小/最大值，记录注入段超出该统计范围的比例；
它不是物理允许区间证明。单条数字遥测失真并不模拟实际执行器动作或完整闭环攻击。
局部区间扰动避免整窗平移的own-RevIN恒等式，但保留原归一化所有其它行为。

共2period×2stream×8window×4command×2sign = **256个案例**。每个案例计另一真实
6节点组的4个目标，得到**1024条target-case响应**，每period/stream256条。保存32个
clean输入及预测、256个corrupt预测/残差/mask；全部案例及目标响应表都保留，
包括零剂量。64例/period/stream共享背景，不能作为独立训练重复计算统计显著性。

## 固定入口gate

每个目标的分母为原reference、推理base2021保存的calibration1/2全65536点残差的
pooled RMSE；两个流共享此固定分母，无重新校准、无epsilon下限。非有限或非正
分母使运行FAILED，不删除目标。全窗响应：

`ratio = RMS_2048(pred_corrupt - pred_clean) / original_calibration_RMSE_target`。

同时保存前768、注入512、后768点的未归一化RMS；主gate只用全2048点。
每个period/stream需至少64/256（25%）条响应ratio≥0.10，且TC、LC_FC两个来源组
各有至少一条实际非零剂量命令。**四个period/stream均通过**才输出
`ELIGIBLE_FOR_SEPARATE_TRAINING_REVIEW`；否则为科学`STOP`。成功运行而gate失败
仍是COMPLETED，任何完整性/数值/预算失败为FAILED。上述数值是事前研究取舍，
不由本轮结果选择，不是统计显著性界限，不在见结果后降低。

即使通过，也只证明普通固定reference存在有一定幅度的跨组功能响应；闭合图零传播
本身是设计保证。后续是否训练、是否有正常预测收益和误报收益，必须另审查和冻结。
本脚本没有训练入口，不能据gate自动开三fit。

## 预算、现场与交付

固定前向数为358：32次完整val重放、38次普通/闭合/卸载检查、288次clean/corrupt
筛查。已有相同A40的inference-rng-v1实际414窗口总耗时27.83秒，原reference包含
训练外评估约5.50秒；这仅是历史测量，不保证当前I/O或容器负载。计入checkpoint
加载、两次输入哈希、状态哈希和约百MB证据写入后，300秒起始上限有合理余量。
若实际超时不偷减样本、不接着跑。不得在登录节点运行。

内部计时从Python启动起285秒触发异常，预留清理；外部watchdog在290秒TERM、
300秒KILL，硬停止GPU进程。随后只用stdlib补FAILED状态，不重启实验。每次forward
前先写last_forward输入、CPU/CUDA RNG、请求seed和checkpoint SHA；已完成背景的表
逐步保存，Python异常还保存已完成部分表及最近输出。固定模型不在失败清理时
复制1.55GB权重，原checkpoint哈希与输入/RNG定义现场；若进程被强杀，最近预写
fixture仍保留。当前目录永不自动续跑。

完成时保存图矩阵/证书、剂量、校准RMSE、完整正常replay、闭合数组、预测、
checks/forward_log、cases/target_responses、gate及manifest。模型state SHA前后
必须一致，全部参数grad=None且requires_grad保持；源/输入hash必须不变。manifest
记录所有非source输出hash、固定源/输入清单、环境、计数及耗时。checkpoint不入Git，
父代理在解释实际结果后提交小型证据与结论。旧官方复现、失败族和交付包均不修改。
