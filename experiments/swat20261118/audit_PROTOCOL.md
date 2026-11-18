# SWaT 6+9：独立审计合同

本轮只审计两个预先选定的模块：独立正常校准6个新fit，以及label实现桥接9个新fit、复用3个官方label身份。此文件记录设计核对和验收条件，不表示尚未生成的模型或结果已通过；审计不提交神经实验，不修改原producer或CATCH源码。

依据：11/18设计§4.2、§12及其review；11/17论文代码合同的严格attention和current-gradient alternating定义；已完成的官方mixed-source freeze、suite与Table2。原结果已知，本轮不能重新称为未见数据验证。

## 数据和官方身份

远端根目录为`/hpc2ssd/JH_DATA/spooler/wchen330/DataMiningProject-redesign-20261118`。课程归档的`dataset/anomaly_detect/data/SWAT.csv`为976,006,181字节，SHA256 `a8bad2c5f770dbd04e7ad44f58f565caf1c4fe1a68ab62d2d8625adb4d4cdceb`；不是本审计新发现的公开下载资源。

缓存`.cache/swat/features.npy`为float64、944919×51，标签为uint8、944919点。列名及顺序原样保留，包括前导空格。正常前495000点；测试后449919点，其中54621正例、35个positive label-runs。CSV日期是整数索引，小时率若采用1 Hz需明确标注假设；35个run不是经核验的攻击ID，也不使用HAI的52/13分母或定位对象。

本轮12:44 UTC的只读检查确认路径、大小、array header、manifest及官方源一致，未读array值或重复hash bulk。启动各新科学块仍应使用冻结的完整输入SHA校验。完整摘要见本目录`evidence/audit-design-v1/design_receipt.json`及`data_resources.json`。

官方freeze SHA为`199ae2d06e8aa67b2c62ece928c38b667fde6781bd612ec99fcd7b62f84d5254`；suite为`9f64499628f22b1d5d64441f98fef506923e0ec2a56a9f875951b13f6d79c909`。桥接released/released格仅复用已认证label 2021/3021/4021；2021主值仍为ADMITTED的原A800结果，不替换成A40 replay。其replay为DISCREPANCY，1237个padded decisions不同，必须显式保留。三seed描述性SD混合历史/当前环境，不能解释为仅隔离seed变化；也不能将共享seed自动等同于历史初始化或每draw随机流已逐位匹配。

## 独立正常校准6fit

使用seeds2021/3021/4021，score和label分别保留完整发布配置，不能将HAI compact配置或统一batch cap32代入label。关键差异如下；完整展开值由认证原生fit配置及脚本共同核对。

| Profile | L | Batch | 最多epochs | 训练patch/stride | auxi_lambda | score_lambda | 推断频域patch/stride |
|---|---:|---:|---:|---:|---:|---:|---:|
| score | 2048 | 32 | 3 | 256/64 | 0 | 0 | 256/32 |
| label | 192 | 64 | 5 | 8/8 | .005 | .05 | 32/1 |

Root冻结共同g=2047：fit `[0,297000)`，validation `[299047,396000)`，calibration `[398047,495000)`。窗口不跨段；scaler只fit297000点。六个checkpoint、scaler、config、源及输入身份全部冻结后才能校准；六套正常阈值全部冻结后才能test。旧396000点fit的官方checkpoint不能冒充这6个新fit。

官方EarlyStopping delta0遇相同最低验证loss会再次save，是最后一次并列最小值，不是HAI最早最小值。沿用原生正常验证与patience，不通过test选checkpoint。正常calibration q99为主、q97单列，二者来自同一已保存score数组；记录quantile算法、实际严格超阈数、calibration前/后及test前RNG状态。score仍TIME，label仍原TIME+.05×FREQ；原生单次随机forward不改为HAI八draw估计。独立数据段不等于其全部时间点相互独立。

非重叠完整窗的预期有效支持：正常cal长度96953，score96256点/尾697，label96768点/尾185；test score448512点/尾1407，label449856点/尾63。新正常校准适配不补零，分别报告有效支持及共同前缀，不把448512点前缀当成完整原记录。事件人口来自原始全test的35个label-runs，未评分尾部事件仍保留miss和coverage。需要一个短尾阳性fixture验证分母行为。

相对旧官方结果，同时改变了fit量、scaler、validation与阈值数据来源，因此差异不能唯一归因于阈值泄漏。只有同一新模型q99/q97比较保持评分不变而改变工作点；两发布profile本身配置和目标也不同。

## Label桥接9fit

矩阵为released/strict attention × released/current-gradient alternating，每格3seed；released/released的3个原身份复用，其余9个重新训练。保留原51通道、normal80/20、fit396000、label完整配置、原生评分、train+test pooled阈值、尾63补零和评价器，不称独立正常校准。原生全test支持449919点及原评价保留。

Strict仅改变attention：被屏蔽边权重精确0，允许边归一化为1，自边保留，数值有限，reconstruction-only仍可回传到mask generator；DCL使用原函数/输入，不将辅助项或采样概率一并替换。需小型确定性fixture检查正常及极端logit、对角和梯度路径。

Root确认current版本K=100跨epoch连续计数：周期开始清mask梯度，当前正常batch新forward/backward，仅mask step；随后冻结mask参数，进行K次model更新，每步新forward。满5轮30925个model steps对应310个mask steps，只有最终25步尾周期不满K；实际早停以history为准。原released按每epoch的`(i+1)%100==0`，在当前backward前更新积累的mask梯度：每轮61步，满5轮305步，epoch尾梯度可跨epoch残留。不能宣称equal mask-step预算或相同FLOPs；额外mask forward也消耗随机数，须记录实际轨迹和配对范围。

此2×2回答发布attention与当前梯度交替更新的差异，不检验HAI主模型的synchronous Adam连接，不据桥接成绩挑选主模型。保存四格完整各seed和配对factorial差值，均值/样本SD直接来自每seed差值；保留零、负结果及所有metric。

新label评价应保存最终native scores/补零decisions、3.0阈值、精确参与np.percentile的train-energy及first-test-energy数组与SHA。detect_label有三个随机pass，不能拿最终test scores冒充阈值中的first-test scores。历史原件若缺前两数组，明确仅能独立重算保存decisions的指标，不能伪称重新验证了不可取得的历史阈值输入。

## 验收与资源边界

最终审计CLI将使用`experiments.swat20261118.audit*`，在已完成门槛之后仅CPU读取认证原表/保存数组，独立重算quantiles、strict threshold decisions、有效支持、35-run事件、F1/AP/ROC-AUC、原affiliation指标及配对统计；验证所有源/输入/模型/输出SHA和native+wrapper状态、阶段先后。不会再forward模型、调整阈值或补实验。原官方affiliation实现作为被固定的指标定义使用，不以另一实现悄然替换。

历史A40实际wrapper耗时：score7.44–7.60h/fit、label10.95–11.30h/fit；peak allocated分别8.7406/13.3791GiB，host peak RSS约68.4–68.9/7.39–7.45GiB。label原生推断三进程共载时resident约5.57GB/进程，cgroup约4.04CPU、无新增throttle。这些是旧混合共载测量，不是exclusive GPU-hour或新strict/current性能保证。S4槽数不保证能同时容纳4个label训练；root按新payload预检峰值安排，保持已授权队列和2threads，不干预其他项目。

人类clean-checkout独立重放仍属于人类工作；AI源审查和数值复核不冒充该交付。
