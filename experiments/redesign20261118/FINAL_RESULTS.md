**2026-11-18 实验完成记录**

推荐增强版的45个正式实验身份均已完成：43次新训练、2个已核验历史身份。主包36个身份包括30个 HAI fit 和6个官方 SWaT 身份；物理先验再增加9次正式拟合。8次增强正常 pilot、3次 E-only CPU 拟合单列，local-phase 无新增神经网络拟合。两次被替代的2021重复尝试不计入正式身份。详见[主结果](evidence/main-final-v1/RESULTS.md)和[完成收据](evidence/main-final-v1/main-package-receipt.json)：状态为 COMPLETED，绑定3,257项产物，SHA256 为 `92ec410c60994cccdc1fd46adff4ad93c7f2818c5f2340165ea6833a1f512523`。

Q1/Q2 的 controller−copy 增益与预定交互都很小，交互跨种子或记录不稳定；frequency 下 controller−B 的平均为负，结果不支持频率掩码或隐藏目标稳定增强 controller 价值。见[图2](evidence/main-analysis-v1/figures-best/fig2_mask_factorial.png)、[图4](evidence/main-analysis-v1/figures-best/fig4_access_factorial.png)。PCA-B、LOO-B 的 AP 为0.482952、0.466105，高于普通 CATCH；结论限于本数据与这些任务。它们使用当前观测，CATCH 有窗口末端可用时刻，不能据 AP 宣称普遍替代。主 AP 对两个测试记录等权；三种子 SD 不是置信区间。接近零的 access 交互不表示隐藏目标本身影响很小：controller 的 hidden−visible 在 test1 为+0.017627，在 test2 为−0.068940，记录差异明显。

Q3 固定 B/frequency 参考下，R128/R256 及时事件数三种子均值分别为28.00/11.33（分母52）；train3/4正常新报警 episode 每小时为0.883/0.619，阳性报告占比4.598%/4.946%。两周期各用正常校准 q95，并非匹配 episode rate；本比较中，R128及时性更高，正常新 episode 率也更高。见[图5](evidence/main-analysis-v1/figures-best/fig5_timing_and_normal_burden.png)和[固定报警读出表](evidence/main-analysis-v1/figures-best/table3.md)。

[官方 Table2](evidence/official-complete-v1/table2/table2_summary.csv)保留历史2021原值与四个新结果。两个历史完整 replay 均为 DISCREPANCY，label 有1,237个判定差异；[逐身份记录](evidence/official-complete-v1/table2/table2_per_seed.csv)不隐藏差异。混合历史/当前环境的 SD 不隔离种子方差；未通过严格一致性，漂移原因也未被确证。原生 label 阈值混合 train/test 分数，并非独立正常校准。

三个[预定案例](evidence/main-cases-v1/CASE_READOUT_EVIDENCE.md)未按结果重选；[九份图件收据](evidence/main-cases-v1/cases/case_receipt.json)保留完整事件、上下文及观测/释放时钟，案例不扩大52事件或13直接标注事件的分母。[成本证据](evidence/cost-formal-array-v1/cost-summary/METHOD_COSTS.md)是隔离单窗请求测量，不等于部署延迟或整轮 GPU 小时。执行与图件检查有 AI 辅助；人类 clean-checkout 独立重放仍未完成。

**预登记增强模块**

- **物理 prior：已完成。** 8个正常 pilot 冻结 physical/shuffled 强度0.02和 generic 强度0.005；9个新正式 fit 均完成U8000。best 的等权 AP 配对差 physical−none 为−0.005180±0.006338、physical−generic 为−0.000985±0.000739，两项均三个种子为负；physical−shuffled 为−0.000304±0.000497。terminal 的三项差均接近零且符号混合，不能支持稳定的先验收益。正式模型六个 seed×checkpoint 的密度匹配误差均小于0.005，最大为0.000157112。全部种子、两记录、best/terminal、52事件和812条非对角边差异保留；软分组偏好不构成因果图恢复。见[先验完整结果](evidence/enhancement-prior-v1/summary-complete/enhancement-v1/prior/summary/RESULTS.md)、[正常选择审核](evidence/enhancement-prior-v1/NORMAL_SELECTION_REVIEW.md)和[独立结果复核](evidence/enhancement-prior-v1/PRIOR_RESULTS_REVIEW.md)。
- **E-only IF：模块已验收。** 仅用三个新增字段，以三种子、三百棵树独立正常拟合；两测试记录等权 AP 为0.041330±0.004839（样本SD）。每个种子 point-q99 均检出0/52；report-q95 在 R128/R256 分别及时1/52、0/52。R128 正常阳性报告占比的跨种子范围在 train3 为1.93–2.13%，train4 为7.83–8.86%，跨记录负担不能忽略。全部零结果及正常负担保留；仅衡量新增字段单独的预测效用，不支持物理效应或目标定位结论。见[配置、原始表与验收](evidence/enhancement-e-phase-v1/README.md)。
- **local-phase：模块已验收。** 冻结45°/180°×32/128点扰动，保留三条件、两组及三次配对重复，共72个主单元、432行原始结果。复用十八个历史模型，新增拟合0次；完整原始重放及180°整窗等价检查均通过。预定 all4/JOINT 读出中，45°32点时三条件 visible 平均 AP 均高于 hidden，但不代表普遍优势或统计显著性；三十二点局部切换会引入边界变化，不能援引整窗干预的全局频谱保持论证。沿用原正常阈值，不据结果重训或改阈值。见[完整结果与限定](evidence/enhancement-e-phase-v1/README.md)、[原始相位图](evidence/enhancement-e-phase-v1/enhancement-v1/local-phase-replay/local_phase/phase_sensitivity.png)。

最终[增强包收据](evidence/enhancement-final-v1/enhancement-v1/enhancement-package-receipt.json)为 COMPLETED、complete_enhancement_package，绑定4,083项产物及完整主包，SHA256 为 `1b6a4793105c18e2c42b37721371acec2fee6c2c1d8d32615e820667bb5c3283`。[合并增强结果](evidence/enhancement-final-v1/enhancement-v1/summary/RESULTS.md)保留不利和零结果。原始主包与增强模块均没有被改写为更有利结果。

**[资源账本](evidence/resource-ledger-v1/RESOURCE_LEDGER.md)：已完成。** 520份原生作业收据中，517份有原生时长；两次被历史模型替代的2021重复训练及账本自身运行中快照，共3份时长保持NA。没有未解释的RUNNING或未分类任务；一次失败的数据准备 `hai-prepare-v1` 及其耗时保留。GPU工作累计76.764426 worker-hours，CPU包装器累计0.579298小时（不是CPU实际消费时间）。同容器GPU0/1任务绑定区间并集分别为10.312220/13.851983小时，不代表GPU活动、独占使用或计费时长；19个Slurm GPU分配作业单列，不并入容器卡索引。10条连续预算pilot轨迹的30段包装器没有与内部producer重复计时。排队、包装器外人工操作及历史训练不在清单内；`native_duration_accounting_complete=false`明确保留缺失，不估算补齐。[账本收据](evidence/resource-ledger-v1/receipt.json)SHA256为 `cffcac8b2b9fb2275de1103f4aad8be1ff727182f79f6ef75801f68f2ef2e078`。


执行位于 `docker-16c2a40:/hpc2hdd/home/wchen330/jhspoolers/DataMiningProject-redesign-20261118`，分支 `codex/catch-redesign-20261118`；使用共享仓库 uv 环境。两张 A40 分别使用独立 tsp 队列，经测量将每卡并发提高至4个单卡任务，每任务2个CPU线程；验收测试和隔离成本测量经 hpc2 Slurm debug 完成。见[执行方法](RUNBOOK.md)、[冻结增强执行命令](ENHANCEMENT_RUNBOOK.md)及[资源核算口径](RESOURCE_LEDGER_PROTOCOL.md)。模型与大数组留在远端；原始小表、图、日志、收据及审核已归档到本目录的 evidence。[最终队列快照](evidence/campaign-terminal-v1/campaign-terminal-snapshot-v1.json)确认本轮三个专用队列均无排队或运行任务；未操作其他项目任务。
