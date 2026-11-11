verdict: partial

# Target visibility result-to-claim — 2026-11-11

保留新上下文审阅者对**初始C3机理措辞**的partial；不表示主AP/召回结果未通过。审阅为C1 yes、C2 yes、C3 partial、C4 yes，明确认可下表收窄后的C3。无需为这些窄主张追加实验，本轮关闭。

| Claim | 原判 | 当前允许表述 | 主要限制 |
|---|---|---|---|
| C1：mixed检测救回 | yes / high | 在A2、真实图、共同fixed-target-statistics与预设训练/选模规则内，3个新配对seed的all4 AP均从约0.5升至1，normal-q95召回均为1 | 非native模型、等更新数、固定权重测试遮挡或工业泛化结论 |
| C2：主评分、误报与MSE | yes / high | all4主评分改善，normal/benign FPR和hidden专属新增报警门槛通过；正常MSE更高与检测更好同时出现 | 不代表FPR统计等价、零正常代价或良性逐窗不变；5%新增报警线仅适用于hidden |
| C3：自身信息机理 | partial / medium | 结果显示共同训练/选模合同中的可见性效应；描述量不独立识别自复制内部机制，旧native失败的唯一原因未判定 | gain=0及本干预下响应比≥1由隔离结构保证；历史桥接false；内部中介未分离 |
| C4：范围 | yes / high | 只报告三配对种子、单一合成机制、small模型、特权真实图的诊断 | 不声明工业泛化、LOO算法新颖性或全局收敛；也未证明这些更强主张为假 |

审阅者检查了源代码的四视图/RevIN路径、选模历史、指标、对照与审计收据，未发现own-target测试输入泄漏。hidden逐通道nuisance误差约1可解释为信息误差底，但不能将pair约0.614的全部误差也称不可约。三个sign共享配对数据关系，不是9个独立重复；四视图也不增加独立窗口数。

**历史桥接失败必须保留**：seed141111的positive visible AP=0.625966<0.9。本轮不是旧原生CATCH失败根因的唯一归因；将两臂共享归一化设置写清楚才有单因素比较意义。

**审阅与证据范围**：ARIS数值存在预检76/76 verified；本轮custom replay audit为REPLAY_VERIFIED、18,815 checks，但标准名称`EXPERIMENT_AUDIT.json`不存在，skill字段`integrity_status=unavailable`。这不等于没有审计，也不升级为独立科学复现。所有量化结论都可通过已归档原CSV检查。

**路由**：native Codex fresh context，requested `gpt-6-astra/ultra`；`actual_returned_model_identity=null`，工具未提供实际返回身份。`review_independence=same-family`、`acceptance_status=provisional`；没有经过独立跨家族或人工成员认证。原审阅JSON中requested_model为null是审阅者未自行观察路由；主调用实际请求保留在route/metadata中，不改写原响应。

完整[原审阅](evidence/review/reviewer_response.md)、[结构化原判](evidence/review/verdict.json)、[调用路由与范围](evidence/review/metadata.json)及请求已归档；本地原trace为`.aris/traces/result-to-claim/20261111_run01/`。

**下一步只保留建议**：若需要超出构造恒等式的已训函数依赖证据，可优先考虑固定hidden checkpoint、仅在target0/1 view内置乱其伙伴的预注册推断对照，重新用相应normal calibration按同一q95规则校准。它不训练，但属于新科学干预，本轮未执行；可能是OOD输入，不能证明训练后图必要性或唯一机制。若目标是连接旧原生模型，则另做归一化桥接。当前支持范围内不需要这些新实验即可写报告。
