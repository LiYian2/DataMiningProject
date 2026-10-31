# When Channel Relationships Become Useful Alarms: A Controlled Study of CATCH

AIAA3111: Introduction to Data Mining · Group 23 · Research report draft

<!-- members -->

**AI-assisted draft, 31 October 2026; member verification, rewriting and approval pending.**

## 1. Introduction

Industrial systems record physical measurements and internal controller signals. Extra channels could reveal abnormal relationships, duplicate existing measurements, or describe a changing normal state. Our proposal asks whether CATCH's frequency-dependent channel relationships can use these observations to improve anomaly detection and variable localization.

CATCH learns channel relationships within frequency patches and reconstructs a multivariate time series [1]. Its architecture motivates a concrete question: **does an additional observation provide useful anomaly evidence, rather than merely improving normal reconstruction?** We investigate this question through SWaT reproduction and paired HAI/HAIEnd observations. HAI and HAIEnd describe the same experiments; they do not supply two independent tests of generalization.

Three observations shaped the investigation. Published-metric reproduction did not ensure operational reliability. Additional telemetry could improve normal prediction without sustained attack response. Variable ranking and timely score availability required separate evaluation. We therefore distinguish these outcomes, following prior work separating models, scoring and diagnosis [2].

Our contributions are an auditable reproduction and failure diagnosis; controlled information, relationship and prior experiments; and evaluation connecting detection to inspection and normal changes. Positive findings include a verified numerical repair and better retrieval for a fixed leave-one-variable-out predictor. Other candidates fail their declared conditions. The contribution is controlled empirical evidence, not a new state-of-the-art detector.

## 2. Problem Formulation

Let X contain time-indexed observations, T a fixed set of target variables, and E optional context. A model produces target predictions and residuals r(t,j) = X(t,j) − prediction(t,j). A score s(t) defines an alarm a(t) = 1[s(t) > q99], where q99 is frozen using normal calibration data. Labels are used for evaluation, not threshold selection.

We distinguish pointwise average precision (AP), event detection, internal alarm coverage, joint detection-and-target retrieval, normal false-alarm burden and score availability. An event with one alarming sample is detected, but may have almost no internal coverage. Retrieval success includes missed events in its denominator. A ranked directly named variable is an inspection lead; it is not verified physical root cause.

<!-- pagebreak -->

## 3. Methodology

### Independent comparisons and fixed information paths

SWaT reproductions remain separate. Extensions fix targets and normal-only preprocessing/calibration; they are not one combined model. Frequency residual scoring differs from frequency-specific relationship learning.

HAI uses 15 boiler targets (T15), 14 controls and 21 extra slots. Real context supplies HAIEnd signals; copy duplicates targets; zero leaves slots empty. The C3/M6 comparisons retain 50 slots and the original 29 inputs. Frequency-specific, shared and independent masks test relationship assumptions. Equal dimensions and nominal parameters need not give equal effective capacity.

Baselines are standardized PCA reconstruction (95% training variance) and Isolation Forest (100 trees, 256 samples/tree). LOO29 ridge predicts each target from the other 28 variables; target exclusion and residual diagnosis have prior art [2,8]. Its capacity and information path differ from CATCH, limiting component-level attribution. Fit-RMS uses r(t,j)² / mean_fit(r(j)²), with the uncentered second moment fixed on normal training data. It changes rankings, not alarms.

## 4. Experiments

### Dataset

SWaT uses the upstream 51-channel processed file. HAI/HAIEnd 23.05 features join on unique one-second timestamps at a pinned official revision [3,4]. Context follows normal-only audits. Test2 labels preserve audited row order with minute-precision timestamps; sub-minute order is not independently certified. Event timing is conditional on this mapping.

| Evaluation support | Normal data | Attack evaluation |
|---|---|---|
| SWaT reproduction/common comparison | 396,000 fit points; 98,304 common calibration points | 448,512 common scored points; 35 positive-label runs |
| HAI controlled extensions | 393,216 fit; 65,536 validation; 65,536 calibration points across train1/2 | test1: 53,248; test2: 229,376 point prefixes; 52 events |
| HAI normal transfer | First complete 196,608 points of train4; 54.61 h | No attack labels; fixed digital perturbations evaluated separately |

### Experimental Setup

HAI fit, validation and calibration intervals are separated by 2,048-point gaps; windows never cross records. Controlled R50 fits use 2,048-point windows, batch 32, 12 epochs and 1,152 updates. The loss is T15-only reconstruction MSE plus 0.005 times the original all-50-token contrastive term. Main-network and mask Adam optimizers update every batch, at rates 10⁻⁴ and 10⁻⁵. This controlled training contract differs from the official bi-level schedule. Checkpoints minimize normal validation MSE; each arm uses pooled-normal q99 and strict inequality. SWaT checkpoint selection and calibration overlap. We report average precision, unadjusted metrics and complete denominators, avoiding point adjustment [5]. Both HAI attack records are now development evidence, not unseen tests.

<!-- pagebreak -->

### Results and Analysis: Reproduction before improvement

![Figure 1. SWaT reproduction and operational comparison answer different questions. The released score profile gives ROC-AUC, and the label profile gives affiliation F1; each shows seeds 2021–2023 and the recorded paper reference. The lower panels use a common scored prefix and normal q99 calibration. PCA is one deterministic fit; IF denotes Isolation Forest.](figures/overview-swat-report.png)

Published-protocol score ROC-AUC is 0.34666 ± 0.00123 and label affiliation F1 is 0.73798 ± 0.01598, versus paper references 0.345 and 0.755 [1]. These are three-seed means and sample SD. The label procedure uses the test score distribution, although not labels; it differs from normal-only thresholding.

Under common calibration, seed-2021 CATCH-score has AP 0.163 and normal FPR 1.76%; PCA has AP 0.717/FPR 71.45%, and Isolation Forest 0.729/5.11%. Better ranking does not establish useful alarms. These classical baselines differ from the paper's wrappers.

The longest label run contains 65.73% of positive points and many individually constant channels; the longest full-row repeat is only three points. With matched masks, a constant full-window shift leaves normalized content unchanged and shifts the restored prediction equally, preserving residuals through non-affine RevIN [6]. This mechanism does not explain every miss.

Disabling RevIN exposed sigmoid/log-odds saturation during training. Saved model/input/RNG replay verified equivalent logits [a, −a] as a repair. Within the repaired matched pair, disabling RevIN raises AP 0.161→0.720 but FPR 1.78%→66.31%; fixed fusions also have high FPR. This is a tradeoff, not an accepted improvement. A separate 4,096-window failure remains unresolved, and window length changes parameter count.

<!-- pagebreak -->

### What do additional observations contribute?

![Figure 2. Information and relationship controls. The first panel audits an early 21-field set using the existing 29 inputs across five normal periods: 18 fields achieve R² above 0.99 throughout. The remaining three are not the later real3 fields. The lower panels show M6 TIME-score real3-minus-zero AP and event-macro coverage changes in percentage points, separately by record and mask. M6 is a matched single-training-seed experiment (2021); thresholds follow each arm's own normal q99 rule.](figures/overview-hai-report.png)

An early audit found 18/21 controller fields almost predictable from existing observations. A separate study selected later real3 context: pressure DM-PWIT-03, heater command DM-HT01-D and return temperature DM-TWIT-04. These are not the three early exceptions, nor certified independent sensors.

Selected context reduces normal TIT01 ridge MSE by approximately 42–75%, while train3 FPR rises 0.28%→2.60%. Normal prediction and detection utility differ.

M6 frequency relationships give TIME AP changes of +0.358/+0.137 percentage points on test1/test2, but coverage changes of +0.170/−0.128 points. One extra event hit covers only 1/128 points, also hit by the copy control. These single-seed results do not establish sustained benefit, equivalence or general failure of channel relationships.


<!-- pagebreak -->

### Relationship interaction, structural priors and mechanism controls

![Figure 3. C3 paired training repetitions, primary TIME score. Each metric uses the real−copy difference under frequency minus shared relationships. Points are individual seeds; diamonds/bars show mean±sample SD, not confidence intervals. Percentage-point axes retain separate test records.](../../experiments/repeatability/figures/paired-interaction.png)

C3 estimates I = (frequency-real − frequency-copy) − (shared-real − shared-copy), separately by metric and record. It tests real3 versus copied information, unlike M6 real−zero. Eight new fits add seeds 3021/4021 to 2021; every cell completes 1,152 updates, with paired training randomness within each seed and fixed evaluation randomness.

On the 0–1 AP scale, TIME mean±sample SD is **+0.000225±0.001165** for test1 and **+0.000654±0.000684** for test2. Both records have two positive and one negative seed interaction. This describes training variation, not significance, equivalence or fresh attack confirmation.

The result is not uniformly negative: test1 coverage interaction is positive in all seeds, averaging **+0.5188 percentage points**. Yet its false-alarm-episode interaction is also positive in all seeds (**+0.5253/h**, unfavorable). Test2 coverage averages +0.0055 points with mixed signs. These are interactions, not absolute real-context changes. Appendix H reports every seed and secondary outcomes.

Other controls retain separate limits. Strict blocking addresses attention semantics; content/state candidates fail declared conditions. The soft-loop prior fails 8/16 conditions with only −0.0197-point pooled expected-density change over 342 known edges. Its mild intervention does not refute process knowledge (Appendix E).

<!-- pagebreak -->

### From detection to variable inspection

![Figure 4. A102, the earliest eligible event, fixed seed 2021. Predictions use the original fit-SD scale; scores are divided by their frozen thresholds. Gray shading is evaluation annotation. t is the first in-event positive score sample; q is its availability time.](figures/case-A102-report.png)

Keeping all three saved CATCH alarm vectors fixed, each detects 34/52 events, but only 2/52 receive their first positive score before the event ends. Across all 13 partially annotated events, sample-time joint Top1 is 0/13 for CATCH raw, 1/13 for LOO raw and 3/13 for LOO fit-RMS in every seed. At report time, fit-RMS gives 2/13; requiring availability before event end leaves 1/13. These differ from LOO's own-alarm 7/13 result because the retrieval times differ. Alarms and thresholds are unchanged.

A102 lasts 199 seconds. CATCH follows the low pressure observation while LOO predicts a rise. The first positive sample is at +50 seconds, but becomes available at +443 seconds. CATCH/LOO-fit-RMS target ranks are 6/1 at the sample and 5/13 at reporting. A retrospective inspection gain arrives too late here. Metadata selected this case and the longest eligible event A233 (Appendix F); neither provides new confirmation or physical root-cause truth.

<!-- pagebreak -->

### Normal operating changes expose a practical limit

![Figure 5. PCV02 over the complete 54.61-hour normal prefix. Disjoint 60-second display bins retain observed mean/range and predicted mean in valve-position percent. Metrics use full-resolution data and all eight equal blocks. The rise in FPR accompanies model bias; it does not establish the physical cause.](figures/normal-pcv02-report.png)

The first frozen train4 confirmation is decisive for deployment claims. All weights, scalers, thresholds and ranking geometry remain unchanged. LOO's normal point FPR is 25.12%, failing the prespecified ≤2% condition; CATCH seed 2021 gives 1.05%. LOO produces fewer contiguous alarm episodes per hour (3.41 versus 4.89), because some alarms persist much longer. Episode count cannot substitute for time spent in false alarm.

PCV02 accounts for 90.94% of LOO false-alarm residual energy. In the final two of eight equal blocks, its observed mean increases to approximately 12.26–12.27%, whereas predicted means are 11.86% and 11.77%. The signed errors of 0.405 and 0.503 percentage points coincide with 97.59% and 100% block FPR. Squared mean bias accounts for 96.57% and 99.64% of this channel's block MSE. Earlier opposite errors cancel in the full-record mean, concealing the local failure.

This descriptive case reconstructs original units from saved outputs and exactly reproduces all 120 target-by-block and 16 detector-by-block historical rows. No channel is removed, prediction recentered or threshold changed. It explains model error without identifying why the physical plant changed or introducing a newly fitted method.

Normal burden also changes the interpretation of perturbation coverage. LOO's 26.90% mean internal coverage contains 25.00% coverage already present on the paired clean background; newly alarming coverage is only 2.066%. Better fit-RMS retrieval does not change these alarms or repair this failed transfer. This is why useful inspection and a reliable detector must remain separate conclusions.

<!-- pagebreak -->

### When is an apparent detection available?

An offline 2,048-point CATCH window at 1 Hz may require approximately 34 minutes of observations. A score assigned to sample t becomes available no earlier than its window end q; q − t is a lower bound on delay, ignoring compute and transport. Under the original support, only 2 of 52 events can receive their first positive sample's score before the event ends. This timely-event count is an optimistic upper bound under the audited label mapping.

We therefore froze one historical-window screen: keep the same weights, use the latest 2,048 observations every 128 seconds, emit the latest 128 scores, and recalibrate only on the original normal calibration periods. All methods share a 1,920-point warmup; A101 lies fully inside it and remains a miss in the 52-event denominator.

| Common warmup evaluation | Offline CATCH | Report-128 CATCH | LOO29 |
|---|---:|---:|---:|
| Detected events / 52 | 33 | 35 | 22 |
| Available before event end / 52 | 2 | 25 | 22 |
| Mean internal coverage | 33.60% | 33.65% | 15.18% |
| Raw first-alarm joint Top1 / 13 | 0 | 1 | 5 |

The timing improvement is substantial, but its cost prevents promotion. Test1/test2 AP falls from 0.3573/0.3190 to 0.3228/0.2740; validation1 FPR reaches 2.6184%, failing the 2% condition. The screen remains STOP. It requires approximately 16 times as many window evaluations, and still adds up to 127 seconds of report batching. It is not a measured real-time deployment. Train4 was already observed for this later screen and is not a second fresh confirmation.

## 5. Conclusion and Limitations

Additional industrial observations can improve normal prediction, but their frequency-specific use did not provide a consistent advantage across AP, coverage and false-alarm burden. C3's positive test1 coverage interaction coexists with variable AP and unfavorable episode interactions. Normalization, target access, information redundancy, residual scale and the reporting clock each change what an apparent anomaly result means.

The useful improvement is narrower and measurable: fixed residual scaling improves some joint variable-retrieval outcomes. It does not repair normal-transfer failures or prove a physical source. A shorter report interval improves timely event availability, while losing AP and failing a normal-FPR condition. These positive and negative findings connect the proposal's detection, localization and operational questions without pretending that they form one accepted model.

The study is limited by paired HAI views, partial target annotation, observed attack records, digital rather than process-executed perturbations, unequal cross-model information paths, and reduced proposal grids. Three C3 seeds quantify limited training variation; fixed-alarm cases clarify inspection versus timing. Neither creates fresh attack evidence. Future work should secure a genuinely new normal regime and a credible intervention protocol after freezing the method; further tuning on these attacks would not resolve the main limitation.

<!-- pagebreak -->

## 6. Disclosures

### External Collaborators

Names and IDs follow the Group 23 proposal: Boyi Zhang (50013590), Enji Xiong (50012443), Weifeng Chen (50013332) and Weiran Chen (50026341). Members must document actual implementation, analysis, writing and review contributions. Upstream code and datasets are external resources; this draft does not certify human contribution records.

### AIGC Use

An OpenAI Codex assistant and delegated agents assisted with implementation, experiment orchestration, literature checking, diagnosis, evidence summaries, figures and these drafts under the user's directions. Protocols, source, job records, failures and manifests support checking; they do not replace students' understanding or verification.

The course notice prohibits directly submitting AI-generated work as members' completed work. This is an editable preparation artifact: members must inspect evidence, rerun an agreed workflow, correct and rewrite the account, verify references and record their contributions. Human review, independent reproduction and final approval are not claimed.

## References

[1] X. Wu et al. CATCH: Channel-Aware Multivariate Time Series Anomaly Detection via Frequency Patching. ICLR, 2025; arXiv revision v5, 2026. https://arxiv.org/abs/2410.12261v5. Official code: https://github.com/decisionintelligence/CATCH.

[2] A. Garg et al. An Evaluation of Anomaly Detection and Diagnosis in Multivariate Time Series. IEEE Transactions on Neural Networks and Learning Systems, 33(6):2508–2517, 2022. https://doi.org/10.1109/TNNLS.2021.3105827. Author manuscript: https://arxiv.org/abs/2109.11428.

[3] SUTD iTrust. Secure Water Treatment (SWaT) dataset characteristics. https://www.sutd.edu.sg/itrust/itrust-labs/datasets/dataset-characteristics/swat/. The project evaluates the upstream CATCH processed file; positive-label runs are not equated with original physical attack scenarios.

[4] HAI Dataset. HAI 23.05 and HAIEnd 23.05, official repository and technical details. Pinned revision 2a814cebc9a66b06c9e5cd545e2d72e65d383737. https://github.com/icsdataset/hai/tree/2a814cebc9a66b06c9e5cd545e2d72e65d383737.

[5] S. Kim et al. Towards a Rigorous Evaluation of Time-Series Anomaly Detection. AAAI, 2022. https://doi.org/10.1609/aaai.v36i7.20680. Author manuscript: https://arxiv.org/abs/2109.05257.

[6] T. Kim et al. Reversible Instance Normalization for Accurate Time-Series Forecasting against Distribution Shift. ICLR, 2022. https://openreview.net/forum?id=cGDAkQo1C0p.

[7] A. Deng and B. Hooi. Graph Neural Network-Based Anomaly Detection in Multivariate Time Series. AAAI, 2021. https://doi.org/10.1609/aaai.v35i5.16523. Author manuscript: https://arxiv.org/abs/2106.06947.

[8] J. Farber and A. Al Rashdan. Unsupervised Process Anomaly Detection and Identification Using the Leave-One-Variable-Out Approach. Sensors, 25(7):2098, 2025. https://doi.org/10.3390/s25072098.

<!-- pagebreak -->

## Appendix

### A. Claim-to-evidence navigation

Paths below are relative to the repository root. They identify protocols and small, versioned evidence; large arrays and neural weights remain in the documented remote archives. A directory of results is not a new dataset or an independent replication.

| Claim or comparison | Primary repository entry | Scope note |
|---|---|---|
| SWaT published and common protocols | `experiments/swat/README.md`; `experiments/swat/evidence/README.md` | Score/label settings differ; PCA fit is deterministic |
| Numerical, window and fusion diagnostics | `experiments/CONTINUATION.before-proposal-extension.md`; `experiments/fusion/PROTOCOL.md` | Full-run non-finite replay supports one repair; 4096 failure unresolved |
| Early context, constants and semantics | `experiments/context/RESULTS_AND_NEXT_STEPS.md`; `experiments/relations/RESULTS.md` | The early 21 fields differ from later real3 |
| C3 historical four-cell comparison | `experiments/evidence_paths/FACTORIAL_PROTOCOL.md`; `FACTORIAL_EVALUATION.md` in that directory | Real−copy, one original training seed |
| M6 information/relationship controls | `experiments/completion/MASK_PROTOCOL.md`; `reports/course/evidence/overview-README.md` | Real−zero and three mask types; seed 2021 |
| Paired C3 repetition | `experiments/repeatability/PROTOCOL.md`; `evidence/evaluation-v1/summary/` in that directory | Three paired training seeds; real−copy interaction, observed records |
| Content/statistics and state/identity controls | `experiments/evidence_paths/PATH_DIAGNOSIS.md`; `experiments/state_identity/RESULTS.md` | Failed candidates retained; objective differences disclosed |
| Soft loop and prior controls | `experiments/completion/LOOP_PROTOCOL.md`; `LOOP_FINDINGS.md` in that directory | Main and weak strengths; no broad strength search |
| Target ranking and weak perturbations | `experiments/next19/RESULTS.md`; `experiments/triage/RESULTS.md` | Whole-event and first-alarm estimates differ |
| Normal transfer and drift | `experiments/triage/DIAGNOSIS.md`; `evidence/drift-companion/` in that directory | All eight blocks; descriptive model bias |
| Availability and historical windows | `experiments/triage/OBSERVATION_TIMING.md`; `STREAM_PROTOCOL.md` in that directory | Common warmup; report128 remains STOP |
| Fixed-alarm readout and case figures | `experiments/inspection_cases/PROTOCOL.md`; `evidence/cpu-v2/` in that directory | Completed saved-output analysis; no refitting or detector change |
| Portable reproduction and limitations | `experiments/completion/DELIVERY.md`; `DELIVERY_VERIFICATION.json` in that directory | Exact replay is narrower than independent human replication |

### B. Reproducibility and scope ledger

Source and protocol are frozen before jobs; small results, checks, manifests and failure records are committed afterward. Bulk failure checkpoints and arrays remain in the documented archives. The modern runtime uses Python 3.13 and PyTorch 2.13. A fresh fixed-reference training path passed 314 exact checks; a saved attack replay passed 16 reference checks and reproduced four CSVs byte for byte. A portable 3,010-file capsule reproduced 41 outputs byte for byte. Parent and CATCH Git history were actually restored and checked. These are valuable integrity checks within the recorded environment, not proof of portability to arbitrary hardware or of human independent reproduction.

HAI reference seeds 2021, 3021 and 4021 are not the same experiment as SWaT seeds 2021, 2022 and 2023. Neither set supplies uncertainty for every extension. C3 now has its own completed four-cell training repetitions at 2021/3021/4021, distinct from the ordinary reference models with those seed labels. M6 remains single-seed. Fixed-checkpoint inference-RNG sensitivity is a different source of variation. Neither events within one record nor hundreds of perturbations on four backgrounds are independent industrial trials.

The original proposal's target-only/real/copy/noise × mask grid was reduced. A valid 4,096-point SWaT window result, full SWaT relationship controls, complete certified semantic/loop mappings, a broad prior-strength grid, and three seeds for every variant are not completed. The soft-loop study does include its prespecified weaker-strength and shuffled controls. The adapted GDN baseline [7] is not an exact official GDN reproduction and has different parameters and temporal support. Additional negative scales and graph-intervention results are available under `experiments/reopen/`; they are supplementary evidence, not hidden successes.

### C. Metric definitions needed for interpretation

AP uses all scored points and needs no threshold. Original HAI attack metrics exclude the initial eight rows of each prefix; the later timing comparison uses its explicitly different common 1,920-point warmup. Normal point FPR is the fraction of labeled-normal scored points exceeding the frozen threshold. Event recall counts any overlap with an event. Macro internal coverage averages each event's fraction of alarming samples, including zero for misses. Joint Top-k requires both an alarm and an eligible directly named target in the top k; all eligible events remain in the denominator. First-alarm ranking uses trailing 64 samples and stable ties. Whole-event ranking uses the annotated interval only as an offline diagnostic. Report-before-end additionally requires the score to be available before the event ends.

False-alarm episode rates must be read with point FPR: a single long episode can be more burdensome than several short ones. Merging gaps of at most 60 seconds is a separately reported convention. Digital-probe added coverage compares each perturbed record against its paired clean background; it prevents an already alarming normal period from masquerading as a successful perturbation response.

### D. Review status before submission

The paired C3 repetition, fixed-alarm readouts and case analysis are complete; their tables retain all declared seeds, records and scores. Human review and independent member reproduction remain outstanding. Rebuild and inspect every rendered page, confirming 6–10 main pages including figures, with disclosures, references and appendix outside the count. The separate README lists required review; no member sign-off is fabricated.

### E. Additional mechanism and readout evidence

Self-input versus cross-input prediction tests whether easier reconstruction preserves useful discrepancy. Content/statistics comparisons hold selected information paths fixed; their target-specific objective differs from the full-T15 loss. State/identity candidates retain a common new token, so their zero/zero arm is not an older model relabeled. These variants fail their declared coverage or normal-error conditions. Their failures do not identify one architecture component as the sole cause of every CATCH–LOO difference.

The soft-loop family tests documented grouping, a role-preserving shuffled control, weaker strength and generic sparsity matched on pooled known-edge density. Matching one density statistic does not equalize every query or frequency patch. The physical-main arm passes normal-error and implementation conditions but fails eight sustained-response conditions. All TIME/JOINT step probes are hit, although 128-point step interiors have zero coverage after trimming both boundaries. This distinguishes a boundary response from sustained detection. No physical-loop causal topology or universal prior failure follows.

Under old real support, CATCH2021's 34 detections and LOO's 23 share 22 events; the unique counts are 12 and one. Among the 13 partially covered direct-target events, each saved CATCH reference detects 12 and LOO detects nine. First-alarm raw Top1 is 0/13 for CATCH and 5/13 for LOO; fit-RMS gives 7/13 for LOO. Whole-event ranking is separate: CATCH raw gives 1/13. Trailing 64 residual contributions do not borrow event endings, but CATCH's complete reconstruction window still contains later observations.

On 600 weak digital single-target train4 perturbations, LOO raw first-alarm joint Top1 is 19/600 and fixed fit-RMS is 69/600. These are telemetry edits on four backgrounds, not physical process attacks or independent plants. GLRT does not demonstrate an advantage over simple RMS. The completed fixed-CATCH-alarm comparison improves some inspection outcomes while holding detection fixed; it is neither score fusion nor a new holdout. Current report-time ranks can concern an already ended event, which remains in the denominator and fails before-end success.

<!-- pagebreak -->

### F. Predetermined long-event case: A233

![Figure A1. A233 is the longest of the 13 eligible events, selected by metadata before analysis. Seed 2021 is fixed. The 2,052-second event permits a report before its end, but the first in-event positive sample still waits 1,495 seconds. Shading is evaluation-only.](figures/case-A233-report.png)

A233 names P1_LIT01 and lasts 2,052 seconds. The first positive in-event sample is at its start, t = 197160; the score becomes available at q = 198655, or +1,495 seconds. CATCH also alarms before the annotated onset: t is not the start of a new alarm episode. Its event coverage is 99.76% for seed 2021, but coverage alone says nothing about ranking or when the evidence becomes available.

At t, CATCH raw, LOO raw and fit-RMS target ranks are 6, 5 and 4. At q, they are 2, 2 and 1. This is the one eligible event producing report-time fit-RMS Top1 before event end in all three saved CATCH seeds. It complements A102's late-report failure without adding an independent observation to the 13-event denominator. Neither a successful rank nor the LOO prediction discrepancy identifies physical causation.

<!-- pagebreak -->

### G. Complete fixed-alarm readout comparison

All original CATCH TIME scores, strict normal-q99 thresholds and alarm vectors remain unchanged. Seeds 2021, 3021 and 4021 each detect 34/52 events; only 2/52 have a first positive score available before event end, ignoring compute/transport. Among the 13 partly annotated events, each detects 12 and only one has a timely first score. The following triplets follow seed order 2021/3021/4021; every joint denominator is 13, including misses and late reports.

| Readout | Sample-t Top1 counts | Report-q Top1 counts | Report-q Top1 before end |
|---|---:|---:|---:|
| CATCH raw | 0 / 0 / 0 | 1 / 0 / 1 | 0 / 0 / 1 |
| LOO raw | 1 / 1 / 1 | 0 / 0 / 0 | 0 / 0 / 0 |
| LOO fit-RMS | 3 / 3 / 3 | 2 / 2 / 2 | 1 / 1 / 1 |

Sample-t readouts retrospectively rank the trailing 64 contributions ending at the first in-event positive sample. Report-q readouts use the current trailing 64 at q = floor(t/2048) × 2048 + 2047. A late event remains in the denominator. The report-clock gain concerns delayed inspection, not online early detection or reliable root cause. LOO's own-alarm raw 5/13 and fit-RMS 7/13 use different times and must not be substituted here.

The improvement is specific to Top1. At report q, fit-RMS joint Top5 is 4/13 in every seed versus 6/13 for CATCH raw; Top3 is 3/13 versus CATCH's 4/13, 3/13 and 1/13. The complete localization summary retains every k, readout and seed. A better first recommendation does not imply a better five-variable inspection list.

The CPU analysis ran no fits or model forwards and exactly reconstructed the historical 520-row event anchor, eight attack score arrays, 120 normal target-block rows and 16 burden-block rows. The first attempt failed only in figure API usage; its results were preserved. The corrected run reproduced 17 numerical files byte for byte and completed the figures. Twenty-five manifest products were verified by SHA256. This separates a rendering failure from scientific failure and leaves the original evidence intact.

<!-- pagebreak -->

### H. Paired C3 training variability and operational outcomes

C3 repeats only the fixed real3/copy3 × frequency/shared comparison. Eight new full fits supply seeds 3021/4021 alongside the historical 2021 four cells. Each completes 12 epochs and 1,152 updates; initialization, window order and training randomness are paired within a seed, while evaluation randomness remains at 2021. Normal validation selects checkpoints and each arm retains its own pooled-normal q99 threshold. No seed, score, record or stopped candidate is replaced after observing these results.

The primary TIME AP interaction uses the formula in Figure 3. Values below are on the original 0–1 AP scale, not percentages. The two records remain separate.

| Training seed or summary | test1 AP interaction | test2 AP interaction |
|---|---:|---:|
| 2021 | +0.000512115 | +0.001274204 |
| 3021 | +0.001219074 | +0.000768545 |
| 4021 | −0.001057113 | −0.000079672 |
| Mean ± sample SD | +0.000224692 ± 0.001164996 | +0.000654359 ± 0.000684123 |
| Minimum to maximum | −0.001057113 to +0.001219074 | −0.000079672 to +0.001274204 |

Each record has two positive and one negative AP interaction. Three paired training seeds describe sensitivity to training randomness; their sample SD is not a confidence interval over industrial processes. The records and annotations have already been observed. No significance, equivalence, general relationship failure or fresh-confirmation claim follows.

| TIME interaction metric | test1 mean ± sample SD | test2 mean ± sample SD |
|---|---:|---:|
| Event-macro coverage, percentage points | +0.518815 ± 0.140689 | +0.005535 ± 0.094996 |
| Normal-point FPR, percentage points | −0.005306 ± 0.076035 | +0.004073 ± 0.014545 |
| False-alarm episodes per normal hour | +0.525279 ± 0.271183 | +0.260675 ± 0.276967 |

Test1 coverage interactions are all positive, so the AP sign change must not be described as every metric failing. Its episode interactions are also all positive, which is unfavorable; test2 coverage and episode signs are mixed. An interaction is not an absolute change: for seed3021/test1, frequency-real reduces episodes versus frequency-copy by 0.1433/h, but shared-real reduces them by 0.3581/h, producing a positive 0.2149/h interaction. Normal-point FPR and episode burden can disagree.

FREQUENCY/JOINT tables remain available. Test2 FREQUENCY AP interactions are all positive (mean +0.000183484); test1 has one positive/two negative. This does not replace TIME. All 13-event TIME whole-event localization interactions are zero, without establishing identical rankings or causal truth. Per-arm metrics, normal periods and localization are in `experiments/repeatability/evidence/evaluation-v1/summary/`.
