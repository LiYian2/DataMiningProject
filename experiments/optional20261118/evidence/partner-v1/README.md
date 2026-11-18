# Cross-frequency partner study: completed independent appendix

The 30-fit matrix is complete. It does **not show a practically useful frequency-mask advantage** for the tested relation changes. Both learned target-visible CATCH variants score close to the nominal altered-record fraction; a dense band-specific linear predictor and the privileged relation diagnostic recover the available relationship information. This is a bounded result for this generator, model and fixed training budget, not a statement that frequency-dependent modeling is unnecessary in general.

Source/configuration/protocol were committed in `8b3bdbbb775d75bb103de29a3fe0ee64d44d378c` before these formal fits. The detailed experiment was frozen after the main campaign and before this module's formal tests. The existing main/enhancement results remain unchanged. See the [protocol](../../partner_protocol.md) and [small preflight receipt](../../partner_preflight.json).

## Primary paired results

Five independent data/model seed pairs, three partner conditions and two learned mask variants give 30 new neural fits. All use visible-target four-channel reconstruction, L=128, 1,642,576 parameters, batch 64, eight inference draws and exactly 1,280 updates. Best is selected solely from 20 normal all-channel TIME-MSE validations; terminal is retained separately. All 30 fits and 60 named checkpoint choices were frozen before normal calibration; all 180 neural q95 thresholds were frozen before test generation.

Primary evaluation uses target 0 TIME on complete independent periodic records. It replaces 102 of 2,048 clean records with the specified 90° phase rotation (4.98046875%); it is not point AP, event recall or an online report clock. Low/high denote the first/last two active frequency bands. Entries are mean ± **sample SD** over five paired repeats, not confidence intervals or significance tests.

| Partner condition | Band | Frequency AP | Shared AP | Paired frequency − shared AP |
|---|---|---:|---:|---:|
| same | low | 0.057921 ± 0.010703 | 0.057868 ± 0.010796 | +0.000053453 ± 0.000123048 |
| same | high | 0.053164 ± 0.008585 | 0.053152 ± 0.008557 | +0.000011696 ± 0.000104854 |
| different | low | 0.057395 ± 0.008039 | 0.057280 ± 0.008065 | +0.000115620 ± 0.000209023 |
| different | high | 0.054682 ± 0.006150 | 0.054739 ± 0.006255 | -0.000056905 ± 0.000194442 |
| none | low | 0.058573 ± 0.008659 | 0.058519 ± 0.008654 | +0.000053530 ± 0.000061782 |
| none | high | 0.053207 ± 0.008974 | 0.053085 ± 0.008833 | +0.000122622 ± 0.000169710 |

The mask-increment interaction, **different minus same**, is +0.000062167 ± 0.000208609 for low and −0.000068600 ± 0.000201108 for high. Relative to none it is +0.000062089 ± 0.000175498 and −0.000179527 ± 0.000347009. These tiny mixed effects do not establish a stable or useful benefit from switching partners. The raw five differences, including negative entries, are retained in [paired_contrasts.csv](package/summary/paired_contrasts.csv); the exact descriptive summaries are in [contrast_summary.csv](package/summary/contrast_summary.csv). In none, phase rotation preserves the normal joint law: the transformation labels do not create anomaly information.

Dense band-ridge, which can use all three other channels and therefore the partner union, achieves AP 1.000000 ± 0 and recall 1 on both primary families in both same and different, in every repeat. The privileged signed-partner discrepancy does likewise. This confirms that the constructed relations contain usable information; it does not show that a frequency-varying binary graph is necessary. In none, dense ridge AP is 0.051871 ± 0.004996 (low) and 0.051851 ± 0.005148 (high); the privileged method is explicitly **NA**, not zero. Target-power AP is 0.051825 ± 0.003230 across the primary conditions/bands. See [all raw metrics](package/summary/metrics.csv) and [metric_summary.csv](package/summary/metric_summary.csv).

## Sensitivities and benign burden

Phase 45° best/TIME mean AP ranges 0.050382–0.056410. Amplitude×2 is a strong positive control: mean AP 0.996886–0.997521 and mean recall 0.998039–1.000000. FREQ/JOINT, each calibrated independently on the same normal records, retain low primary-phase mean AP (at most 0.059432); neither is promoted to the main score. The separately labeled 50% prevalence sensitivity gives primary best/TIME mean AP 0.504686–0.509877. Thus the small primary AP values are not presented solely through a favorable class balance.

Clean best/TIME mean FPR is 4.639–5.215%; benign mean FPR is 4.570–5.332%. These totals do **not** imply per-record invariance. Under the law-preserving common phase / component flip, 3.770–4.385% of all paired records switch from clean-negative to benign-positive; nuisance flips switch 0.254–0.352%. These are newly alarming fractions, not net increases in overall FPR. All values remain in [benign.csv](package/summary/benign.csv) and [benign_summary.csv](package/summary/benign_summary.csv).

Sixteen fits select 1,280, twelve select 1,216, and two select 1,152. The 60 named best/terminal candidates contain 44 distinct tensor states. Primary terminal−best mean AP differences across condition/arm/band range −0.001268 to +0.003514, which can exceed the mask contrasts here; all choices remain separate in the raw metrics. Best normal validation MSE spans 0.003709–0.004503. This low reconstruction error does not establish relation-anomaly detection or full convergence of the fixed-budget training process.

Normal calibration decomposes mean squared error into squared mean-prediction error and prediction variance; the latter contributes 0.900–1.470% of target 0 TIME on these 60 choices. Expected off-diagonal keep density stays 0.499982–0.500021. Sampled across-patch mask SD is 0.001923–0.005343 for frequency and exactly 0 for shared. These are normal diagnostics, not recovered physical edges. For the bias-free linear query generator and this sign-symmetric Gaussian law, logits change sign under signal negation and sigmoid(2logit) has population mean 0.5. This source-level symmetry helps interpret the flat mean-mask plots; it does not identify the unique cause of the detection result or imply identical per-sample masks. See [normal_calibration.csv](package/summary/normal_calibration.csv), [mask profiles](package/summary/normal_mask_profiles.csv), [training histories](package/summary/training.csv) and [fit choices](package/summary/fits.csv).

## Original figures and acceptance

- [Primary paired AP figure](package/summary/partner_results.png) ([PDF](package/summary/partner_results.pdf)): five raw dots, descriptive SD, full 0–1 AP scale and a separately magnified signed-difference panel. The dotted line marks the actual altered-record fraction.
- [All normal learning curves](package/summary/partner_learning_curves.png) ([PDF](package/summary/partner_learning_curves.pdf)): six panels and five seeds per panel. The linear scale compresses the small late errors; lower tips of some best-star markers meet/clip at the y≥0 boundary. Original files are retained; exact minima and steps are in the CSVs, and the figure is not used to claim convergence.
- [Normal expected-mask profiles](package/summary/partner_normal_masks.png) ([PDF](package/summary/partner_normal_masks.pdf)): the near-flat 0.5 non-self entries are actual results, not missing data.

[Visual QA](visual_qa.json) covers the three actual producer PNGs and records that presentation note. PDFs are original exports with authenticated bytes. No fixture image is included in this archive. Independent human replay is still pending.

The native [final optional package receipt](package/package_receipt.json) authenticates 609 artifacts. An additional [independent CPU acceptance](control/acceptance.json) loaded all 60 checkpoints, checked finite tensors and their actual state digests, checked the normal checkpoint-selection rule, and joined all 95 pipeline wrappers with their submissions and immutable controller intents. All completed with exit 0. The frozen summary independently replayed all AP with sklearn, all operating counts from saved score vectors and all q95 values from normal calibration scores. It retains 2,250 metric rows, 675 benign rows, 1,500 paired contrasts, 600 history points and 60 normal checkpoint rows. The read-only acceptance itself is a separate completed 96th wrapper, 4.349503 seconds, with no new fit or inference.

The 95 pipeline wrappers sum to 0.804314 GPU-worker hours and 0.037165 CPU-wrapper hours. These are summed process durations under shared A40 queues, not exclusive GPU time, physical GPU-active time, CPU compute time or energy; queue waiting and the separate audit are excluded. The controller never changed queue capacity or order. An initial SSH transport command failed to parse before any submission; the launch record distinguishes that administrative error from the successful unique freeze job and the completed scientific stages.

Final package SHA256: `293f5facdf6522995a1f96b3954d02883c8e15e7a928f9b98732f351e7cbecc6`.
Independent acceptance SHA256: `6632ef9efc92efb3e22b52b6c52281875b7bed51431e97e8f4d01db894a114a1`.
The original final-main identity remains `92ec410c60994cccdc1fd46adff4ad93c7f2818c5f2340165ea6833a1f512523`.

[archive_inventory.json](archive_inventory.json) lists 871 original small files (7,116,831 bytes), all rehashed after transfer, including original plots/tables, native/job/submission receipts and the resumable administrative controller. 135 bulk checkpoints/score-or-parameter arrays (417,109,928 bytes) remain at `/hpc2ssd/JH_DATA/spooler/wchen330/DataMiningProject-redesign-20261118/results/optional20261118/partner-v1`; their SHA descriptors remain in the native receipts. The local [evidence manifest](evidence_manifest.json) additionally binds the archive inventory, this report and visual QA. Nothing in this appendix replaces the older target-visibility/oracle-graph studies, industrial main package, or physical-prior enhancement.

Archive-label clarification: the original inventory’s `covered_by_package` flag also includes the independently pinned final package receipt and acceptance receipt. It therefore means membership in the transfer’s expected-hash set, not literal membership in the native package artifact list. The local evidence manifest records exact native membership separately: 474 archived native members plus 135 remote bulk members make the package’s 609 artifacts. Original inventory bytes are preserved.
