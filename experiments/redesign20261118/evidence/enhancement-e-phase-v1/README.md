# E-only IF and local-phase enhancement evidence

Both assigned modules completed under the final-main-gated adapter. This is a two-module acceptance, not the final enhancement package: the physical-prior module and root assembly are separate. No scientific producer, source rule, threshold choice, frozen main artifact or previous synthetic-replay result was changed. There were no failed or retried experiment jobs and no new synthetic neural fits.

The final main receipt is SHA256 `92ec410c60994cccdc1fd46adff4ad93c7f2818c5f2340165ea6833a1f512523`. Enhancement freeze SHA is `1582d9f4283de38f9b406df69fc2436858ad6b8019af9b7c7b86142ba2313fd4`; command plan SHA is `525f2e831f09d52e29eec432a02b924b1f11136c83b535504ab20a0eebe3f56d`. Public freeze evidence is in `../enhancement-freeze-v1/`; it is referenced here rather than copied again. The source freeze was committed at `1b618a8`; E-only attack's outer job started at evidence-only HEAD `a004c3a`, with the frozen source hashes unchanged.

`selection/enhancement-e-phase-v1/` retains preflight, pre-submission intents, tsp responses, predecessor acceptance and final acceptance. Each compute command was a direct child of `job.py`, used its matching `--job-name`, and invoked `enhancement_control run`. No producer command was executed directly. The queues remained GPU1 S4 and CPU S2, with one slot per task and two configured CPU threads. GPU1 was shared with the existing physical pilot; its runtime is not exclusive physical-GPU time.

| Stage | Queue / tsp ID | Outer job wall seconds | Adapter subprocess interval seconds | Result |
|---|---|---:|---:|---|
| e-fit | CPU / 33 | 69.858 | 13.709 | COMPLETED, exit 0 |
| local-phase | GPU1 / 206 | 109.084 | 52.704 | COMPLETED, exit 0 |
| e-attack | CPU / 35 | 72.475 | 72.230 | COMPLETED, exit 0 |

The intervals have different gate placement: e-fit/local-phase authenticate the main package before the adapter timer, whereas e-attack delegates the full artifact barrier to the timed producer. These are execution records, not isolated algorithm latency measurements. Native, adapter and outer-job completion were separately authenticated. e-attack was submitted only after the complete e-fit artifact and job barrier passed.

## E-only IF

The three frozen added fields alone use the existing fit scaler, all 343,438 normal fit rows, 300 trees and max_samples=256, independently for seeds 2021/3021/4021. Complete calibration report counts are 857 at R128 and 428 at R256, selecting the predeclared shared report q95. No hyperparameter selection or target localization was introduced. All three seeds' predictions were saved before label/event access. Verified outputs contain 36 prediction products, 12 point metric rows, 156 point-event rows, 144 report metric rows and 1,872 report-event rows. Bulk prediction products and three model files remain remote, with hashes preserved in native and adapter manifests.

| Seed | test1 AP | test2 AP | Equal-record AP | Native point-q99 detected / 52 |
|---|---:|---:|---:|---:|
| 2021 | 0.062317351 | 0.031468932 | 0.046893142 | 0 / 52 |
| 3021 | 0.046880749 | 0.031117303 | 0.038999026 | 0 / 52 |
| 4021 | 0.044195108 | 0.032000891 | 0.038098000 | 0 / 52 |

The producer's equal-record mean AP is **0.041330056 ± 0.004838792 sample SD** across the three seeds. All three seeds detect zero events at native point q99. Under primary report q95, each seed has 1/52 timely events at R128 and 0/52 at R256; these are different thresholds from the native point protocol. Normal burden and all adverse/zero outcomes remain in the complete raw tables. For example, R128 normal positive-report fractions span 1.93–2.13% on train3 and 7.83–8.86% on train4 across seeds. This is weak standalone predictive utility in this setting, not a causal conclusion about E or a target-residual localization result.

## Historical replay and local phase

The fresh replay uses the original 18 archived fits, all with 1,280 updates, and performs zero new fits. Its archived source/model/data audit passes, all 828 numerical checks pass, all original score arrays are recomputed, and 126/126 prediction digests are bit-exact. Archived-threshold alarm decisions remain unchanged. The previous `synthetic-replay-v1/manifest.json` still has SHA `d4e45c7e260d1389db60a6fe7cdf8492bf66a2d7f221ed663d3956ef6310ddf2`.

The phase block contains the complete 45°/180° × 32/128-point × three-condition × two-arm × three-replicate primary grid: 72 primary neural cells. Including all fixed forms and classical methods gives 432 raw metric rows and 144 existing summary rows. All 36 construction rows are retained. The nine 180°/128-point construction checks have start index zero and maximum sign-flip discrepancy 2.384185791015625e-07, below the unchanged 1e-5 tolerance. All thresholds are the original normal q95, with `threshold_refit=False`; no threshold was chosen from phase outcomes.

The table below copies the producer's all4 JOINT means/sample SDs. Raw seed values are in `enhancement-v1/local-phase-replay/local_phase/metrics.csv`; all forms/baselines remain present. No new statistical test or selection is applied.

| Condition | Phase / duration | Visible AP, mean ± sample SD | Hidden AP, mean ± sample SD |
|---|---|---:|---:|
| positive | 45° / 32 | 0.643438 ± 0.012140 | 0.567376 ± 0.006668 |
| positive | 180° / 32 | 0.969525 ± 0.006736 | 0.895594 ± 0.019101 |
| positive | 45° / 128 | 0.582613 ± 0.009165 | 0.775779 ± 0.024554 |
| positive | 180° / 128 | 0.821267 ± 0.049108 | 0.999984 ± 0.000026 |
| negative | 45° / 32 | 0.614697 ± 0.072483 | 0.604636 ± 0.012886 |
| negative | 180° / 32 | 0.913834 ± 0.063728 | 0.955493 ± 0.016707 |
| negative | 45° / 128 | 0.513728 ± 0.012720 | 0.868364 ± 0.022397 |
| negative | 180° / 128 | 0.631495 ± 0.077176 | 1.000000 ± 0.000000 |
| mixed | 45° / 32 | 0.604313 ± 0.059123 | 0.595287 ± 0.008385 |
| mixed | 180° / 32 | 0.904561 ± 0.062588 | 0.944767 ± 0.015074 |
| mixed | 45° / 128 | 0.507814 ± 0.005484 | 0.847896 ± 0.024443 |
| mixed | 180° / 128 | 0.501344 ± 0.001816 | 1.000000 ± 0.000000 |

Hidden access does not dominate every perturbation. At 45°/32 points the visible arm has the higher mean AP in all three conditions; at 180°/32 points it also has the higher positive-condition mean. The full-window hidden advantage is much stronger. Local switching can change boundary behavior and spectral magnitudes, so the short perturbations are not claimed to preserve the global spectrum. These are known-generator sensitivity results, distinct from HAI TIME performance and the new physical-prior experiment.

## Original plots and archive integrity

The following are original producer outputs, not replotted copies; their input CSVs are archived alongside them:

- `enhancement-v1/local-phase-replay/local_phase/phase_sensitivity.png`
- `enhancement-v1/local-phase-replay/local_phase/phase_sensitivity.pdf`
- `enhancement-v1/local-phase-replay/synthetic_replay.png`
- `enhancement-v1/local-phase-replay/synthetic_replay.pdf`

Root performs visual QA separately; this README records numerical/artifact acceptance only. `evidence_manifest.json` authenticates 64 original files (3,373,723 bytes), including the unmodified remote archive inventory. Every transferred file was checked for size and SHA256. Arrays, model weights and model.joblib files were not copied. The archive contains every native JSON/CSV from both modules, all four plot files, all three completed jobs and adapter runs, and the durable submission/acceptance records. `selection/enhancement-e-phase-v1/complete-acceptance.json` lists the 153 authenticated remote output/job artifacts, including products intentionally left remote. The final enhancement package remains root-owned and waits for the physical-prior component.
