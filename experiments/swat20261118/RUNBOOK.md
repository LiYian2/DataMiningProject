# SWaT independent calibration and label implementation bridge

This round starts on `528e1e6` after the [45-identity redesign](../redesign20261118/FINAL_RESULTS.md) and the [93-model HAI and synthetic follow-up](../optional20261118/FINAL_RESULTS.md). It executes the two SWaT modules selected on 18 November. Historical SWaT outcomes and the older threshold protocol were already known.

| Module | New fits | Reused identities | Comparison |
|---|---:|---:|---|
| Independent normal calibration | 6 | 0 | Released score and label configurations, each at seeds 2021, 3021 and 4021. Refit after splitting the normal prefix into fit, validation and calibration. Compare on common test support and keep native full-window support separately. |
| Implementation bridge | 9 | 3 | Released or strict attention crossed with the released optimizer or first-order current-gradient alternating updates. Use the official label configuration and its native evaluation. The three released/released identities come from the original table. |

The bridge addresses the two implementation choices under the published label task. The HAI study uses synchronous Adam. The 2021 reference comes from a historical training environment and its earlier full replay was discrepant. Report the baseline origin for every paired comparison and retain individual seeds.

## Execution

Use the established independent worktree on `docker-16c2a40` at `/hpc2hdd/home/wchen330/jhspoolers/DataMiningProject-redesign-20261118`, its repository uv Python, and the existing dedicated tsp sockets named `/tmp/catch-redesign-20261118-{gpu0,gpu1,cpu}.sock`. Keep data, weights, serialized scalers, RNG states and score arrays under ignored result directories on shared storage. Record checkpoint/source/result paths and SHA256. Preserve failed attempts separately and retain successful identities when retrying only a dependent stage.

The published label configuration uses length 192, batch 64 and five epochs, and score uses length 2048, batch 32 and three epochs. Historical full-profile peak allocated memory was 13.38 GiB and 8.74 GiB respectively. Start with two single-card training jobs per A40, two CPU threads per job. Inspect actual memory including device reservations, forward/backward progress and throughput before increasing concurrency. Keep workload and optimizer intact when adjusting admission. The two other active processes at preflight each accounted for 436 MiB. Only this campaign's queues and jobs are managed here.

Both scientific modules require a frozen source, protocol and config before formal fits. Their stages have separate model and evaluation barriers. The normal-calibrated module freezes thresholds before examining test outcomes. The bridge retains native train+test score percentile behavior and the padded native tail, with exact coverage and denominators reported. Four comparison cells and two calibration profiles use distinct evaluation populations and thresholds.

## Measured training concurrency

After the control fix, both cards first paired one calibration score fit with one label fit. A measured third-worker wave added a strict/current label fit to GPU0 and another calibration score fit to GPU1. With three workers both devices reached 100% utilization and used 41,446 and 35,038 MiB, respectively. Per-profile throughput normalized to the previous two-worker rates changed by +0.89% and +0.59%. The GPU0 comparison uses the native label worker as a reference for the additional strict/current worker. The brief GPU0 smoke run overlapped part of its earlier baseline. This short observation supports keeping the current wave running and admitting two heavy fits per card when it drains. It leaves headroom for epoch checkpoints. See the [per-100-step timings](evidence/execution/three-worker-comparison.json) and [admission snapshot](evidence/execution/third-worker-admission.json).

## Normal validation recorder correction

The released score sampler produced a nonfinite forward on all three seeds during epoch two. Each failure met the numerical-retry clause. The first stable attempts started from their original seeds on the same GPUs. The released label fits at seeds 2021 and 3021 then exposed a separate recording error during their second normal validation. The checkpoint selection comparison produced a NumPy boolean that the JSON writer could not encode. The official early-stopping callback had already processed the validation loss. The available best-weight files did not include the optimizer and RNG state needed to resume training.

To avoid spending further GPU time on that recorder, the three active score retries were retired after verifying their exact child processes, and the pending label-4021 job was removed before startup. All three wrappers recorded their real elapsed time and exit state. The unstarted job accrued zero worker time. The [retirement originals and hashes](evidence/calibration-v1-recorder-retirement/archive_manifest.json) retain both the before/after evidence and the calibration-v1 training records. During repair each A40 continued one valid bridge fit. The corrected calibration round uses a separately frozen package, six fresh initializations and the original normal-only split and model settings. Its score identities use the frozen numerical repair on the strength of the three preserved released failures.
