# Bounded SWaT native-inference resource probe

The six normal-calibration and six later test workers share `calibration_run.native_scores` → unchanged `CATCH.detect_score`. They use one stochastic forward per complete nonoverlapping window, all 51 channels, no optimizer and no gradient graph. The score profile is B32/L2048, stable sampler, frequency patch256/stride32, λ=0; the label profile is B64/L192, released sampler, frequency patch32/stride1, λ=.05. Native code computes the frequency criterion for **both** profiles, even when its weighted contribution is zero. The probe retains that computation.

Existing evidence does not provide an isolated current-path inference peak. The three-epoch synthetic **training** smoke records allocated peaks 9,344,616,960 bytes (score) and 14,364,215,808 bytes (label). Old official label inference has a runtime NVML snapshot around 5,566–5,568 MiB per process, but it is a point-in-time reading on `detect_label`; it is not a peak for this `detect_score` worker. Training peaks, host RSS and device aggregate occupancy are not substituted for inference process peaks.

This new resource-only entry runs exactly **three native inference batches per profile in separate processes**, with the exact published shape. It authenticates and reuses the completed synthetic training smoke's best weights, synthetic fit-only scaler and post-training RNG. No SWaT feature, label, calibration-score or attack array is opened. The three sizes are one full batch and both actual final-batch sizes: score **32/15/27**, label **64/56/39**. Two tiny native calls contain the full+calibration-tail batches, then the test-sized tail batch; all values remain synthetic. This exercises cache/FFT-plan changes that three identical full batches could miss. Keeping both tail shapes in one process can reserve more cache than the separate formal calibration/test workers. The synthetic scaler has the small smoke fit count; it is not relabeled as the formal 297000-point scaler. The model construction and CPU-held checkpoint layout follow the formal inference worker, and `detect_score` itself and its loader are unchanged. Nonrandom hooks record tensor geometry and synchronize observations after the real frequency computation.

Primary measurements are this process's PyTorch maximum allocated and reserved bytes, from before model construction through all three batches and both calls. Synchronized NVML samples retain only the current PID's memory and matching GPU metadata. Their maximum is explicitly a sampled lower bound, not a continuously measured NVML peak. Device free/total memory is separate context and is never used as a substitute for per-process memory. Receipts record Slurm job ID, CUDA visibility, GPU/UUID, driver, Torch/CUDA/cuDNN/Python, source SHA and the smoke input hashes. No allocator cap, empty-cache call, mixed precision or model/scoring optimization is applied. Observer-inclusive seconds are not a clean throughput benchmark.

Root schedules this probe; the program never submits jobs or changes queue capacity. For one allocated debug **A40**, run score and label serially as separate processes while preserving Slurm's `CUDA_VISIBLE_DEVICES`. The existing uv environment must be accessible and compatible with that node's driver. Example payload inside the allocation:

```bash
cd /hpc2hdd/home/wchen330/jhspoolers/DataMiningProject-redesign-20261118
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2
.venv/bin/python -B -m experiments.swat20261118.calibration_inference_probe \
  --profile score \
  --smoke-dir results/swat20261118/calibration-v2-gpu-smoke-score-v1 \
  --out results/swat20261118/inference-memory-score-debug-v1 --threads 2
.venv/bin/python -B -m experiments.swat20261118.calibration_inference_probe \
  --profile label \
  --smoke-dir results/swat20261118/calibration-v2-gpu-smoke-label-v1 \
  --out results/swat20261118/inference-memory-label-debug-v1 --threads 2
```

A direct invocation is accepted only within a single visible Slurm GPU allocation. Alternatively wrap each child with existing `experiments.redesign20261118.job --gpu slurm --name UNIQUE --threads 2 -- ...` and give that same `--job-name UNIQUE` to the probe. For an existing single-card tsp queue use its ordinary `job.py --gpu 0|1` wrapper and matching unique name. This module adds no queue or capacity policy. Every output directory must be fresh; failures preserve their partial observations and native receipt.

Before considering a third short inference worker, use each profile's measured `max(peak_reserved, own-PID NVML sample high-water)`, add the larger of **25% or 1 GiB** for process/runtime variation, then **2 GiB** for co-load movement. Recheck actual free memory immediately before admission, and retain at most one extra short inference worker per card. A different driver/runtime, an approaching training validation/checkpoint phase or observed growth can justify additional reserve or waiting. The rule is a conservative planning allowance, not a proof of safety or an automatic authorization. Three batches cannot certify every future CUDA allocation. Keep the existing complete-six-model and complete-normal-threshold scientific barriers unchanged.

`--cpu-fixture` uses B2/L16/C3 and tiny random weights to check both actual native loops and receipt plumbing; it never counts as A40 or full-shape evidence. The four local checks also cover source-profile geometry, headroom arithmetic, own-PID filtering and rejection of an unfinished or real-data source receipt.
