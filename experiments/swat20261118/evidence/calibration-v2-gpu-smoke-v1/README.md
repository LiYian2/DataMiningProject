# Calibration v2: actual A40 three-epoch smoke

Both independent profile jobs and their native receipts completed with exit 0 on NVIDIA A40, two CPU threads each. These are deterministic synthetic-normal software fixtures, not SWaT fits or anomaly evaluations. Published model geometry was retained: score B32/L2048/C51 with the stable sampler; label B64/L192/C51 with the released sampler. Each ran three full epochs of ten actual full training batches and one actual full validation batch (30 model updates). The resulting native K=1 differs deliberately from formal K=100; this acceptance does not establish long-run numerical stability, convergence or scientific performance.

| Profile | Native elapsed seconds | Peak allocated GPU bytes | Parameters | Validation MSE, epochs 1 / 2 / 3 |
|---|---:|---:|---:|---|
| score stable | 36.532798 | 9,344,616,960 | 386,727,232 | 0.9868603945 / 0.9498364329 / 0.9256354570 |
| label released | 45.093419 | 14,364,215,808 | 230,106,816 | 0.9786732197 / 0.5570889115 / 0.3673754036 |

Both actual native NumPy-scalar branches reached epochs two and three, and all three JSON rows serialized with boolean `selected`. Actual main Adam step counts were 10/20/30 and nonempty mask Adam updates were 9/19/29; the first native mask step has no gradient. Actual save callbacks agreed with the selection rows, both best checkpoints were epoch three, best/terminal saved tensor states matched their live counterparts exactly, all saved tensors were finite, and the saved CPU/CUDA RNG matched the true post-training state. Native loaders and `detect_fit` were unchanged. These checks concern execution and recording, not equivalence of this short fixture to a complete training run.

The immutable training dependency commit was `f30ad35695b6f1fa930c561e93ede490affa981d`; the smoke source was introduced by `5b48903`. `MANIFEST.json` authenticates all 18 copied originals. Both wrapper/submission commands and direct-parent identities were checked; all 1,084 bound source-file entries matched local source bytes. Every native output hash, including the two checkpoints, scaler and RNG file, was also rechecked remotely. Large weights, scaler and RNG remain at the remote paths recorded in the native receipts and manifest; none were copied into Git. Elapsed time includes this diagnostic's observations and serialization and is not a production cost benchmark.
