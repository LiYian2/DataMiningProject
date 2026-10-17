# Standalone reproduction source audit

2026-10-17. Source review and small helper checks only; no SSH, raw-data analysis,
detector fit, checkpoint forward, or GPU rerun was performed here. The reviewer
implemented the new entry point; this audit supplements the parent's separate
review and does not replace the independent clean execution.

**Conclusion:** the new normal-only recipe matches the numerical contract of
`evidence_paths/reference.py` seed2021 and `relations/baselines.py`. No change to
training, inference, thresholds or data selection was needed. A real clean run
and its optional exact comparison remain necessary before claiming demonstrated
raw-to-score reproduction. The correct anchor is the existing-context research
CATCH reference, not the unmodified official paper benchmark.

## Contract comparison

| Item | Historical implementation | New entry / audit |
|---|---|---|
| Raw alignment | `tracking_common.normal_record` uses prior verified timestamp bounds; `relations.paired_normal` matches End | `prepare.py` independently intersects the six pinned raw CSVs, then checks exact counts/bounds. Full raw and prepared-array SHA256s prevent a changed alignment from reaching training. |
| Scaler | Ordered pandas DataFrame: target15 + existing14 + old End21; fit on train1/2 `[0,196608)` | Same column order, pandas fit object and rows. Thus `feature_names_in_` is retained; no NumPy-only fit loses names. Float32 conversion and NPY layout match the old preparation operation. |
| Input layout | C-contiguous float32 50-channel copy; slots29: zeroed | Same. No noise array is needed for this arm. PCA/IF fit only target15, as before. |
| Normal periods | validation1/2 `[198656,231424)`; calibration1/2 `[233472,266240)`; train3 `[0,124928)` | Identical five names, bounds and order. Each period contains complete 2048-point windows. |
| Initial state | Config loaded from old metadata, overridden to50/12epochs/batch32; seed2021; canonical digest before hooks | Literal final config is identical. New versioned digest `8813e8a6…f339c589` is asserted before training; parameters386726720. No old checkpoint or result manifest is needed. |
| CATCH hooks | `install_control(...,'frequency')` and strict exclusion immediately before softmax | Same pinned pure mask helper and same strict-attention pre-hook. This is an explicit research convention. |
| Training order | 3042 windows/epoch, stride128, batch32 with final short batch;12epochs/1152updates | Same concatenation order, epoch permutations `default_rng(2021+epoch)`, and saved order arrays. |
| Torch RNG | CPU and all visible CUDA RNGs seeded before initialization and each step; step seed2021+epoch×100000+step | Same. PCA/IF run earlier, but Torch is reset before CATCH initialization. Inference resets seed2021+record×100000+start//2048 for every window. |
| Optimization | Target15 MSE + .005×contrastive loss; Adam main1e-4/mask1e-5; no schedule; infinity gradient norm is finite check | Identical parameter grouping, operation order, objective and checkpoint selection by mean validation1/2 MSE. |
| Inference residual | Observation−output, first15; window residual tofloat64, stack toC-contiguous float32 | Same. Removed mask-density reporting consumes no RNG and does not update model parameters; it is not part of the numerical prediction path. |
| Scoring | Float64 squared residual; geometric-cover FFT256/stride32; joint=time+.05frequency | Same operations. Small 2-window/flattened fixtures matched exactly, including zero residuals. |
| Calibration | Each score's own combined-calibration q99; strict `>` | Same. No attack labels or point adjustment. |
| PCA / IF | PCA.95/full SVD and IF100trees/256samples/seed2021/n_jobs4, float32 fit matrix | Same calls, data order and dtype. No model or threshold search. |

`normal.py` sets the same four-thread OMP/OpenBLAS/MKL settings before numerical
imports and sets Torch threads4/cudnn deterministic/benchmark false before CATCH.
The locked reference environment uses scikit-learn1.9.1. Source/RNG agreement
does not prove CUDA bitwise determinism across devices or versions; the rerun
must retain any differences instead of adjusting tolerances after seeing them.

## Saved-file and table compatibility

Historical files were inspected, not inferred from their names:

- CATCH: `{period}_residuals.npy`, `{period}_{time,frequency,joint}_scores.npy`;
  `channel_mse.csv` is exactly `period,target,mse` with75 rows.
- Baselines: `pca_{period}_residuals.npy`,
  `{pca-time,pca-frequency,pca-joint,if}_{period}_scores.npy`; the same75-row
  channel-MSE schema describes PCA only. IF has no reconstruction residual.
- CATCH normal table uses `model=existing`, separate `scoring`; baseline table
  uses model names `pca-time`, `pca-frequency`, `pca-joint`, `if`. New CSV column
  order differs, but comparison pairs rows by keys and compares all columns.
- New channel MSE flattens the C-contiguous CATCH window axes before `mean(0)`;
  old code uses `mean((0,1))`. The necessary small-layout check was exactly equal.
  Raw residual and score arrays are compared separately, so table agreement
  alone cannot hide a changed reconstruction.

The comparator reads scaler means/scales/variances/counts and feature names;
all five residual/score arrays; thresholds; metrics; all twelve permutation
arrays; numerical training history; selected CATCH tensor contents; PCA state;
and IF tree state. Wall time is excluded. Serialization bytes are recorded for
provenance but are not substituted for fitted-state equality.

## Isolation Forest threading assessment

Do not assume that `n_jobs=4` makes IF scores nondeterministic. In pinned
scikit-learn1.9.1 it controls fitting; tree seeds are generated before dispatch,
and returned estimator blocks retain their order. The scoring implementation
defaults to sequential depth accumulation unless an explicit joblib context
overrides it. Neither the historical nor new script introduces that override.
Consequently exact comparison remains appropriate under the same runtime. If a
future parallel scoring context is introduced, shared floating-point depth
accumulation may occur in a different order; that is not a reason to excuse
differences in this run. Sources: [IF implementation](https://raw.githubusercontent.com/scikit-learn/scikit-learn/1.9.1/sklearn/ensemble/_iforest.py)
and [bagging seed/dispatch implementation](https://raw.githubusercontent.com/scikit-learn/scikit-learn/1.9.1/sklearn/ensemble/_bagging.py).

## Minimal patches made in this review

Only comparison/provenance/launch code changed; `prepare.py`, `normal.py` and
the three numerical JSON assets were left unchanged.

1. Checkpoint exact status now also requires matching tensor dtype/shape and
   canonical state digest. `torch.equal` value equality alone was insufficient
   for the stronger claim about complete tensor contents.
2. CSV comparison uses round-trip float parsing. Added IF sampled-feature
   order, seeds, input dimension and sample-count checks alongside all100 trees.
3. Added `run.sh NEW_OUTPUT_DIRECTORY`, refusing existing destinations and
   sequencing only preparation then training/scoring. It does not invoke the
   historical comparator. README describes this entry without claiming a run.
   Source snapshots now include `.sh` files.

All four Python files compile and `bash -n run.sh` passes. No full scientific
test was substituted for the pending clean run. Final reviewed hashes:

```text
compare.py  3b5f155ef576a4adf007ea0890fd9970f2e3eeaa6385d744f9d55b84bd8084aa
common.py   c51563b27c9c7fdee1b0455c7eea3f0cfc4db088d3b6350b495d5c759de5189c
run.sh      cd3c171b9d6c6c25556eb4f498636869aa48c39433b9c3d52ce580799fe2b2e0
README.md   e04b57ecc2976253a5dede95e54be7ffc2b3967bdb27a247bcdd3fcb0bd100ff
```

## Independence boundary

The active import chain is the new recipe, pinned `trained_mask_model.py`, and
the complete CATCH import tree. It has no dependency on old `results/`, graph
metadata, diagnostic case assets, cached labels, old status flags, or fitted
models. The versioned contract contains historical integrity anchors as literal
protocol values, not fabricated prior completion manifests. Only the explicitly
invoked optional comparator reads prior results.

The parent's planned clean directory—Git-archived recipe/helper/CATCH source,
locked environment description, six raw-file symlinks, no old results/cache—is
compatible with this entry. Reusing an explicitly disclosed `.venv` verifies a
clean data/model pipeline, not a clean environment installation. Preserve that
distinction in the final report.
