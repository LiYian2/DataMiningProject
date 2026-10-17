# Actual clean-run reproduction audit

**Verdict: PASS for the frozen seed-2021 normal-data anchor.** The completed run supports fresh raw-data preparation, 12 epochs / 1,152 CATCH updates, checkpoint selection, PCA and Isolation Forest fitting, and exact normal scoring against the historical anchors. This is now an executed reproduction, not a saved-array replay or a source-only readiness claim.

Reviewed on 2026-10-17 by the independent subagent using local small artifacts and source. No SSH, model forward, fitting, raw-data reread, or attack analysis was performed by this reviewer. The large-array and model comparisons were executed by the Slurm job; this review independently checked their implementation, coverage, recorded outputs, and the available small-file hashes.

## Run and scientific scope

- Result root: `outputs/catch-completion/results/reproduce/hai-normal-2021-v1/`.
- Slurm job: `13144565`, A40 on `gpu3-6`. The saved scheduler receipt reports `COMPLETED`, `0:0`, start `2026-10-17 13:48:28` and end `13:54:57` CST; the timestamp difference, `ElapsedRaw`, and job ledger all agree on 389 seconds. Stdout records preparation, all 12 epochs, and `Exact checks: 314 / 314`. All five preparation/run/model/comparison status files are `COMPLETED`.
- Exported root commit: `47fddc188c9d5751482dc4973ebf194995995c76`; exported CATCH submodule commit: `26ca0ae58905d133d53476fdd3f53172e8cdabf2`. The upstream CATCH base recorded in the contract is a different commit; this run must not be described as unmodified official-benchmark CATCH.
- The anchor is **R50 ordinary CATCH with fixed T15 and full reconstruction loss over all 15 targets**. It retains a 50-token layout: 15 targets + 14 existing context inputs, with 21 extra tokens zeroed at every forward. It uses the frozen frequency-mask/strict-attention research contract. It is not the P4/SI4 per-example hidden-target objective.
- PCA and Isolation Forest fit the fixed 15 targets. Their reproduction here does not establish an equal-information comparison with CATCH.

## Evidence chain

1. **Raw to prepared data.** The six recorded raw CSV hashes equal the frozen contract. The code recomputes timestamp intersections rather than loading an old alignment manifest. The three normal records have 280,799 / 291,599 / 125,999 rows. Scaling is fitted on train1 and train2 `[0, 196608)`, totaling 393,216 points. All three regenerated float32 array hashes and the scaler pickle hash match the historical inputs. The comparator also checks scaler mean, scale, variance, sample count, and feature-name order exactly.
2. **Source and initialization.** All nine recipe-file hashes match the locally reviewed source. All 12 runtime pins in the run's source ledger match the versioned runtime-source manifest. The prepared-data manifest hash links correctly into the training manifest, and both refer to the same contract hash. Literal backbone config and initial-state digest match the contract. The run records Python 3.13.16, PyTorch 2.13.0+cu126, NumPy 2.5.4, pandas 2.3.3, SciPy 1.18.1, and scikit-learn 1.9.1.
3. **Actual optimization.** The training history contains epochs 1–12 and cumulative updates 96, 192, …, 1,152. Every recorded numerical field is finite. All nine scientific history columns exactly match the old 12-row history; only its wall-clock `epoch_seconds` column is absent from the new history. The training windows and all 12 epoch permutations also match. This is evidence of fresh training, not just checkpoint loading.
4. **Selection is preserved.** The best checkpoint is epoch 11, after 1,056 updates, with validation MSE `0.019579180527321428`. Training continues through epoch 12 / 1,152 updates before reloading that selected checkpoint for scoring. Do not call the scored checkpoint the final-iteration checkpoint. The complete selected tensor state has equal keys, shapes, dtypes, tensor values, and canonical digest on both sides:

   `4c5b2e04253ea4d2e8331c00aac8e1421d00ab21d5686ee34868f5ff8fc3363e`

   The serialized checkpoint hashes also match; tensor equality is the stronger relevant check.
5. **Normal scoring and baselines.** All five normal periods are present: validation1/2, calibration1/2 (32,768 points each), and train3 (124,928 points). CATCH has 15 score-table rows; baselines have 20; each reconstruction model has 75 target-MSE rows. Keys are unique. The reviewer independently compared all four downloaded CSVs with their historical counterparts as keyed dictionaries, and independently matched the 12-row training history after excluding runtime. All agree exactly. Own pooled-calibration q99 thresholds and strict `score > threshold` decisions are preserved.

## The 314 checks are complete and nonduplicated

I independently enumerated the expected check names and verified exact set equality with the recorded 314 unique names; this is not acceptance of `all_exact` alone.

| Check family | Count |
|---|---:|
| Prepared arrays and scaler attributes | 3 + 5 |
| CATCH residual / score arrays, five periods | 20 |
| PCA residual / PCA and IF score arrays, five periods | 25 |
| Frozen thresholds | 7 |
| Columns in the four metric tables | 21 |
| Training windows and 12 epoch orders | 13 |
| Numerical training-history columns | 9 |
| Complete selected CATCH tensor state | 1 |
| PCA fitted attributes | 5 |
| IF metadata and 100 trees' nodes / values | 5 + 200 |
| **Total** | **314** |

All checks have `exact`, `same_shape`, and `same_dtype` true. The 203 checks reporting numerical maximum absolute difference all report zero. The remaining 110 have no scalar difference for strings/structured tree nodes; the checkpoint has its separate full-state equality check. No `allclose`, tolerance adjustment, threshold change, or metric substitution is used. IF exactness is observed here, including its seeds, feature order, 100 tree structures/values, and all five score arrays; it need not be excused as expected nondeterminism.

The input ledger covers 146 distinct paths, forming 73 distinct fresh-versus-anchor pairs. Of those, 69 pairs have identical file hashes. The four expected differences are the two provenance/runtime manifests, CATCH's CSV column order, and training JSON's omitted runtime column. These do not conceal scientific differences. I independently rehashed all 18 downloaded comparison-input JSON/CSV files; every hash matches the input ledger. The comparison JSON hash is:

`19da9858a3bdc97240fa95ad4a040215ba5c496a97f9f462cf83a3eea4139e35`

## Isolation and limits of the claim

`setup_clean.py` exports committed recipe/configuration, the pure mask helper, `pyproject.toml`, `uv.lock`, and the pinned CATCH `ts_benchmark` tree into a new directory. It links six raw CSVs and the disclosed existing `.venv`; it does not copy historical prepared data, results, or models. The fresh one-command wrapper refuses an existing output directory. Its preparation and training source have no historical-result loader. `clean.sbatch` runs the optional historical comparison only after the fresh wrapper succeeds.

This establishes a source-isolated, fresh-data/fresh-fit rerun in the existing numerical environment. It is not a new environment installation, an OS-level access sandbox, a separate human implementation, or a hardware/version portability test. A git/source review plus manifests is not an operating-system file-access trace. The independent reviewer did not rehash the remote raw CSVs or reload large checkpoints locally; those operations are recorded by the reviewed running tools.

The clean run does not cover attack scoring, synthetic-atlas inference, train4, other seeds, SWaT, the new mask/loop experiments, or every historical model. It supports the HAI normal anchor only. Exact selected weights and epoch summaries also do not mean every intermediate optimizer tensor was separately archived and compared. The 1,152 updates include the final epoch even though the selected model is from epoch 11.

There is no numerical repair or scientific rerun needed for this claim. Stderr contains preparation datetime deprecation warnings and upstream Crossformer syntax warnings, with no failure traceback. The initially stale job ledger has been corrected. I checked `work/remote-files/experiments/completion/receipts/13144565.json`, `CLEAN_RUN_VERIFICATION.json`, and the updated `jobs.json`: job ID, state, exit code, node, elapsed time, source revision, comparison hash, check count, selected-state digest, and selected/full training updates agree with the underlying artifacts. Receipt SHA-256: `300dcdf6b37e1e483ad1af2429065c832744449ab509fc1c3ab61ff26c5423b6`.

Suggested bounded wording: **“From six raw HAI/HAIEnd normal CSVs, a committed standalone recipe rebuilt the inputs and freshly fitted the seed-2021 R50 CATCH, PCA and Isolation Forest anchors. In the disclosed existing A40 environment, 314 exact checks reproduced the selected CATCH weights, all five-period normal residuals/scores, fitted baselines and calibration thresholds.”**
