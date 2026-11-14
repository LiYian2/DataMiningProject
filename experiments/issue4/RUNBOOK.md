# Reproduce the two comparisons

Use the project’s pinned CATCH submodule, the original locked training environment and a new checkout on the course account. In the run recorded here the checkout is `~/dm-issue4-20261114`. It uses the course account’s existing `.venv`, `dataset`, `CATCH` and verified `results` inputs in `~/dm`. Configure a fresh output location before repeating the industrial round; the scripts refuse to replace an existing fit, prediction or evaluation directory. The collected CSV/JSON tables can be reviewed directly from Git.

| Required input under the project root | Source and verification |
| --- | --- |
| `results/evidence_paths/factorial-normal-data-v1` | Normal R50 arrays with the ordered 29 base variables and the three fixed End fields. The earlier `context_factorial.py --prepare` creates this cache from paired raw HAI/End train1–3. The input and scaler hashes are in the repeatability freeze. |
| `results/evidence_paths/factorial-attacks-v1/attack_inputs` | Existing four-cell experiment’s synchronized R50 inputs; reuses the normal fit scalers. The two arrays are checked against the same freeze before prediction. |
| `results/evidence_paths/ridge-attacks-v1/test{1,2}_labels.npy` | Pinned label hashes in `experiments/operating_envelope/INPUTS.json`. The versioned event catalog must reconstruct the complete label arrays. |
| `results/relations/normal-data-2021`, `results/evidence_paths/reference-2021-v1`, `results/triage/stream128-v1` | Only required for the extra historical timing check. Anchor arrays, weights and hashes are in the triage/operating-envelope freezes. |

The synthetic study generates all data from the frozen generator. No industrial dataset is required for this part. It reuses the historical scoring, calibration and benign transformations exactly. The validation trajectory is diagnostic; only the final checkpoint is used.

Run from the checkout’s root under Slurm. Job names below do not imply job dependencies. Wait for successful completion of every fit before inference and for all predictions before evaluation. Keep training and inference on GPU allocations.

```bash
sbatch experiments/issue4/job.sh profile
sbatch experiments/issue4/job.sh synthetic-profile
sbatch --time=00:29:00 experiments/issue4/job.sh synthetic

# One fit per index, using batches that respect the account submission limit.
# 0–3 = seed 2021, 4–7 = 3021, 8–11 = 4021.
# Within each group: visible-real, visible-copy, hidden-real, hidden-copy.
sbatch --array=0-3%2 experiments/issue4/job.sh industrial fit
# Submit the other two groups identically once the queue has room.
sbatch experiments/issue4/job.sh industrial predict
sbatch -p i64m512u -n 1 -c 2 --mem=5G --time=00:05:00 \
  --wrap='.venv/bin/python -B experiments/issue4/evaluate.py'
sbatch -p i64m512u -n 1 -c 2 --mem=5G --time=00:05:00 \
  --wrap='.venv/bin/python -B experiments/issue4/audit.py industrial'
```

For the synthetic audit use `audit.py synthetic --run results/issue4/synthetic-JOBID` on a CPU allocation. For the original reporting-budget table, run `experiments/operating_envelope/replay.py --input-root . --out NEW_PATH` under the same account. For the A40 measurement use `sbatch experiments/issue4/job.sh latency`. Store Slurm receipts and per-seed tables with the run. Individual industrial checkpoints are about 1.55 GB, so the project keeps them with full arrays on the course filesystem and publishes hashes with the compact evidence.
