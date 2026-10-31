# Training evidence review

**Signed:** Codex automated review agent `paired_replication`, 2026-10-31.
This is an independent check of saved run metadata, small arrays and source
logic, not student reproduction, an independent implementation, or a rerun of
training. No blocking discrepancy was found. Attack evaluation and interaction
results are outside this review.

## Completion and selection

Reviewed all eight new cells under `results/repeatability/cells/{3021,4021}`
using the downloaded `outputs/catch-20261031/repeatability` archive. The four
jobs (13429340, 13429341, 13429459, 13429460) and all cells report completion;
job elapsed times are 718.0–764.6 seconds, below the 1100-second internal cap.

Every cell has **12 epochs, 96 updates per epoch, 1152 total updates**, and
3042 fit windows per epoch. The saved windows exactly match the prescribed
train1/2 support and stride. R50, 2048-point windows, batch32, learning rates,
386,726,720 parameters and the T15 MSE + 0.005 contrastive objective agree with
the frozen setup. Saved epoch losses satisfy that objective numerically.

| Training seed | Cell | Selected epoch | Mean normal-validation MSE |
|---|---|---:|---:|
| 3021 | frequency-real | 12 | 0.0194451564 |
| 3021 | frequency-copy | 12 | 0.0194652127 |
| 3021 | shared-real | 12 | 0.0203122980 |
| 3021 | shared-copy | 12 | 0.0203273629 |
| 4021 | frequency-real | 11 | 0.0192046807 |
| 4021 | frequency-copy | 11 | 0.0192781434 |
| 4021 | shared-real | 11 | 0.0202360893 |
| 4021 | shared-copy | 11 | 0.0201690396 |

Each selected epoch independently matches the minimum of its 12 recorded
validation means, and every mean equals the average of normal validation1/2.
Seed4021 still completes epoch12. All eight selected-checkpoint replay receipts
report exact validation1 equality (maximum difference zero), and model state
digests agree before/after normal evaluation.

## Randomness and integrity

- Independently checked all **9216 training RNG records** against the declared
  `seed + epoch*100000 + step` schedule. Full CPU/CUDA pre/post-forward records
  are identical across the four cells within each seed; completed and saved
  trace files agree byte for byte and match their recorded SHA256.
- All **96 epoch-order files** match their ledger hashes and newly generated
  `default_rng(seed + epoch).permutation(3042)` arrays. The four cells share
  each order within a seed; all 12 orders differ across training seeds.
- Four cells share one initial state per seed. Initial SHA256 prefixes are
  `1408c491bb7f` (3021), `210e784feaaa` (4021), and `8813e8a6855e` (historical
  2021): all differ. Every fresh-2021 preflight receipt matches the historical
  preflight manifest, whose bytes independently match the frozen input hash.
- All four job preflights cover all four cells, report finite loss/gradient
  norm, zero blocked attention, and matched forward RNG consumption. The
  source checks shared-mask equality and T15-only reconstruction loss.
- All **77 inventory hashes**, including the repeatability freeze, match
  current files. All cell inventories agree. The adapter ledgers document
  restored globals and only the two intended evaluation-seed metadata fixes.

All numeric values in the downloaded JSON and CSV products are finite;
not-applicable empty valve-bound fields are excluded. Source guards check
finite outputs, loss and gradient norm at every training update. This audit
does not independently inspect checkpoint tensors or bulk residual arrays,
which were not downloaded, or rerun the recorded exact replay.

## Data-role boundary

Source and ledgers retain normal fit train1/2 `[0,196608)`, validation
`[198656,231424)`, and calibration `[233472,266240)`. Checkpoint selection uses
only validation MSE; thresholds are pooled calibration q99 with strict `>`.
Train3 supplies normal development and the fixed synthetic probes. The five
normal-output periods are exactly validation1/2, calibration1/2 and train3;
all ledgers record no train4 or parsed attack data during training.

The adapter fixes validation, calibration and probe evaluation RNG at **2021**
for both training seeds; training uses 3021 or 4021. This isolates training
variation while retaining the old inference convention. The metadata supports
proceeding to frozen evaluation; it does not establish detection improvement,
significance, generalization, or a new holdout result.
