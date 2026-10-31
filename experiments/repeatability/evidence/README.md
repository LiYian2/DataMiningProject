# Small evidence package

Start with [the result](../RESULTS.md), [protocol](../PROTOCOL.md),
[training review](../TRAINING_REVIEW.md) and [result review](../RESULTS_REVIEW.md).
The archived files retain their original bytes; `PACKAGE_SHA256.json` binds this
published subset. A hash is an integrity reference, not the missing array itself.

- `training/` mirrors small files from dm1 `~/dm/results/repeatability/`:
  cell configurations, histories, normal/probe summaries, execution profiles,
  manifests, statuses, preflight checks and source inventories. The canonical
  `training_rng.json` retains every actual step's RNG hashes. Small epoch-order
  and training-window index arrays permit checking paired ordering; they contain
  no sensor measurements. The duplicate incremental `training_rng_trace.json`
  is omitted after verifying byte equality with the completed canonical file.
- `evaluation-v1/` mirrors all small JSON/CSV outputs from the same-named remote
  directory. `3021/` and `4021/` contain all new event rows and audit receipts.
  `summary/` contains the full three-seed grids and descriptive summaries,
  including all three score definitions, both records and all localization k.
  Eighteen summary CSV hashes and fourteen new-seed CSV hashes match their
  original manifests.
- `historical-2021/` recovers seven original CSVs plus status/manifest from
  `~/dm/results/evidence_paths/factorial-attacks-v1/`. Every CSV matches the
  prospective repetition freeze. These are the original results, not a new
  evaluation or relabelled reference seed. The combined package contains all
  1,872 cell/seed/score event rows.

The local full small-file archive is
`outputs/catch-20261031/repeatability/` in the Codex workspace. Checkpoints,
normal residuals, attack scores, prediction arrays and source snapshots remain
under the two remote result roots above. They are bound by the training,
candidate-freeze and prediction manifests but are not included in Git.
No raw dataset or credentials are published. Replaying AP/ROC from full arrays
requires restoring those separately documented artifacts.

The plot builder reads only the published summary CSVs and checks each input
hash and all four-cell differences before drawing. It does not fit or evaluate
a model. `../figures/manifest.json` records its source and output hashes.
