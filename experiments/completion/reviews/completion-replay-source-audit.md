# Completion replay and capsule source audit

Audited 2026-10-17. Scope: `package.py`, `verify_bundle.py`,
`replay_summaries.py`, and `replay_attack_metrics.py`, including the subsequently
added `RAW_ATTACK` gate. Read-only source review and small local JSON/CSV/byte
checks; no SSH, model execution, raw-data/weight reads, array loading, or script
edits. The two owned contract/evidence maps were updated separately.

**Decision: no blocking source or schema defect found in these paths.** The
completed CPU metric replay has actual five-file byte-equality evidence. Fresh
raw-attack and capsule creation/replay remain pending; static correctness does
not certify their future execution. The new raw-attack gate deliberately accepts
exact parsed CSV fields, with byte equality reported separately.

## 1. Actual CPU replay evidence

Local evidence: `outputs/catch-completion/results/completion/attack-metric-replay-v1`.
Parent supplied Slurm13145746 COMPLETED, 25s, source `dd2134a`; local manifest
records 23.6911286246 seconds. I independently compared each output's bytes to
the original `mask-attacks-v1` file, checked both recorded SHA256 values against
the bytes, and counted CSV rows:

| File | Rows | Bytes | Actual exact equality |
|---|---:|---:|---|
| metrics.csv | 18 | 5910 | true |
| events_and_localization.csv | 468 | 130838 | true |
| localization_all13.csv | 9 | 2763 | true |
| localization_by_record.csv | 18 | 3130 | true |
| label_audit.json | — | 724 | true |

The manifest declares 41 inputs; `input_sha256.json` has exactly 41 entries.
All four extra package inputs are present in that inventory with identical
digests. The replay script and sbatch source snapshots match both the saved
source digest inventory and the currently reviewed files. The manifest records
24 prediction arrays, zero updates/forwards/threshold changes, no weight/raw
feature/train4 reads. This is execution of the same frozen scoring implementation,
not independent metric implementation or new prediction evidence.

## 2. Functional input closure and package relocation

- `replay_attack_metrics.py:62–104` validates the original completed evaluator,
  its source freeze/inventory, exact three-cell/three-form names, and the precise
  24-file residual/score set. The four additional inputs are the two fixed label
  arrays, eligibility CSV, and target-column JSON; their digests must match the
  original evaluation freeze. All three saved threshold dictionaries are checked
  against both the freeze and their original source hashes.
- The 41 inputs consist of 10 original status/manifest/freeze/barrier/result
  files, 24 prediction arrays, four metadata assets, and three threshold files.
  The 24 arrays and threshold snapshots are already inside the recursively
  packaged completion tree. `package.py:166–168` explicitly copies the four
  remaining metadata assets at their original root-relative paths. Frozen
  imported source is included through `source_inventory` (`package.py:52–80`).
- `mask_evaluate.evaluate_saved` reads only its redirected prediction directory,
  the four declared metadata files, and supplied thresholds. It recomputes
  residual-derived channel energies and asserts saved score equality before
  AP/event/retrieval calculations. It does not invoke freeze/predict/train paths.
  Imported modules derive ROOT from their own relocated source; the explicit
  evaluator/cf/old ROOT assertion (`replay_attack_metrics.py:75`) rejects accidental
  use of the live project rather than the capsule.
- `verify_bundle.py` checks every included file's bytes/hash, exact file-set
  equality, source digests, the 24 prediction barrier hashes, attack-input array
  hashes, the four metadata digests, and both sides of the five metric comparisons.
  It also checks summary input/output closure and CSV row counts. The current
  packaging traversal includes the whole CPU replay evidence directory.

No missing runtime input was identified in this closure. The standalone verifier
does not separately iterate every entry of the CPU replay's 41-input inventory;
the current tree/source/explicit metadata rules include them, and the replay
itself validates all 41 before success. That distinction is a validation-scope
limit, not a demonstrated missing-input failure.

## 3. Immutable capsule and failure behavior

- `replay_summaries.py:56–75` requires disjoint resolved bundle/output paths,
  a fresh output directory, the external project's locked environment, identical
  lock/project files, and exact runtime versions. Its subprocesses use `-B`,
  `PYTHONDONTWRITEBYTECODE=1`, no inherited PYTHONPATH, and disabled CUDA.
- `replay_attack_metrics.py:55–58,113–123` rejects output inside an existing
  capsule or original evaluator directory. Only its owned temporary directory
  outside the capsule contains prediction symlinks; scoring outputs are written
  there and copied to the fresh output. The temporary directory is removed on
  ordinary success/failure. `sys.dont_write_bytecode=True` is set before imports.
- The wrapper runs the bundled verifier before and after, including after a
  caught child failure. It checks identical verifier results, unchanged bundle
  manifest hash, no added bytecode caches, and every declared summary/metric
  output's actual digest and size. Logs, comparison JSON and failure status are
  written outside the capsule. Existing outputs are refused, not overwritten.
- Packaging records omitted model weights without reading their bytes and skips
  raw-data/environment symlinks. Git bundles are verified from an empty temporary
  repository, so an incremental bundle missing external prerequisites fails.
  Package verification itself hashes packaged numerical arrays; “no model
  execution” does not mean “no array bytes read.” Prepared attack arrays can be
  retained as derived evidence; the raw CSV dataset and neural weights are omitted.

This is an external-environment replay, not a fresh environment installation or
cross-hardware guarantee. A final package status and actual outside-capsule
replay are still required before claiming delivery completion.

## 4. Added raw-attack gate: schema cross-check

The current `verify_bundle.py:141–166` gate agrees with the producer fields in
`experiments/reproduce/attack.py` and `attack_metrics.py`:

- Four CSV sizes are 6/156/3/6 rows. Sixteen comparison checks are one selected
  state, three unchanged thresholds, eight saved prediction digests and four
  exact parsed-table comparisons. `compare_reference` uses `check_exact=True`;
  each CSV additionally records `byte_equal` independently. The gate does not
  incorrectly require or advertise CSV byte equality.
- Four normal replay records must be exact; two residual plus six score files
  must be saved before labels. The prediction hash dictionary must equal the
  manifest's dictionary, and packaged array hashes/CSV row counts are checked.
- Both pre/post model-state digests must equal the fresh normal-run selected
  state; gradient-none and requires-grad preservation flags are required.
  Two original raw-label prefix digests must reconstruct the historical fixed
  prefixes, after all predictions. The producer explicitly retains the test2
  minute-resolution/subminute-order limitation; this gate does not erase it.
- `package.py` includes the entire new raw-attack lane and excludes a destination
  nested under it. Recipe source/assets are part of the readable source closure.

No execution result from this lane was available at review time. Do not replace
this schema check with a claim that fresh raw-attack has passed, or extend one
reference seed to an all-model/all-seed raw rerun.

## 5. Reviewed source snapshot

Paths below are under `work/remote-files/experiments/completion/`. Later changes
require a delta review; this report does not freeze or modify those scripts.

| File | SHA256 |
|---|---|
| package.py | fd6371395ef46e8c36feaf9ade3cb5d00de11525776d1b8cc6a17d17b5a9e06a |
| verify_bundle.py | 99ae75dcac9187402d0ae4a050f354a8a5f10b3d29887c1419ccaf7dba87ab3d |
| replay_summaries.py | 135a848c1c6ce9db50e870b7577d72bc6e2634e12a6c082999eb93ea81b70fcc |
| replay_attack_metrics.py | a27122e2c3ec0304dd485b4dcd3ab8f12945346ab6e6f40d8e50b93e6dd09111 |
