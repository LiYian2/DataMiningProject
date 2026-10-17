# Reader entry points and reproduction scope

This guide distinguishes fresh model execution, prediction-to-metric replay,
and replay of saved research tables. The normal run, representative raw-attack run and CPU metric check have
completed. Capsule job13146283 and portable replay13146376 also completed:
41 outputs are byte-exact, the capsule is unchanged, and local integrity and
actual two-repository restoration checks pass. See [the delivery record](DELIVERY.md).
Frozen documents inside the capsule retain their pre-delivery status; the
external receipts and final review close those historical pending items. The current scientific scope is recorded in
[REQUIREMENTS_EVIDENCE.md](REQUIREMENTS_EVIDENCE.md).

## Restore source outside the evidence capsule

Keep the extracted `catch-completion/` directory immutable. Use Python 3.11+
and Git for verification; use the locked Linux x86-64 Python 3.13 environment for
research execution. Replace the two absolute paths below. The source destination
must not exist. Verification, both Git clones, checkout, gitlink and158 source
hashes were actually checked locally. Environment installation was not rerun;
research execution used the disclosed existing environment.

```bash
CATCH_CAPSULE=/absolute/path/to/catch-completion
CATCH_WORK=/absolute/path/to/reader-dm
python3 -B "$CATCH_CAPSULE/experiments/completion/verify_bundle.py" "$CATCH_CAPSULE"
git clone "$CATCH_CAPSULE/git/dm.bundle" "$CATCH_WORK"
CATCH_DM_HEAD=$(python3 -B -c 'import json,sys; print(json.load(open(sys.argv[1]))["git"]["dm"]["head"])' "$CATCH_CAPSULE/BUNDLE_MANIFEST.json")
git -C "$CATCH_WORK" checkout --detach "$CATCH_DM_HEAD"
git clone "$CATCH_CAPSULE/git/CATCH.bundle" "$CATCH_WORK/CATCH"
CATCH_RUNTIME_HEAD=$(git -C "$CATCH_WORK" rev-parse HEAD:CATCH)
git -C "$CATCH_WORK/CATCH" checkout --detach "$CATCH_RUNTIME_HEAD"
cd "$CATCH_WORK"
uv sync --frozen --python 3.13.16
```

The parent repository's `CATCH` gitlink selects the runtime revision; cloning
the public upstream alone does not restore our compatibility changes. Do not
run the root README's `scripts/prepare_catch.py` for this HAI lane: it requires
the separate SWaT/CATCH archive. Do not install `.venv` or write Python caches
inside the evidence capsule.

## Fresh raw normal data → CATCH/PCA/IF → normal scores

The public source is [icsdataset/hai](https://github.com/icsdataset/hai), pinned
to `2a814cebc9a66b06c9e5cd545e2d72e65d383737`. Required files are
`dataset/hai-23.05/hai-train{1,2,3}.csv` and
`dataset/haiend-23.05/end-train{1,2,3}.csv`. Their exact paths and SHA256 values
are in [the contract](../reproduce/contract.json). The existing downloader below
fetches only these six files, resolves official Git-LFS pointers to actual CSV
content, and checks their published hashes. Preparation additionally checks the
contract hashes. No test files or train4 are requested.

```bash
PYTHONPATH=experiments/context .venv/bin/python -B - <<'PY'
import json
from download_normal import main
with open('experiments/reproduce/contract.json') as stream:
    contract = json.load(stream)
main([name.removeprefix('dataset/') for name in contract['raw_sha256']],
     manifest_name='reader_normal_download.json')
PY
```

From this source checkout, **inside an allocated GPU compute job/container**:

```bash
bash experiments/reproduce/run.sh results/reproduce/reader-normal-2021-v1
```

Use a new output name on each attempt; inspect a failed run before retrying.
This command independently prepares paired data and fits all three models. It
saves `data/`, `run/catch/` and `run/baselines/`, including normal scores,
thresholds, manifests and fresh model state. It uses fixed target15, 50 CATCH
input slots, seed2021, 12 epochs/1152 updates and five normal evaluation periods.
Budget several GB of output space; the completed A40 CATCH fit used about
7.74 GB peak allocated GPU memory. See [the scientific recipe](../reproduce/README.md)
for periods, scoring and failure checks. This lane does not evaluate attacks.

The completed isolated run is preserved at
`results/reproduce/hai-normal-2021-v1/{isolation.json,artifacts,comparison}` in
the capsule. [CLEAN_RUN_VERIFICATION.json](CLEAN_RUN_VERIFICATION.json) records
314 unique exact checks, 389 seconds total job time, and selected epoch11/1056
after all1152 updates. Its full selected-state digest, receipt and comparison
are evidence of that actual run. The run shared the existing environment; it
does not establish a fresh environment installation or cross-hardware equality.
The capsule omits old checkpoints and large prepared arrays: its digests are
**not** substitutes for those bytes. Therefore the optional historical
`compare.py` command cannot repeat the complete314-check comparison from this
capsule alone. Fresh `run.sh` itself has no dependency on those old outputs.

## Fresh CATCH raw attack evaluation

After the normal run, [the attack protocol](../reproduce/ATTACK_PROTOCOL.md)
provides four pinned HAI feature/label downloads and their exact hashes. With
those files present, execute this on an allocated A40 from the restored checkout:

```bash
.venv/bin/python -B experiments/reproduce/attack.py \
  --normal results/reproduce/reader-normal-2021-v1 \
  --out results/reproduce/reader-attack-2021-v1
```

This uses the newly fitted CATCH model/scaler and fixed normal thresholds.
It rebuilds the two previously reported test prefixes from raw features, verifies
fresh normal replay, saves eight prediction arrays before loading raw labels,
and recomputes all52 events including misses and13 partial direct-target events.
Four versioned small reference tables and their provenance support exact field
comparison without old model/array dependencies. CSV byte equality is recorded
separately. Require COMPLETED, four exact normal checks, two exact raw-label
prefix reconstructions and16 exact comparison checks. The actual validation is
job13146068, source e276a7a: COMPLETED in25 seconds, all16 checks exact and all
four CSVs also byte-exact. See [the receipt and scope](RAW_ATTACK_VERIFICATION.json).

This closes one representative CATCH raw-normal-to-attack chain.
PCA/IF fresh validation currently covers normal periods. These are already-seen
prefixes; test2 labels have minute precision, preserve original row order and
do not independently certify subminute alignment. This is not a new holdout or
a clean rerun of every exploratory variant.

## CPU replay and the main tables

With the verified capsule available, run this from the separate source checkout
with its matching locked environment. No raw data, weights, fitting or inference
is required; the output must be a fresh directory outside the capsule.

```bash
.venv/bin/python -B experiments/completion/replay_summaries.py \
  --bundle "$CATCH_CAPSULE" --out "$CATCH_WORK/results/reader-summary-replay-v1"
```

The wrapper verifies the capsule before and after, executes both bundled summary
scripts and the saved-prediction metric replay with bytecode disabled, and compares
every declared output against its saved SHA256. The actual job13146376
completed in23 seconds:16 mask outputs,20 loop outputs and5 metric outputs are
byte-exact, with full verification before and after. Read `status.json` and
`comparison.json` for any new invocation; an earlier pass does not certify a
future run. The existing locked environment was shared, not freshly installed.

| Result entry inside the capsule | What the reader can reproduce from it |
|---|---|
| `results/completion/mask-summary-v1/` | Six main mask/input cells and two copy controls: normal/probe summaries,52-event/13-partial-target aggregation, signed effects and interactions. `metrics.csv`, `contrasts_main.csv`, `contrasts_copy_auxiliary.csv` and `localization_all13.csv` are main entry points. |
| `results/completion/loop-summary-v1/` | Completed normal/probe tables, density matching, contrasts and the eight-pass/eight-fail STOP in `gate.json`/`RESULTS.md`. |
| `results/completion/semantics-v1/` | All35 original correspondences plus one documented alternative, with source meanings, identity/affine/lag evidence and unresolved cases; this is an audit, not automatic physical certification. |
| `results/reproduce/hai-normal-2021-v1/comparison/` | Saved evidence of the completed fresh normal run and its actual314-check comparison. Full comparison rerun needs the omitted historical arrays and weights. |

The summaries read saved CSV/JSON. They recompute aggregation and contrasts;
they do not regenerate neural predictions or recompute point AP from score
arrays and labels. The separate **CPU replay of the original scoring/evaluation
chain completed** in job13145746 (25 seconds): the three new mask cells'24 saved
prediction arrays and original labels/eligibility reproduce18 metric rows,
468 event rows,9 all13-localization rows and18 per-record localization rows.
All four CSVs and the label audit are byte-exact. Its portable execution from the
capsule is separately checked by the wrapper above. No fitting, model forward
pass or threshold update occurs; this verifies saved-prediction evaluation,
not fresh attack-model reproduction.

The new representative attack entry requires original feature/label files and a
newly generated normal checkpoint, as documented above. Other historical variants
still require the prepared caches and checkpoints listed in their frozen inputs;
the capsule is not a single-command fresh reproduction of every anomaly table.
Earlier families remain separate evidence packages,
indexed in [REQUIREMENTS_EVIDENCE.md](REQUIREMENTS_EVIDENCE.md).

For SWaT, follow the official [dataset access instructions](https://www.sutd.edu.sg/itrust/request-for-datasets/)
and `experiments/swat/README.md` in the restored source checkout. No SWaT raw files are
redistributed here. A saved-result package is not a documented runnable
sample-data exception to the course rubric.
