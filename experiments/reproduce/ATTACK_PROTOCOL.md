# One representative raw-to-attack reproduction

This closes the ordinary existing-context R50 seed2021 lane: six raw normal
files → fresh preprocessing and CATCH fit → two raw HAI attack files → frozen
scores → original labels/eligibility → comparison with the already-reported
reference. It introduces no training, threshold estimation, hyperparameter
choice or new test data. The original clean-run files and historical results
remain immutable. This protocol and its assets must be committed before launch.

The current normal fit is `results/reproduce/hai-normal-2021-v1/artifacts`,
completed after1152 updates with selected epoch11/1056. `attack.py` accepts any
fresh output of the same frozen normal recipe via `--normal`; the path supplies
`data/` and `run/`. It verifies the recipe/runtime sources, versions, fresh
checkpoint hash, scalar thresholds, fit status and selected-state digest. The
new default output is `results/reproduce/hai-attack-2021-v1`; existing output is
refused. Only the normal run and versioned source assets are prerequisites;
there is no read from old attack arrays, model weights or results directories.

## Data and immutable assets

`attack_contract.json` fixes four raw files at HAI revision
`2a814cebc9a66b06c9e5cd545e2d72e65d383737`, their byte sizes/SHA256/download URLs,
full time ranges, prefixes53248/229376, and the original saved-label prefix
digests. `attack_assets/event_eligibility.csv` is an exact versioned copy of the
earlier52-event metadata, with13 partially eligible direct-target events and
zero fully covered root-cause events. Its unresolved names remain unresolved.
The four reference tables preserve only seed2021, original value strings and
row order. `attack_assets/reference.json` records original source hashes,
expected prediction hashes, thresholds and selected-state digest. These are
explicit comparison assets, not hidden execution dependencies on old models.

From a separate restored source checkout with the locked environment, download
only missing raw files using their pinned URLs, then authenticate every file:

```bash
.venv/bin/python -B - <<'PY'
import hashlib, json, shutil, urllib.request
from pathlib import Path
contract = json.loads(Path('experiments/reproduce/attack_contract.json').read_text())
for name, expected in contract['raw_files'].items():
    path = Path(name)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        temporary = path.with_suffix('.csv.partial')
        with urllib.request.urlopen(expected['url'], timeout=120) as response, temporary.open('xb') as stream:
            shutil.copyfileobj(response, stream)
        with temporary.open('rb') as stream:
            assert hashlib.file_digest(stream, 'sha256').hexdigest() == expected['sha256']
        assert temporary.stat().st_size == expected['bytes']
        temporary.rename(path)
    with path.open('rb') as stream:
        assert hashlib.file_digest(stream, 'sha256').hexdigest() == expected['sha256']
    assert path.stat().st_size == expected['bytes']
PY
```

Feature CSVs contain86 variables and no label/Attack column. Labels are separate
`label-test1.csv`/`label-test2.csv`. Test1 uses exact second timestamps. Test2
preserves original row order and requires every label timestamp to equal the
feature timestamp floored to a minute; never join duplicated minutes, shift,
interpolate or select alignment using scores. Subminute ordering remains
unverified independently. No train4 or HAIEnd attack data is read.

## Fixed execution and comparison

All29 active inputs belong to HAI:15 targets plus14 existing context channels.
The fresh50-column StandardScaler transforms those columns; inactive raw slots
are filled with their fitted means and then explicitly zeroed. The active29
values are additionally checked against direct columnwise standardization.
New prepared input arrays and hashes are saved. Historical input arrays are not
read or presented as independently rebuilt inputs.

Before attack inference, validation1 residuals and all three scores must exactly
replay the fresh normal run. Keep B1,2048-point windows, C-contiguous float32,
the frequency control, strict blocked-edge attention and trained parameter flags.
Normal RNG remains `2021 + record*100000 + absolute_start//2048`; attack RNG is
`2021 + record*1000000 + window`. There are16 validation and138 attack forwards.
Use the fresh q99 thresholds unchanged and all time/frequency/joint scores.

Persist both residual arrays and all six score arrays plus a prediction barrier
before parsing labels/eligibility. Hashing raw label bytes during input freezing
does not parse their values. Raw labels must reproduce their previous prefix
digests; versioned event intervals must independently reconstruct those labels.
Retain every event, including misses; validate manual-target intersections and
the14/38 event and4/9 partial-target split. Point metrics exclude the original
first8 rows, use no point adjustment, and count false-alarm episodes as before.
Localization uses all13 partial events, stable full-event rankings and joint
detection/retrieval at k=1,3,5. First-hit row offsets remain offline descriptors.

Only after new predictions and metrics exist, compare eight prediction-file
hashes, selected state, three thresholds and all four tables with the versioned
seed2021 reference. CSV fields compare exactly after round-trip parsing; actual
CSV byte equality is separately recorded. Any prediction, state, threshold or
parsed table-field difference preserves outputs and fails the run; serialization
byte differences are explicitly reported separately. Do not loosen tolerance,
replace labels or recalibrate. Model
state/flags and all frozen input/source hashes must remain unchanged.

The output is6 point-metric rows,156 event rows,3 all13 localization rows and6
per-record rows, plus new inputs/predictions, raw-label reconstruction, replay,
comparison and provenance. This does not create a three-seed uncertainty estimate.

## Execute and interpret

For the already-completed fresh normal fit, submit from the project root:

```bash
sbatch experiments/reproduce/attack.sbatch
```

A reader's representative workflow, on an allocated A40, is:

```bash
bash experiments/reproduce/run.sh results/reproduce/reader-normal-2021-v1
.venv/bin/python -B experiments/reproduce/attack.py \
  --normal results/reproduce/reader-normal-2021-v1 \
  --out results/reproduce/reader-attack-2021-v1
```

The ordinary A40 job requests4CPU/16GB RAM/one GPU and allows5 minutes. The
three-reference attack evaluation previously took49.65s total; one fresh
reference is estimated at20–60s including loading, hashes and CSV processing,
without a hard runtime promise. Inference weights occupied about1.57GB GPU in
that run; reserve additional CPU memory for the checkpoint and transforms.

This source has not yet been executed when written. Require `status=COMPLETED`,
`comparison.all_exact=true`, four exact normal replay checks and unchanged model
state before claiming success. Success demonstrates this representative fresh
normal-to-attack chain with the same implementation and already-observed fixed
prefixes. It is neither an independent new attack test nor fresh reproduction
of every exploratory model. The capsule contains no neural weights or raw
dataset: a new reader must first generate the normal checkpoint using `run.sh`.
