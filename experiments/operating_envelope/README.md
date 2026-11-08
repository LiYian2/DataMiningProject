# Operating-envelope extension

Start with [the decision](PLAN.md), [frozen protocol](PROTOCOL.md), then
[results and interpretation](RESULTS.md). This extension uses saved scores only;
it does not train CATCH, require CUDA, or consume a Slurm allocation.

## Local one-command replay

From the project root, using the existing analysis Python environment:

```bash
python3 experiments/operating_envelope/replay.py \
  --out results/operating_envelope/my-replay --figures
```

The command runs 11 analytic/oracle tests, verifies 29 input SHA256s and the frozen
source, reproduces 65 named checks, and compares nine deterministic outputs with
the committed reference. It refuses existing output directories. Figures are
rebuilt from the resulting CSVs; their byte hashes are not portable promises
across fonts/Matplotlib versions. Numerical CSV/JSON mismatches fail visibly.
Input integrity hashing reads label-file bytes first; label arrays are not
numerically parsed until all calibration thresholds have been frozen. The
`labels_read: false` marker in `threshold_freeze.json` refers to that numerical
label access, not the preceding SHA256 verification.

The verified local interpreter was Python 3.14.6 with NumPy 2.4.6, Pandas 3.0.3,
Matplotlib 3.11.0. This is a separate CPU analysis environment, **not** the original
Python 3.13 / PyTorch CATCH training environment. Package versions are recorded
in `requirements.txt`; a fresh dependency installation was not tested in this
round. For a separate environment, install that file in a user-created venv.
Do not replace the project's original `pyproject.toml`/`uv.lock` training setup.

## Restore the small input package

Large arrays stay outside Git. The required 29 files total approximately 17.9 MB
as an uncompressed tar. The local archive is
`results/operating_envelope/inputs.tar`; its size/SHA256 is in [jobs.json](jobs.json).
It contains score arrays, two label arrays and thresholds, no raw records,
checkpoints or credentials. All 29 hashes come from pre-existing experiment
freezes/manifests; they are listed in [INPUTS.json](INPUTS.json).

With the user's existing SSH access, recover only these files:

```bash
python3 experiments/operating_envelope/restore_inputs.py \
  --ssh dm --remote-root /hpc2hdd/home/aiaa3111_l02_011/dm
```

Alternatively copy the archive to a teammate through an authorized project
channel, then restore and run without SSH:

```bash
python3 experiments/operating_envelope/restore_inputs.py \
  --archive /absolute/path/to/inputs.tar --dest /absolute/path/to/input-root
python3 experiments/operating_envelope/replay.py \
  --input-root /absolute/path/to/input-root \
  --out results/operating_envelope/member-replay --figures
```

Restore verifies every member before writing, rejects unexpected files/links,
and never overwrites different existing data. The committed tables can be read
without the archive; reproducing them requires these full saved predictions.
This is **not a raw-data retraining recipe**. For that scope use
[`experiments/reproduce/`](../reproduce/README.md) and its data-access contracts.
No public download endpoint for the private prediction archive is claimed.

## Outputs and interpretation

- `evidence/run-v2/`: 1008 event/scenario rows, 90 normal-period rows, 30 point
  metric rows, 15 summary rows, 120 deadline rows, 9 timing scenarios and 15
  thresholds. All model/budget combinations are retained.
- `figures/clock-ceiling.*`: retrospective hits, clock-only ceiling, actual
  timely hits at the original q99, always with all52 denominators.
- `figures/operating-envelope.*`: deadlines, full budget tradeoffs and normal
  report load. See captions and limitations in RESULTS.md.
- `evidence/isolated-replay-v1/`: separate input-directory restoration and
  nine byte-exact products. This was automated in the same environment; it is
  not a student's independent replay or a cross-platform validation.

All records were already observed. No promotion rule chooses one sensitivity
point. Changing the threshold grid after inspecting these results would require
a new, clearly exploratory protocol, not relabeling this round as confirmation.

For a member's actual replay, record commit, environment, command, result hashes,
and explain: why 33 differs from the older 34 hits; why the clock ceiling is 5;
why point FPR differs from positive-report fraction; why the 0.5% point is not
new independent confirmation. Fill in only work the member actually performed.
