# Frozen CATCH timing-relation diagnostic

This is a separate fixed-weight behavior audit alongside the CPU phase pilot.
It may run if the CPU candidate gate is STOP, provided the complete CPU integrity
checks succeeded. It cannot change or rescue that candidate's gate.

## Identity and data

Use only `reference-2021-v1`, checkpoint SHA256
`95b1788749f0bedad60d0f4d97ad275a21d6917bc85a88a63ea16f054c2a8f7d`:
the A40, seed2021, 386726720-parameter reference fitted for1152 updates.
Its selected state, original config, all parameter `requires_grad` flags, strict
blocked attention and batch size1 remain unchanged. There is no optimizer,
training, new normalization, attack access or train4 access.

Use the original float32 R50 normal cache: first29 columns are real, the other21
are zero; T15 is unchanged. Read the exact `PERIODS` from `phase_pilot.py`:
validation1/2 and calibration1/2 each have16 full2048 windows; train3 has61.
Before probes, regenerate all125 normal windows, exactly match all five saved
float32 residual arrays and all15 old time/frequency/joint point-score arrays.
Any mismatch saves actual/expected values and stops without relaxed tolerance.

Every forward resets RNG to
`2021 + record*100000 + absolute_start//2048`. Clean and changed versions of a
train3 window use the same RNG; both pre/post RNG digests must match. The learned
mask can change with the input. Preserve its digest, shape, density and paired
change fraction; do not treat a matching RNG as a matching learned mask.

## New scoring unit

The primary score is the full2048-window mean squared T15 residual, using the CPU
pilot reduction order: temporal mean within each target, then target mean.
The frozen residual-based frequency score and `joint=time+.05*frequency` are
parallel secondary scores. Their frequency patches retain the existing256-width,
32-stride scoring implementation; this is distinct from the learned model mask.

Each of the three scores receives its own pooled32-normal-calibration-window
q95 once, with NumPy's default quantile and strict `score > threshold` alarms.
Original point q99 scores/thresholds are identity and exact-replay evidence only;
they are not a comparison operating point here. Report all three scores, including
all failures; do not choose a winner from probes. Sixteen validation windows make
FPR coarse, and windows/cases are dependent, not independent significance trials.

## Paired probes and denominators

Read and compare the completed CPU `case_specs.json` with `specifications()`:
eight fixed train3 windows `linspace(1,59,8)`, four shifts `[-64,-16,16,64]`,
15 target-only shifts and one common shift of all29 columns. This gives512 cases:
480 targeted and32 common. All15 targets and every background/shift remain,
including zero-dose or low-excitation cases. Retain realized change magnitude.
Use exactly `intervene()` and its multiset/power preservation certificate.

Each case saves its full2048×15 float32 residual. Preserve all three timelines,
all15 contribution values, window alarm/new alarm, full target rank, jointHit1/3/5
and common-shift behavior. Common shifts have no unique target and receive null
target rank; do not count them as failed or successful localization.

Seam diagnostics use the CPU script's exact circular half-open interval
`(t-shift+64)%2048<128`:128 discrete points. Report seam/away mean scores,
paired clean/corrupt changes using the same mask, and seam energy fraction.
A large raw seam fraction alone is not an added seam effect. These are descriptive;
no seam-based rethresholding, target exclusion or retroactive pass condition.
Also record common-shift residual difference from the equivalently rolled clean
residual. CATCH common-shift invariance is measured, not asserted. A window's
internal circular seam remains an artificial boundary; this is not closed-loop
attack simulation or a validated online delay model.

## Freeze, failure and output

Before launch create `PHASE_CATCH_FREEZE.json` with `source_sha256` and
`input_sha256`, both root-relative maps. `--list-freeze-paths` supplies the current
complete lists after CPU completion; it imports the pipeline but performs no
forward. Required inputs include all CPU manifest outputs, its status/manifest,
the reference checkpoint/config/thresholds/all20 replay arrays and original
normal cache/manifest/scaler/columns. CPU sources/inputs/outputs are checked
against their original manifest and freeze, as well as the new ledger.

Capture every imported project Python source, all CATCH baseline Python files,
the six phase CPU/GPU source/protocol/launcher files, `pyproject.toml` and
`uv.lock`. Copy sources into the new output and verify sources and inputs before
and after computation. Actual forward helpers must be included in the source
ledger; a missing imported project source is a hard failure.

Create only fresh `results/next19/phase-catch-v1`, refusing overwrite. The output
contains20 exact-normal replay checks,512 cases/1536 scoring rows,637 forward
records, normal/probe arrays, source snapshots, hashes and runtime/allocation
metadata. End by verifying state digest and all parameter flags unchanged.
`status=COMPLETED` means the diagnostic and integrity checks completed, not that
CATCH or the CPU candidate passed a new promotion gate. There is no CATCH gate.

The job requests debug A40,4CPU,32GiB and10 minutes. Python's deadline is540s;
the shell sends TERM at560s and KILL20s later. Before every forward, save the
latest input/RNG/checkpoint identity; preserve failure output and partial tables.
No automatic retries, relaxed comparisons, replacement checkpoint or parameter
changes are allowed. A successful run provides one fixed-checkpoint development
diagnostic, not a three-seed result or an unseen-data claim.
