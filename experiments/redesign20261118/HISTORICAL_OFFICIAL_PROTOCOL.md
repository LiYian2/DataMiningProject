# Historical SWaT 2021 admission and replay

Frozen before archive admission or new test inference. The source identity audit
was read-only; the archived outcomes were already observed in the earlier SWaT
study. Only the original score/label seed **2021** fits are eligible. Historical
2022/2023 seeds cannot stand in for new 3021/4021 replicates.

## Two separate claims

**ADMITTED** means the original historical fit is authenticated and eligible for
reuse under redesign §4.2. It does not mean that a new GPU reproduced its test
arrays. Admission verifies the source-side per-file SHA256 transfer manifest,
audited original runner and CATCH runtime patch, original metadata, published
script and fully resolved configuration, raw data SHA, byte-identical cached
feature/label arrays, and preparation semantics. Absolute raw file paths may
change during a cross-host copy. Every checkpoint tensor must be finite and load
strictly; the original scaler must exactly equal a scaler fit on the current
first 396,000 normal rows. Restoring the saved pre-test RNG must reproduce two
normal-window forwards bitwise. The fixed normal window starts at row 396,000.
The normal check does not claim cross-GPU equality.

Admission recomputes published metric arithmetic from **saved** historical scores
and label decisions (absolute tolerance 1e-12), using the native full 449,919-point
label support and original zero-padded tails. This is explicitly already-observed
information. Admission never forwards attack data or rewrites archived outputs.

**VERIFIED** or **DISCREPANCY** is a later, distinct full-array replay verdict on
the new hardware. Both verdicts mean the full replay completed. A discrepancy
keeps the original authenticated row admitted, remains visible in the report,
and does not trigger a different checkpoint, seed, mask, tolerance, or replacement
of the old metrics. A failed/incomplete replay is not a completed check.

## Source audit

The released CATCH base is `3647c69be5eb56649b072596cf89098e689e20c3`.
Both archived `upstream.patch` files and the current complete diff against that
base have SHA256 `4d78503724b9208a07dcf26fba2abbac3fdad38ba05c06bec7ff45af59b55515`.
The patch contains the NumPy infinity spelling repair and scheduler CUDA-device
visibility plumbing. It does not change mask math, attention, DCL, the optimizer,
or native inference/metric code. The original archived runner SHA256 is
`387835f88fca427f884d039203adfbb57b0f50461846ec0168e437cca64d636d`.
It only records the original minimum-validation checkpoint and pre-test RNG;
there is no stable-mask or current-gradient mask update hook. These historical
fits belong to the **released** family, retaining the released accumulated
mask-gradient step every 100 iterations.

Both profiles' resolved configurations exactly match their current published
scripts. SWAT.csv SHA256 is
`a8bad2c5f770dbd04e7ad44f58f565caf1c4fe1a68ab62d2d8625adb4d4cdceb`.
Raw shape is 944,919 × 51, normal train end 495,000, and normal fit end 396,000.
Historical hardware was NVIDIA A800-SXM4-80GB; the new replay device and software
versions are recorded. Published native metrics remain separate from the earlier
shared-prefix normal-q99 operational metrics.

## Six-checkpoint barrier

The mixed registry requires exactly score/label × seeds 2021,3021,4021: the two
admitted original 2021 fits and four new fits. All six checkpoint, scaler, saved
pre-test RNG, source, configuration, and data identities must be frozen before
**any new attack-data model forward**, including replay of historical 2021.

The new adapter does not forge `official.fit.json` for an archive or weaken the
existing `official.py`/`official_control.py` checks. Fresh rows retain the original
fit receipt and execute the original evaluator after the mixed registry passes.
Historical replay constructs the same released model from the original config,
loads the authenticated checkpoint/scaler, restores the original pre-test CPU
and CUDA RNG, and invokes the unchanged native detect_score/detect_label path.
Full original test support, original batch sizes, all native threshold passes,
and native tail padding are retained. Outputs go into a new directory.

## Replay tolerances and reporting

These thresholds are fixed in source before replay and never tuned afterward:

- Each native float score must satisfy `abs(new-old) <= 1e-6 + 1e-4*abs(old)`.
- Published metric absolute differences must be at most `1e-6`.
- Padded label decisions must have exactly zero changed entries.
- Bitwise score/decision equality is reported separately and is not required for
  a numeric score match. Original and replay dtypes are also reported.

Any failing criterion produces **DISCREPANCY**. The completed suite exports all
six original/fresh published rows, hardware and origin, admission and replay
statuses, changed label count, score maximum/RMS differences, counts outside the
score tolerance, metric deltas, and fixed tolerances. Historical 2021 primary
metrics always come from its original archived output; replay values only audit
reproducibility. A completed replay with explicitly reported drift does not block
the final package. An incomplete replay or a missing/changed artifact does.

## Commands

`source-manifest --archive DIR --data-cache OLD_CACHE --out MANIFEST.json`
is a standard-library-only source-side read. The manifest must be outside DIR and
is transferred separately. It includes every original file and cache-array hash.

`admit --archive COPIED_DIR --source-manifest MANIFEST.json --out ADMISSION.json
--device cpu|cuda:0` performs admission on authorized compute resources, without
new test inference. The receipt is immutable and distinct from original metadata.

`freeze --admission SCORE.json --admission LABEL.json --fit FRESH_DIR ... --out
MIXED_FREEZE.json` requires all four fresh fits. `replay --profile score|label
--freeze MIXED_FREEZE.json --out NEW_DIR` and `evaluate-fresh --fit FRESH_DIR
--freeze MIXED_FREEZE.json` are only available afterward. `suite --freeze
MIXED_FREEZE.json --replay SCORE_REPLAY_DIR --replay LABEL_REPLAY_DIR --out
SUITE.json` verifies all six completed evaluations and exports the auditable
Table2 CSV. `self-test` uses temporary fixtures and performs no model inference,
job submission, or archive mutation.
