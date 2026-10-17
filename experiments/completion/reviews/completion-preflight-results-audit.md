# Completion preflight and mask-budget evidence audit

2026-10-17. Independent audit of the local saved JSON evidence and frozen source.
No SSH, model execution, training, queue operation or frozen-source edit was made.
Large checkpoints, residual arrays and raw data were not read. This report does
not assess final detection performance or claim that the soft prior works.

**Verdict: the actual soft-loop preflight satisfies its frozen implementation and
strength-calibration contract. All three additional mask fits completed the full
declared training budget. The two independent-mask checkpoints passed the saved,
bounded forward-isolation test. No blocking inconsistency was found.**

## Frozen evidence and actual gradient scale

The family freeze is
[LOOP_FREEZE.json](/home/leo/Documents/Codex/2026-10-11/wo/work/remote-files/experiments/completion/LOOP_FREEZE.json).
It declares four mandatory fits and at most two further generic matching fits,
seed 2021, and no train4 or attack-data use. The preflight
[status](/home/leo/Documents/Codex/2026-10-11/wo/outputs/catch-completion/results/completion/loop-v1/preflight/status.json)
is COMPLETED, with 17.2103 seconds recorded.

I recomputed the strength from the two rows of
[gradient_checks.json](/home/leo/Documents/Codex/2026-10-11/wo/outputs/catch-completion/results/completion/loop-v1/preflight/gradient_checks.json):

| Quantity | Normal fit record 1 | Normal fit record 2 | Pooled RMS |
|---|---:|---:|---:|
| Base mask-gradient norm | 0.001425485038496 | 0.001368581330465 | 0.001397322878413 |
| Physical-prior mask-gradient norm | 0.504283789123260 | 0.421833213128745 | 0.464889986809263 |
| Weighted prior/base norm ratio | 0.106330760908 | 0.092643880456 | **0.100000000000** |

Thus `lambda_primary = 0.00030057065500668816` and
`lambda_weak = 0.000030057065500668817`; the weak pooled ratio is exactly 0.01.
These values, both norm vectors, and the RMS values agree with
[strength.json](/home/leo/Documents/Codex/2026-10-11/wo/outputs/catch-completion/results/completion/loop-v1/preflight/strength.json)
and its embedded copy in the family freeze. The fixed RNG seeds are 81201/81202.
The 10% convention concerns pooled **initial mask-gradient norms**. It is not a
10% loss contribution, an identical per-batch ratio, a gradient-direction check,
an Adam-update ratio, or a guarantee about the later training trajectory.

Both batches have prior loss 0.5 and known-edge expected density 0.5. Each records
317376 directed edge observations, exactly `32 × 29 patches × 342 known edges`.
Per-patch and per-query expected-density vectors are also 0.5. The sampled
densities differ slightly from 0.5 as expected for stochastic masks; they were
not substituted for the expected-density quantity used by the matching rule.

The saved design records 19 known channels, 260 physical/shuffled penalty edges
and 342 generic edges, with the FC↔LC exemption. The role permutation changes
124 directed penalty entries. This is a full role-permutation control, not a
claim that every channel or edge becomes incorrect. Unknown and padding edges
are not directly penalized, but shared parameters can still change them.

## No-update, observer, replay and strict-mask evidence

The actual
[manifest](/home/leo/Documents/Codex/2026-10-11/wo/outputs/catch-completion/results/completion/loop-v1/preflight/manifest.json)
records `no_optimizer_updates`, exact observer outputs, exact observer RNG,
exact anchor replay, and maximum blocked-attention mass **0.0**.
The frozen producer provides the necessary checks behind those flags:

- [loop_train.py:69](/home/leo/Documents/Codex/2026-10-11/wo/work/remote-files/experiments/completion/loop_train.py:69)
  compares all three returned tensors with and without the observer and compares
  both CPU and CUDA RNG states after paired forwards.
- [loop_train.py:95](/home/leo/Documents/Codex/2026-10-11/wo/work/remote-files/experiments/completion/loop_train.py:95)
  uses two B32 forwards and `autograd.grad` norms without an optimizer update;
  all parameter `.grad` fields must remain None and the model-state digest must
  remain unchanged. The initial digest matches the historical anchor.
- [loop_train.py:118](/home/leo/Documents/Codex/2026-10-11/wo/work/remote-files/experiments/completion/loop_train.py:118)
  verifies the large anchor checkpoint hash in the allocated computation, loads
  it, requires bitwise equality for the complete validation1 residual replay,
  and verifies unchanged state after evaluation. The blocked-attention hook
  remains active during the gradient and anchor-replay forwards.

This audit checks that the recorded successful execution is consistent with its
frozen assertions; it does not independently rerun those GPU calculations.

All **77 source hashes** in the family freeze match local files: 25 from the
working mirror and 52 from the saved CATCH source snapshot. All **14 frozen JSON
evidence hashes** match, including the five new preflight JSON files and nine
historical anchor JSON files. All 69 entries in the preflight source inventory
are unchanged in the family freeze. The cache-manifest hash, historical anchor
manifest hash, and anchor checkpoint identity recorded in that manifest agree.

The three historical residual arrays were outside this small-file audit. The
two preflight binary files (`prior_matrices.npz`, `gradient_probe_starts.npy`)
are listed with hashes in the freeze but are not present in the local preflight
mirror. Their remote verification is performed by the frozen runner/trainer;
this audit cannot independently verify those binary bytes. No local JSON or
source mismatch was found.

## Actual three-fit completion and isolation scope

| New cell | Status | Epochs | Updates | Windows per epoch | Fit seconds |
|---|---|---:|---:|---:|---:|
| shared-zero | COMPLETED | 12 | 1152 | 3042 | 339.57 |
| independent-zero | COMPLETED | 12 | 1152 | 3042 | 334.56 |
| independent-real | COMPLETED | 12 | 1152 | 3042 | 334.70 |

Each training history contains epochs 1–12 and cumulative updates 96, 192, …,
1152, agreeing with B32 and the final two-example batch. Each model has
386726720 instantiated parameters, seed 2021 and the same initial state digest
as the soft-loop preflight. The shared trainer uses both fixed normal fit
segments, all declared windows and all 12 epochs; this is completion of the
**declared budget**, not evidence of optimization convergence or multiple-seed
stability. The loss records are finite and satisfy target loss + 0.005 ×
contrastive loss within 1.2e-9. Each fit's 66 source-inventory entries match the
local frozen files, its manifest inventory, and its recorded mask freeze.

All three selected checkpoints have exact validation1 replay (maximum absolute
difference 0.0), and their recorded model-state digests before/after evaluation
match. The original and Slurm-transfer six-cell preflight checks are byte-identical:
all six have zero blocked-attention mass and matching CUDA forward RNG; the
three historical anchors replay exactly. Unlike the loop observer test, this
mask preflight's cross-cell RNG assertion explicitly compares CUDA RNG only.

Both actual trained independent cells record `exact: true`, maximum absolute
difference **0.0**, and `state_unchanged: true` in
[independent-zero/trained_independence.json](/home/leo/Documents/Codex/2026-10-11/wo/outputs/catch-completion/results/completion/mask-v1/independent-zero/trained_independence.json)
and
[independent-real/trained_independence.json](/home/leo/Documents/Codex/2026-10-11/wo/outputs/catch-completion/results/completion/mask-v1/independent-real/trained_independence.json).
The corresponding
[probe implementation](/home/leo/Documents/Codex/2026-10-11/wo/work/remote-files/experiments/completion/mask_closure.py:155)
uses each cell's selected checkpoint, normal record 3's first 2048-point window,
paired RNG 302021, and swaps the three extra-context slots between zero and real
values while holding the first 29 channels fixed. It compares all 15 target
residual waveforms; unchanged target inputs make this equivalent to equal target
predictions for that probe.

This supports **fixed-checkpoint forward isolation from the tested extra-context
replacement**. It does not imply identical independent-zero/independent-real
trained weights, immunity to every possible numerical input, absence of all
cross-channel training effects, or source-closed causal isolation. Shared model
weights and the all-token contrastive objective can couple training. The six-cell
preflight explicitly records 369923392 gradient-bearing parameters for independent
masks versus 369948992 for frequency/shared masks, a difference of 25600. Equal
instantiated parameter counts must therefore not be presented as equal effective
trainable capacity. The shared-zero cell is not supposed to pass an independent
mask isolation test.

The evidence supports proceeding with the already frozen family and the planned
mask analysis. Its performance gates, density match, and scientific comparison
remain to be evaluated from completed results; no conclusion about superiority,
novelty or attack performance follows from this preflight audit.
