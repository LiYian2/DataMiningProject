# A mild soft-loop prior did not improve sustained alarms

The complete, prospectively frozen CATCH family finished in Slurm job13144730
(1497 seconds, exit0:0, source d07f1a3). The independent
[results audit](reviews/loop-completion-results-audit.md) passes. The scientific
decision is **STOP: eight of sixteen checks pass, eight fail**. No further fit,
stronger coefficient, score substitution or extra seed is justified for this
fixed question. This does not rule out other physical constraints.

## What was actually tested

The unchanged R50 reference and four new fits use the same base29 inputs,21 zero
slots, full15 target loss, seed2021 and386726720 parameters. Each new fit completes
12epochs/1152updates and selects epoch11 using normal validation. Physical-main,
full-role-shuffled, one-tenth physical strength, and generic sparsity all run.
The primary coefficient0.00030057065500668816 comes from a frozen two-batch initial
gradient rule. There is one seed and eight dependent probe backgrounds; no
statistical significance, convergence or equivalence claim is made.

The physical penalty addresses260 directed cross-group edges among342 known
nonself edges. Self, unknown and padding slots are directly exempt; shared
training can still change them. The full-role shuffle changes124 directed
entries while preserving edge count and the degree multiset. The generic
control penalizes all342; it is not a second physical interpretation.

## Successful average matching, small actual intervention

On pooled normal validation windows, known-edge expected density is
0.499056284 for reference,0.498859341 for physical, and0.498856428 for generic1.
Physical minus reference is only **−0.019694393 percentage points**. Generic1
matches physical on its first attempt: actual gap **0.000291281 percentage
points**, well within the frozen0.5pp tolerance. No generic2/3 was run.

The close match controls this one pooled statistic. Per-query and per-frequency
patch probabilities remain different. Some local probabilities increase, and
sampled mean density increases0.022056pp relative to reference. The initial
gradient ratio does not establish a strong learned graph intervention. Therefore
the negative result concerns this mild preference at the fixed budget, not a
test of a strongly enforced physical graph or causal topology.

## The operational gate fails despite low normal false alarms

TIME is the frozen primary score. Physical validation1/validation2/train3 normal
FPRs are1.4160%,0.6775%,0.3938%, all below2%; MSE/reference ratios are
1.002867,0.999756,1.000671, all below1.05. These six guardrails and the two
implementation/matching checks pass.

| Fixed digital step | Reference interior | Physical interior | Shuffled interior | Generic interior | Physical post128 |
|---|---:|---:|---:|---:|---:|
| 128 points | 0% | 0% | 0% | 0% | 7.9980% |
| 512 points | 0.1674% | 0.1795% | 0.1628% | 0.1721% | 11.8978% |

Interior trims32 points from both ends; denominators are15360 and107520 across
240 paired probes per length. Post128 counts newly alarmed points after the edit,
with denominator30720. All six physical-versus-control interior gains miss the
required5pp; both post128 rates exceed5%. The one-tenth arm cannot replace the
predeclared candidate after these outcomes.

All five models hit every step under TIME/JOINT, yet have zero128-step interior
coverage. This directly illustrates why event hit cannot stand in for sustained
response. Thirty of96 valve probes at length128 and31/96 at512 exceed the stated
0–100 range; all are retained as digital perturbations, not certified feasible
physical attacks. LP interior is not the whole-interval coverage used by M6.

## Practical implication and limits

Extra structure must demonstrate a useful change in what the alarm detects,
in addition to changing learned probabilities or preserving normal MSE. This
prior leaves the ordinary own-content/own-RevIN path intact; it does not repair
the separately diagnosed full-window shift symmetry. Those facts explain why
the two hypotheses should not be conflated; they do not uniquely explain every
observed failure.

The reusable contribution is the controlled evidence chain: correct versus
shuffled knowledge, density-matched sparsity, actual intervention measurements,
normal transfer, interior coverage and subsequent alarms. These modules have
prior art, and this round did not produce an improved detector. No attacks or
train4 were used by this family. Full CSVs, all score forms, all tried cells and
negative gates remain in `results/completion/loop-summary-v1/`.
