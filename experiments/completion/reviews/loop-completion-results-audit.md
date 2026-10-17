# Independent audit of the soft-loop family

2026-10-17. **Final independent verdict: execution COMPLETED; scientific decision
STOP.** All four mandatory fits and the unchanged reference evaluation completed.
Generic1 matched on its first attempt; no additional generic fit was needed or
run. Independent recomputation gives eight passing and eight failing gate checks.
No models, SSH or new experiments were run by this audit; only saved small tables,
JSON and source were read. Frozen training is unchanged. No further GPU work is
needed for this fixed family.

## Verified execution and denominators

Each of the five completed folders has 70 source-inventory entries agreeing with
its source files and the frozen family manifest (including the family's own
freeze-file hash), COMPLETED status and exact validation1 replay with maximum
absolute difference zero. All share the saved prior design. Reference is an
unchanged checkpoint evaluation, not another fit. The four completed fits each
have 12 epochs, 1152 cumulative updates, seed 2021, 386726720 parameters and the
same initial digest; each selects epoch 11 by normal validation target MSE. Every
logged objective reconstructs as target MSE + .005 contrastive + lambda prior;
validation selection excludes the added penalty. The correct/shuffled lambda is
0.00030057065500668816, and weak is one tenth. Both attack-data and train4-use
flags remain false.

For every cell I independently checked all 15 normal-score rows, 75 channel-error
rows, 1440 score-specific probe rows and 125 normal density-window records. Normal
periods use the cache's actual guarded splits: validation [198656,231424),
calibration [233472,266240), for each of records 1/2; train3 contributes its first
61 complete 2048-point windows. The density grid is therefore 16+16+16+16+61.
Every B1 density window counts 29 frequency patches ×342 known nonself edges
=9918 observations. The 29-patch and 19-query vectors each average back to the
saved known-density scalar within 1e-12. Pooled validation uses all 32 windows.

Each model has exactly 480 unique probes, represented under all three scores.
Each length has 240 cases: eight fixed backgrounds ×15 targets ×two signs. Case
keys, backgrounds and targets agree across cells. Coverage fractions reproduce
integer alarm counts. The pooled interior denominators are 240×64=15360 at
length128 and 240×448=107520 at length512. The post128 denominator is always
240×128=30720. Per-target, background and sign strata retain respectively 16, 30
and 120 cases per length/score. These are dependent interventions from one fitted
seed, not 480 independent data or training replicates.

Every normal-score threshold equals the corresponding saved cell/form q99; TIME,
FREQUENCY and JOINT all remain present. There is no score-form or weak-arm
selection. The calibration arrays and large model/residual bytes are outside
this small-file audit; their runtime checks are recorded by frozen source.

## Actual structure change is mild and nonuniform

The frozen initial-gradient rule produced a nonzero active prior. Its actual
learned effect must be quantified separately from that initial 10% convention.
The table below is generated from the saved density/probe files. Coverage uses
the whole injected interval; interior trims 32 points at each end; post128 counts
new alarms after injection. All displayed coverage values are percentages.

| Cell | Validation known342 expectation | Validation common physical260 expectation | TIME128 coverage | TIME128 interior | TIME128 post | TIME512 coverage | TIME512 interior | TIME512 post |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| reference | 0.499056284 | 0.499165948 | 19.4141% | 0.0000% | 7.9232% | 6.1182% | 0.1674% | 12.2135% |
| physical | 0.498859341 | 0.498988502 | 19.0820% | 0.0000% | 7.9980% | 6.2118% | 0.1795% | 11.8978% |
| shuffled | 0.498915473 | 0.499084034 | 19.3164% | 0.0000% | 7.7507% | 6.0710% | 0.1628% | 11.9499% |
| physical-weak | 0.499005225 | 0.499136021 | 18.9225% | 0.0000% | 7.9753% | 5.9823% | 0.1637% | 11.8620% |
| generic1 | 0.498856428 | 0.499035413 | 19.5345% | 0.0000% | 7.9525% | 6.1133% | 0.1721% | 12.2103% |

The `common_physical_expected` statistic uses the same correct 260-edge matrix
for every model, including the shuffled model. Comparing each model's own
penalized subset instead would confound physical edges with differently defined
subsets. The full role shuffle keeps 260 penalty entries and the degree multiset,
including permuted exemptions; it changes 124 directed entries. Unknown/self/
padding entries are exempt from direct penalty, not guaranteed unchanged under
shared-weight updates.

Physical minus reference on validation is only **−0.019694393pp** in known342
expected density and **−0.017744570pp** on the common physical260 edges. Sampled
known density instead changes **+0.022055858pp**. Train3 known expectation changes
−0.025472946pp. The model remains near 0.5 expected density; this is not strong
sparsification or evidence that a restrictive physical graph was tested.

The change is not uniformly zero: the largest absolute validation-average query
difference is 0.413438760pp (P1_PCV02Z, an increase); the largest single-window/
query difference is 4.274081419pp. The largest average patch difference is
0.254839983pp. Aggregate density can conceal increases and decreases by channel
and frequency patch. The predefined generic tolerance, **0.005=0.5pp**, is about
**25.39 times** the physical−reference known-density change. This tolerance is
permissive relative to the intervention, but it is not the realized matching error.

Generic1 actually matches very closely: physical/generic known expectations are
0.49885934051670927 and 0.4988564277036469, an absolute gap of
**2.912813062e-6 =0.000291281306pp**. This is only about 1.48% of the physical−
reference expected-density shift. The first fit at the main lambda meets the
frozen rule, so stopping after one generic attempt is correct. The selected
control was not chosen by MSE, FPR or detection.

Even this close scalar match is not a local match. Physical−generic's maximum
absolute validation-average query difference is 0.056376348pp and average patch
difference is 0.128754440pp; the corresponding largest window-level differences
are 0.561289688pp and 1.227490742pp. The average of the same physical260 edges is
0.4989885022454354 versus generic's 0.4990354125983626. Report both the achieved
close pooled match and the remaining local differences. Neither means that a
large restrictive physical graph was imposed.

## Completed primary gate: eight pass, eight fail

The sole candidate remains physical-main/TIME. Its validation1/validation2/train3
FPRs are 1.4160%, 0.6775%, 0.3938%; its MSE/reference ratios are 1.002867,
0.999756, 1.000671. Those six normal guardrails pass. This does not rescue the
separate duration and aftermath requirements.

At length128 the physical interior is **0/15360**, equal to reference and
shuffled. At length512 it is **193/107520**, versus reference 180/107520 and
shuffled 175/107520. The respective gains are only 0.012090774pp and
0.016741071pp, far below the frozen 5pp requirement. Weak has 176/107520 and
cannot replace the nominated primary.

Both physical post128 guards fail: **2457/30720 =7.998046875%** at length128 and
**3655/30720 =11.897786458%** at length512, against the maximum 5%. Reference has
2434/30720 and 3752/30720 respectively. An apparent reduction in the second
post-period still does not satisfy that guard.

Generic1 has 0/15360 and 185/107520 interior alarms. Physical therefore gains
0pp and only 0.007440476pp over the matched generic, again below 5pp. All six
reference/shuffle/generic interior comparisons and both post128 guards fail.
Implementation, matching and the six normal guardrails pass: exactly eight pass
and eight fail, with no unassessed checks. The mandatory controls all completed;
STOP reflects the frozen scientific gate, not an incomplete or failed job.

All five completed cells hit every digital step under TIME and JOINT, yet all
have zero length128 interior coverage. Physical has nonzero TIME512 interior in
only 35/240 cases; its largest per-target mean interior coverage is 0.8510%, and
two of eight background means are exactly zero. FREQUENCY alone has no hits or
interior coverage in these probes. These observations prevent interpreting
100% event hit as sustained state detection or choosing a different score after
seeing outcomes. The extra rows after injection also contain new alarms.

Thirty of 96 valve probes per cell/score at length128 and 31/96 at length512 have
some injected values outside 0–100. All remain reported; the probes are digital
perturbations, not experimentally established feasible physical attacks.

## Interpretation, closure and research value

The correctly recorded small changes show the implementation affected learned
probabilities. They cannot establish that a strong, well-identified physical
structure failed, nor that engineering knowledge generally cannot help CATCH.
The ordinary own-content/own-RevIN route remains; this prior adds a preference to
mask probabilities and does not repair the already documented full-window shift
symmetry. These are distinct mechanisms.

The final audit checked the complete family action record: reference evaluation,
physical, full-shuffle, weak and generic1 fits, then the summary, all COMPLETED.
The family freeze hash matches the executed record. There was no second/third
generic attempt after the first match, no missing mandatory control and no weak
candidate substitution. Four fits consumed about 22.66 minutes of recorded fit
time; the recorded family wall time was about 24.93 minutes.

The final summary's 66 input hashes, 20 output hashes and eight source hashes all
match. I independently recomputed every 4992 probe contrast and 72 density
contrast, all target/background/sign means, 870 patch-density rows and 570
query-density rows. All combined normal/channel/probe observations preserve the
original cell rows. Complete unique grids, all 7200 score-specific probe rows,
48 new-fit epoch rows and all 16 gate values agree. The MATCHED decision uses
only the saved validation density and follows the frozen first-attempt rule.

No additional GPU work is needed to complete this fixed LP family or the already
closed M6 comparison. Do not add stronger-lambda rescue fits, select weak/JOINT,
open attacks/train4, or spend three seeds confirming a candidate that failed the
prospective utility gate. This is a closure recommendation for these bounded
questions, not a claim that all useful physical priors have been exhausted. The
small intervention and scalar-only match limit any broad negative conclusion.
If a future project asks about strong structural constraints, it needs
a new, justified hypothesis and a prospective achieved-intervention criterion;
that is not unfinished work hidden inside this failed family's scope.

The defensible research contribution is controlled evidence about a specific
CATCH interface and evaluation assumptions, with incorrect-knowledge and sparse
controls. Together with M6, this closes the gap between added information,
learned routing, and an operationally useful alarm: normal fit, event hit,
sustained interior coverage, post-event alarms and target retrieval cannot be
substituted for each other. This is a coherent empirical insight and a useful
experimental artifact; it is not evidence of an improved detector. As already
documented in LOOP_DESIGN.md, physical graph regularization,
Gumbel/Bernoulli masks and variable grouping have direct prior art. This is not a
new invention of those modules. Novelty cannot rest on a claim of strong graph
constraints unsupported by the actual density changes, or on promoting an
unsuccessful arm by changing the outcome after the fact.

My independent closeout opinion is that the narrowed empirical story is now
sufficiently coherent and useful for a substantial course research project:
credible reproduction, explicit information-path limits, completed input/routing
controls, and operational coverage/localization criteria lead to consistent
conclusions without manufacturing an improved method. Its novelty is in the
specific controlled evidence and synthesis, not a new graph-prior algorithm;
publication-level algorithmic novelty or a course grade is not established by
this review. More GPU exploration is not the present bottleneck. Clear claims,
negative-result retention and end-to-end reproducibility are.

The planned fresh-reference raw-attack inference and independent CPU metric
recalculation still belong to delivery verification. Complete them with the fixed
checkpoint, preprocessing, scores and thresholds before claiming a clean full
rerun. They require no new training or prior modification and do not reopen LP's
scientific gate. This audit of saved LP results does not certify those separate
delivery checks in advance.


Evidence: [family execution](/home/leo/Documents/Codex/2026-10-11/wo/outputs/catch-completion/results/completion/loop-v1/family_execution.json),
[final gate](/home/leo/Documents/Codex/2026-10-11/wo/outputs/catch-completion/results/completion/loop-summary-v1/gate.json),
[generic matching](/home/leo/Documents/Codex/2026-10-11/wo/outputs/catch-completion/results/completion/loop-summary-v1/generic_matching.json),
[complete summary manifest](/home/leo/Documents/Codex/2026-10-11/wo/outputs/catch-completion/results/completion/loop-summary-v1/manifest.json).
The original proposal's explicitly reduced full-crossing/SWaT scope and final
report/reproducibility deliverables remain separate completion questions; this
LP audit must not silently certify them.
