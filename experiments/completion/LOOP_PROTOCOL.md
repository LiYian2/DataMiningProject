# Does documented loop structure add value beyond sparsity?

2026-10-17. This bounded comparison completes the original proposal's CATCH
soft-loop question. It does not reopen failed interface/readout candidates.
Read `LOOP_DESIGN.md` for documented group membership, exemptions and prior art,
and `LOOP_PREFLIGHT.md` for the implementation/gradient-strength checks.

## Fixed arms and budget

Use the unchanged ordinary reference2021 as the no-prior anchor after exact
replay. Four new full fits are mandatory: physical-main, shuffled-main,
generic1, physical-weak. Generic density matching permits at most two additional
fits. No other group shuffle, prior strength, context set or model grid is
authorized by this protocol. The weak arm is sensitivity evidence, not an
alternative candidate selected after looking at results.

The actual main lambda is frozen from the two-batch normal-fit gradient rule.
Correct and shuffled use that same value. Weak uses main/10. All models retain
29 original inputs in50 slots, target15 reconstruction+.005 original all-token
contrastive loss, original own-RevIN/content path, 386726720 parameters, seed2021,
2048 windows/stride128, batch32, paired window orders/RNG, 12 epochs/1152 updates,
Adam1e-4 backbone/1e-5 mask, and selection by pooled normal-validation target MSE.
There is no early stopping, clipping beyond a nonfinite check, or changed score.
Actual edge probabilities are sigmoid(2a) for the existing [a,-a] sampler.

The extra objective is lambda times the mean probability on the arm's penalized
edge set. Physical and full-matrix shuffle each penalize260 directed edges;
generic penalizes all342 directed nonself edges among the same19 known nodes.
No new trainable parameters are added. The shuffle permutes entire prior roles,
including the FC↔LC exemption; it preserves edge count and degree multiset.
Unknown/padding/self edges are exempt from direct loss but not necessarily from
indirect shared-weight effects. Different control loops are physically coupled:
this is a test of a soft locality preference, not a certified causal graph.

## Bounded density matching

Match the selected-checkpoint expected probability averaged over the same342
known off-diagonal edges and all validation1/2 windows. Aggregate by the number
of edge observations. Do not use full50 density, MSE, train3, digital probes or
attack metrics to choose the generic arm. Save sampled/global/per-patch density
as diagnostics alongside the matching statistic.

Generic1 starts at main lambda. The absolute density tolerance is0.005 (0.5
percentage points). If unmatched, multiply lambda by4 when density is too high,
or divide by4 when too low. With two tries, stop if density is flat or increases
with strength. If target density is bracketed, choose the third lambda by linear
interpolation of density against log(lambda); otherwise repeat the factor4 step
in the needed direction. Stop at a match or three fits. Ties in closest density
choose the earlier attempt. Preserve EVERY attempted fit and its performance.

An unmatched closest arm remains descriptive evidence, not a density-matched
control. In that case no claim that physical semantics beats generic sparsity
is permitted, and no more matching/search is added. A nonmonotone response is
reported as an inconclusive density control under this budget.

## Outcomes, mechanisms and stopping

Save all five normal periods, residuals, channel errors and time/frequency/joint
scores. Joint remains time+.05frequency. Every form has its own q99 on pooled
calibration1/2, with strict score>threshold. Check exact checkpoint replay and
unchanged evaluation state. Save normal edge densities at selected weights;
compare physical cross-loop probabilities to the reference using the same
matrix, not each arm's differently defined penalized subset. A live nonzero
gradient plus changed learned probabilities establishes an active intervention;
unchanged density/output is not evidence against all possible useful priors.

The fixed digital-probe grid is8 uniformly spaced train3 windows ×15 targets
×two signs ×step lengths128/512 =480 cases/model. Inject±3 training SD on one
target, with a centered interval and identical evaluation RNG. Keep all targets,
range violations, misses and pre-existing alarms. Save full residuals, whole
interval coverage, newly alarmed coverage, interior coverage (trim32 per end),
post128 new alarms, hit/rank/joint retrieval and all three scoring forms. These
are dependent digital interventions, not physically validated attacks.

The sole candidate for promotion is physical-main with TIME score. Promotion
requires: (1) implementation checks passed and normal density matching succeeded;
(2) validation1, validation2 and train3 each have FPR≤2% and MSE≤1.05×reference;
(3) mean newly alarmed interior coverage for BOTH lengths improves by≥5pp over
reference, full-shuffle and matched generic; (4) mean post128 new-alarm coverage
is≤5% for both lengths. Report unconditional coverage and hit rates separately;
hits do not substitute for interior coverage. Report all per-target/background
contrasts; one seed/eight backgrounds give no significance/equivalence claim.

If any gate fails, preserve the scientific or control limitation and STOP this
fixed prior family. No three-seed grid, stronger-prior rescue, threshold change,
target deletion or weak-arm promotion. A failed prior can still answer whether
the specified engineering preference helped under this training contract.
If all pass, freeze a separate finite paired2021/3021/4021 confirmation before
running it; include matching controls at each seed. This protocol alone does
not authorize the follow-on experiment design or opening train4.

The two previously inspected attack records are not holdouts. Their evaluation
is not needed to select lambda or decide this normal/probe gate. Only a useful,
stable candidate may motivate a separately frozen descriptive attack table.
Train4 remains unread throughout this round. Report algorithmic prior art and
the difference between new controlled evidence and invention of a new module.

Estimated cost is4–6 full fits (roughly25–45 minutes of measured A40 training)
plus preflight and saved-array/probe evaluation. Use each20-update profile for
actual scheduling; keep one GPU job with4 CPU threads, and at most one4-thread
CPU analysis in the allocated8-core container. Never execute on a login node.
The reused normal evaluator also performs its historical240 step128 forwards;
the extended480-forward pass retains residuals and all scoring forms, so the
actual count is720 probe forwards per selected model, with480 unique cases.
