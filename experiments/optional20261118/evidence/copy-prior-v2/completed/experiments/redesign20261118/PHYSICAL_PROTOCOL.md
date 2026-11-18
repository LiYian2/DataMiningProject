# Predeclared secondary physical-prior block

This block follows the complete main package and adds nine formal fits to the
existing B/frequency reference (three seeds per physical, shuffled, generic).
All model/input/loss/checkpoint conventions stay those of the primary B model,
with one additional penalty on effective keep probability `sigmoid(2a)`.

The reviewed existing nineteen-field mapping in
`experiments/completion/loop_prior.py` is transcribed without expanding uncertain
aliases. Unknown nodes have no physical group. The documented FC/LC cross-loop
chain is exempt in both directions. The physical penalty has 260 directed
cross-group edges. Shuffle seed19017 permutes roles within the nineteen known
nodes, including the FC/LC exemptions, preserving group sizes, degree multisets
and 260 penalized edges. All actual pairs are exported from `physical.design()`.
This expresses a soft grouping preference, not a complete physical causal graph.

Generic sparsity penalizes all812 off-diagonal B29 probabilities. Density
matching uses the equal-run mean of ALL812 expected probabilities over the fixed
normal validation windows; it does not hide unknown-node changes by reporting
only the physical subset. Edge density is computed directly from mask logits,
so it requires no Monte Carlo samples and no attack data.

Use seed9001 for all secondary pilots and the main selected L/batch. Each pilot
has a fixed2000 synchronous updates and the same normal checkpoint rule. Fit
physical strengths0.00125/0.005/0.02, select lowest normal validation target MSE,
ties choosing smaller strength. Report all three plus the unpenalized main pilot.
Set shuffled strength to this same selected physical value. Fit five generic
strengths equal to selected_strength×{1/16,1/4,1,4,16}, choose the smallest absolute
normal density mismatch to selected physical, ties choosing smaller strength.
Keep every attempted density; if mismatch exceeds0.005, label the control
"closest tested generic sparsity, density unmatched". Do not extend the grid.

The eight normal-only pilots are additional to the main pilot accounting.
Formal secondary fits use the common main U, seeds2021/3021/4021 and their own
normal-selected checkpoints. Their realized densities and mismatch are reported
again; a pilot density match is not a guarantee for every formal seed. No
secondary result changes the main detector choice, thresholds or analysis.
