# Graph Stage A — parent source review

2026-10-18. Reviewed graph_design.py, graph_stage_a.py, graph_run.sh and
GRAPH_PROTOCOL.md against the actual controlled_mask, strict_attention, CATCH
forward path, reference config, scaler/data manifest and historical evaluation.
No GPU/model forward or training was performed in this review.

No blocking source issue remains. The imported-source filter initially included
the repository's .venv; it was corrected to experiments/ and CATCH/ before the
freeze. Runtime library versions are separate metadata. AST and Bash syntax pass.

Executed the small pure Boolean graph certificate with the actual29 column names:
260/260 prohibited known edges remain two-hop reachable in the naive graph;
correct/wrong1/wrong2 each have132 allowed entries, identical named-node degrees,
the specified component sizes and D/Z pairs. Wrong graphs each change72 entries
from correct and64 from each other. JSON serialization succeeds. This establishes
possible graph support, not the strength of actual trained-network propagation.

The runtime restriction preserves the full original Gumbel sample before masking,
updates last_mask and retains strict pre-softmax exclusion at all three layers.
Protected-block input replacement must preserve final prediction/residual exactly;
global DC may change. Uninstall must restore all ordinary outputs and RNG exactly.
These runtime properties remain **unverified until the actual GPU run**.

Matched normal replay uses original B1 float32 layout, absolute-window RNG formula,
float32 residual subtraction and original score helper. Perturbations change only
one unscored command in512 central points; all15 target inputs remain unchanged.
The dose uses sqrt(original scaler.var_)/scale_, not an assumed unit SD. The four
commands and all zero-dose cases are retained. Four target-case proportions use
fixed calibration RMSE denominators; no selected seed, threshold or target subset.

The20 input paths contain only original normal train1/2, their calibration and
validation anchors, and the fixed checkpoint. They exclude train3/train4/attacks.
The original comparison is one training seed with two inference streams.
All358 forwards,256 cases and1024 target responses must complete. Timeout and
integrity failures remain FAILED with retained inputs/RNG; a completed scientific
gate failure is STOP. Both status and manifest must be complete before using gate.

The first run is at most300 seconds. Graph closure is a design restriction, so its
zero spillover alone is not a scientific performance gain. The entrance gate only
justifies separately reviewing a matched training protocol; it cannot launch fits
or establish useful normal prediction, robustness or attack-detection improvement.
