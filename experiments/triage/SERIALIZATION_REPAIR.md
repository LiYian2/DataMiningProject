# Serialization-only retry, 2026-10-28

CPU13378220 failed after42s while writing confirmation.json. It had completed
all actual-attack, original832 and new832 stress calculations, and all865 replay
checks. NumPy's boolean from the joint-coverage comparison was not JSON serializable.
This is an implementation error in the final record writer, not a scientific
failure or an invalid predictor. The original status/traceback and every product
are retained at results/triage/cpu-v1.

Repair: explicitly cast that comparison to Python bool, use fresh cpu-v2, and
require byte-identical reproduction of every already written CSV/NPY/JSON product
except the failure status and source freeze. No data, thresholds, models,
readout length, aggregation, eligibility, perturbation or acceptance condition
changes. The unchanged-value byte replay is required before GPU submission.

Train4 was first parsed by the original frozen16946a9 job; the new run is a retry
of that prospective confirmation, not another unseen holdout. No outcome-dependent
method change is authorized. The original freeze is preserved as FREEZE-v1.json;
FREEZE.json binds the explicitly repaired source to the same input hashes.
