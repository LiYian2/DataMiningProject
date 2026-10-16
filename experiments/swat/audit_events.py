"""Post-hoc sensitivity to the longest label run; never replaces primary metrics.

Run after the full experiment. No models, thresholds or primary scores are changed.
The longest contiguous label run is not necessarily a single original attack.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

ROOT = Path(__file__).resolve().parents[2]
protocol = json.loads((Path(__file__).parent / "protocol.json").read_text())
results = ROOT / "results/swat"
start = protocol["train_end"]
n = protocol["test_evaluation_length"]
y = np.load(ROOT / ".cache/swat/labels.npy", mmap_mode="r")[start:start+n]
events = pd.read_csv(results / "full/catch-score-2021/events.csv")
longest = events.loc[events.length.idxmax()]
left, right = int(longest.test_start_index), int(longest.test_end_index_exclusive)
keep = np.ones(len(y), dtype=bool)
keep[left:right] = False
audit = {
    "longest_label_run": longest.to_dict(),
    "positive_points_share": float(longest.length / y.sum()),
    "note": "Post-hoc diagnostic only; primary benchmark unchanged. Exclusion retains all normal points and removes the single longest labeled run.",
    "runs": [],
}
for directory in sorted((results / "full").glob("*")):
    scores = np.load(directory / "test_scores.npy", mmap_mode="r")[:len(y)]
    events = pd.read_csv(directory / "events.csv")
    audit["runs"].append({
        "run": directory.name,
        "AP_without_longest": float(average_precision_score(y[keep], scores[keep])),
        "ROC_without_longest": float(roc_auc_score(y[keep], scores[keep])),
        "macro_event_point_coverage": float(events.fraction_flagged.mean()),
        "median_event_point_coverage": float(events.fraction_flagged.median()),
    })
(results / "long_event_diagnostic.json").write_text(json.dumps(audit, indent=2, allow_nan=False) + "\n")
print(json.dumps(audit, indent=2))
