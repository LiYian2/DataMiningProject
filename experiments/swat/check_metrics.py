"""Only guard the evaluation errors that could invalidate the scientific comparison."""
import numpy as np
from run import metrics, runs

assert runs([1, 1, 0, 1, 0]) == [(0, 2), (3, 4)]
y = np.array([0, 1, 1, 0, 0, 1, 1, 0])
pred = np.array([0, 1, 0, 0, 1, 0, 0, 0])
r = metrics(y, pred.astype(float), pred)
assert r["event_recall"] == 0.5 and r["false_alarm_episodes"] == 1
assert np.isclose(r["f1"], 1/3)  # No point adjustment: one TP, one FP, three FN.
assert r["normal_point_fpr"] == 0.25
assert np.isclose(r["false_alarm_episodes_per_normal_hour"], 900)
perfect = metrics(y, y.astype(float), y)
assert perfect["average_precision"] == perfect["roc_auc"] == perfect["f1"] == 1
print("PASS: interval boundaries, unadjusted F1, event recall, false alarms, score orientation")
