# Independent audit of the versioned calibration repair

The original `audit.py`, checks and protocol remain frozen for the bridge block. This separate CPU consumer runs after the six v2 fits, all normal thresholds, evaluations and summary have completed natively and through their direct two-thread wrappers.

```bash
.venv/bin/python -B -m experiments.swat20261118.audit_calibration_v2 \
  --package-dir results/swat20261118/calibration-v2 \
  --out results/swat20261118/calibration-v2/independent-audit \
  --job-name swat-calibration-independent-audit-v2 --threads 2
```

Before any result array read, it authenticates the v1 freeze and exactly three released score `FloatingPointError` failures plus the two observed label recorder `TypeError` failures, including original outer receipts and all residual output hashes. It verifies the same data/main/configuration/split identities, the exact `bool(original selected expression)` patch metadata, the prescribed score-stable/label-released modes, six fresh v2 fit directories and genuine v2 wrapper commands. Fit inputs may contain the new freeze only; no old checkpoint or RNG input is admitted. The model freeze must retain all predecessor evidence. Terminated v1 stable workers and the one never-started queued label task remain separate execution-ledger records, not recovered models.

After this gate it invokes the unchanged independent saved-array arithmetic in `audit.audit_calibration`: six fits, twelve normal operating points, 24 point rows and all 420 label-run rows (35 runs × 6 fits × 2 quantiles), with the existing exact threshold decisions and metric tolerances. The receipt keeps `scope=swat_independent_numeric_audit`, `module=calibration` and the original counts, adding `version=2` and `recovery_verification`. No new scientific selection or scoring rule is introduced.

`audit_recorder_checks.py` executes the original native validation method and EarlyStopping class on tiny synthetic CPU tensors. It reproduces the second-epoch NumPy boolean failure and compares the independently constructed one-bool repair with the v2 executed function. It checks improving, tied and worsening observations, last-tie choice, patience, model/checkpoint/optimizer tensors, and Python/NumPy/Torch CPU RNG. Failure after native selection can leave a newly saved best checkpoint and only one complete JSONL row; those files do not establish completed training. This is recorder-equivalence evidence, not proof of cross-device determinism or a human clean-checkout replay.
