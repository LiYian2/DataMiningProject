# SWaT independent calibration v2: recorder repair

This is a versioned implementation correction to the unchanged six-identity independent-calibration experiment. It preserves v1 source, freeze, receipts and all failed attempts. No v1 checkpoint is adopted as a completed model or loaded to resume training. Fresh v2 jobs initialize the original six seeds from scratch. The original main package, earlier official Table 2 and all unrelated experiments remain unchanged.

The concrete v1 defect is in normal validation recording. Native `EarlyStopping.best_score` holds a NumPy validation scalar. At epoch two, the recorder's selected comparison therefore returns `numpy.bool_`; `json.dumps(row)` rejects it after native selection/checkpoint saving has already occurred. Two released label attempts failed at this recording point, without terminal/optimizer/RNG continuation state. Three released score attempts had independently failed earlier with the frozen forward-finiteness `FloatingPointError`. Subsequent v1 stable attempts and the never-started remaining label attempt are separately accounted by the root's retirement/cancellation evidence; they are not reused by v2.

`calibration_v2.py` obtains the authenticated original `training_adapter` function and makes exactly this one-line in-memory replacement:

```python
selected = self.best_score is None or -float(val_loss) >= self.best_score + self.delta
# becomes
selected = bool(self.best_score is None or -float(val_loss) >= self.best_score + self.delta)
```

The original file is not edited. Both function source hashes and exact before/after strings are frozen. The native `EarlyStopping`, optimizer order, native training/validation loaders, losses, model architecture, random draws and `train_model` remain unchanged. The fit body is reused verbatim; only stable admission now authenticates actual v1 failure receipts instead of expecting fictitious v2-local failures. Focused fixtures reproduce the original NumPy-bool failure, exercise float32/float64 improvement/tie/worse decisions and compare three real normal-only epochs against unchanged native training for terminal/best tensors, RNG, fit-only scaler and last-tie selection. The tiny CPU fixture is a software check, not a formal fit. A separate GPU smoke may check published capacities without becoming a formal model.

All scientific choices remain those in `calibration_protocol.md`: 495000 normal points, 449919 test points/54621 positives/35 full-population positive label-runs; exact 51 channel names/order; 60/20/20 chronological roles with common gap2047; fit-only scaler; score L2048/batch32/max3epochs and label L192/batch64/max5epochs with their complete distinct published configurations; patience3 and native last minimum tie; best-only scoring; one native stochastic draw; independent normal q99 primary/q97 secondary using identical saved calibration scores and explicit float64 strict comparisons; complete nonoverlap windows, no padding, native support plus a separately labeled common prefix. No test result, performance threshold, hyperparameter, training budget or convergence rule is changed.

Fresh package: `results/swat20261118/calibration-v2`. Frozen metadata retains the original scientific scope/schema and adds `version:2` and `amendment`. The amendment binds the v1 freeze, the exact recording patch, fresh-initialization policy, fixed score-stable/label-released modes, three actual score numerical failures and the two actual label recorder failures. Every predecessor descriptor includes native receipt, terminal failed outer receipt and all originally hashed outputs. Admission verifies source, cell, old freeze and error identity. No v2 released-failure placeholders are created. Original incomplete best files remain failed-attempt evidence only. Model freezing includes this cross-package lineage as authenticated members.

Root owns all submissions and concurrency. Every compute/metadata producer remains a direct child of the existing two-thread job wrapper. Unique commands are:

```sh
PY=.venv/bin/python
P1=results/swat20261118/calibration-v1
P2=results/swat20261118/calibration-v2
$PY -B -m experiments.swat20261118.calibration_v2 freeze --package-dir "$P2" --previous-package "$P1" --main-receipt results/redesign20261118/main-package-receipt.json --job-name swat-calibration-freeze-v2 --threads 2
$PY -B -m experiments.swat20261118.calibration_v2 fit --package-dir "$P2" --id calibration-score-2021 --mode stable --job-name swat-calibration-score-2021-fit-stable-v2 --threads 2
$PY -B -m experiments.swat20261118.calibration_v2 fit --package-dir "$P2" --id calibration-label-2021 --mode released --job-name swat-calibration-label-2021-fit-v2 --threads 2
```

Repeat the two fit identities for seeds3021/4021. `commands.json` provides all six exact fit and fourteen producer downstream commands with unique `-v2` names. Freeze must have native plus outer terminal success before fit submission. The source must be committed and synchronized before freezing. All six selected fits must finish before normal calibration; all six normal thresholds must finish and freeze before any new test values are read. Existing partial/completed/failed output directories are never overwritten.

Downstream summary/control and independent-audit thin entry points are separately frozen before use. They reuse the existing metric calculations, tables, figures, denominator and completion rules, adding the explicit v2 CLI/source identity and cross-package admission audit. No v1 post contract or old artifact is rewritten. Serialized scalers, parameter payloads, arrays, checkpoints and RNG state remain on shared storage with path/size/SHA evidence. Failed work remains counted separately from six admitted formal identities. Three-seed SD stays descriptive; an implementation repair is not a result-driven experiment or a claim of statistical significance.
