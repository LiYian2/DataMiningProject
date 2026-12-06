# Physical-prior inference and reporting

This adapter closes the predeclared nine-fit extension. It never changes the
primary evaluator, checkpoint selection, model, training budget or input scope.
All twelve candidates (physical/shuffled/generic/none × three seeds) use family
`physical`; the immutable ID supplies the prior variant. The three no-prior fits
and their exact-checkpoint best/terminal predictions are reused from the complete,
SHA-authenticated main package. No duplicate main inference is needed.

Freeze only after secondary_control formal-audit passes all nine prior fits and
three references. Both normal-selected best and common-U terminal checkpoints
are verified and cataloged separately. No-prior arrays are admitted only from a
main catalog with exactly matching seed, checkpoint, input, L and draw count.

Before new prior attack prediction, every unique selected/terminal checkpoint
finishes normal calibration and train3/4 prediction plus an exact normal graph
diagnostic. Graph probabilities use sigmoid(2 logit), the same generator and
fixed validation-window list as physical.validation_density; average patches and
windows within each record, then weight train1/2 equally. The diagonal is fixed
one; report all 812 off-diagonal edges and every expected row degree. Export the
full expected matrix and record matrices. These are expected mask probabilities,
not recovered causal edges. Unknown-node and FC/LC exemptions remain exactly
those of physical.design; no new group mapping or strength is selected here.

The unchanged evaluator calibrates each candidate from train1/2 normal outputs.
Use both R128/RL, the shared supported q95/q90 rule, the full quantile sensitivity
grid, strict >, partial-report treatment and all52/direct13 event denominators.
Freeze both catalogs, all normal arrays, graph diagnostics, thresholds and all
eligible checkpoint hashes before any new prior test prediction. Predict all
best and terminal test arrays before metric evaluation may read labels. Prepared
input, timestamp, label and event bytes are checked against the bound manifest.

Summary keeps raw candidate/seed/record outcomes and all adverse/null contrasts:
physical−none, physical−shuffled and physical−generic. AP pairs each record/seed
first, then averages test1/test2 AP equally before seed mean/sample SD. Best and
terminal comparisons remain explicit. Normal MSE, density, row-degree and
recorded training gradients accompany detection/report metrics. Recompute the
physical/generic density mismatch separately for each seed and checkpoint
choice; >0.005 is labeled unmatched. Paired per-edge differences include all
812 edges, including exempt edges that can still change indirectly.

Commands (no command submits jobs):

```sh
python -m experiments.redesign20261118.secondary_inference freeze --package-dir PKG --data-dir PREP --main-package-receipt MAIN
# Schedule each independent normal worker from PKG/worker_plan.json using the existing GPU job wrapper.
python -m experiments.redesign20261118.secondary_inference normal --package-dir PKG --candidate prior-physical-2021 --choice best --device cuda:0
python -m experiments.redesign20261118.secondary_inference calibrate --package-dir PKG
python -m experiments.redesign20261118.secondary_inference freeze-attacks --package-dir PKG
# Then schedule attack workers from the same immutable plan.
python -m experiments.redesign20261118.secondary_inference attack --package-dir PKG --candidate prior-physical-2021 --choice best --device cuda:0
python -m experiments.redesign20261118.secondary_inference evaluate --package-dir PKG --choice best
python -m experiments.redesign20261118.secondary_inference evaluate --package-dir PKG --choice terminal
python -m experiments.redesign20261118.secondary_inference summarize --package-dir PKG
```

Completed workers authenticate and reuse their receipts. Failed partial outputs
remain in place and require diagnosis; the adapter does not silently overwrite
them or change their checkpoint. Normal and attack workers can run independently
per checkpoint under the existing per-GPU concurrency limit. No new fitting,
hyperparameter search, model choice or tertiary experiment is introduced.
