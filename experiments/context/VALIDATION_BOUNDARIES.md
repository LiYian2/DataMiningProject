# Evaluation boundaries after the first context pilot

The official pinned HAI23.05 release has four normal recordings and only two
attack recordings. There is no HAI23.05 test3 to reserve. Source: official repository
tree at2a814cebc9a66b06c9e5cd545e2d72e65d383737 and technical manual v4,p1.

- Previous frozen test2 comparison: valid for the previously frozen models only.
- New methods on test1/test2: exploratory/development evaluation. Labels are not
  used for fitting or thresholds, but these records have already informed research.
- First conditional pilot on normal train2: fixed before its scores were read.
- Subsequent diagnosis/refinements using train2: development evidence; do not call
  this an untouched method-selection holdout merely because it is outside fitting.
- Reserve **normal train3 and train4, including their paired End views**, for a later
  frozen normal-transfer/false-alarm check. No feature values, distributions or
  model scores from them have been used in this new phase. File counts/durations
  in the public manual are metadata, not unseen-feature evaluation.
- Synthetic perturbations of normal data: intervention targets are known, but
  these do not substitute for real attack validity or independent attack trials.
- There is currently NO fresh real-attack confirmation set within this fixed
  HAI23.05 release. State this limitation in any new-method result. Do not relabel
  old recordings, paired End signals or new seeds as an independent attack holdout.

Any future normal-coverage expansion must assign train3/train4 roles before loading
their values. Keeping both reserved is the default. A broader external validation
would require a separately justified protocol; no new dataset is launched here.

## Subsequent bounded confirmation decision

After freezing the local predictor family, TRAIN3_FREEZE.md assigns paired normal
train3 to one confirmation of those exact saved candidates. Source hashes were
written before fetching train3 values. Train4 stays reserved. Any later CATCH
architecture using these results must call train3 development information. There
is still no fresh real-attack holdout in HAI23.05.
