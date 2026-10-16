# Frozen simple comparators on the same interventions

The pilot's gate compares against self and is not a claim of superiority to simple
baselines. Existing PCA/IF from relations/baselines-2021 use the identical15targets,
fit intervals/scaler and normalcalibration. Their published128point perturbations
already exist; PCA's81.71% newcoverage and0.216%normalFPR are stronger than the
single-seed shuffled-dual77.65%/1.417% on those two dimensions.

Before proposing a useful learned method, run the SAME frozen PCA/IF on all720
duration cases and288range-valid semantic cases. Reuse models.pkl and thresholds
verbatim; no training, new scores, calibration, channel selection, test/train4.
Verify all five historical normal replays exactly and the240existing128point case
results. For normaltrain3 exclude its first5points to match the self-history domain.
Copy the intervention metadata from the completed pilot, without amplitude changes.
PCA gets squared-residual attribution; IF gets no invented channel attribution.

One ordinary CPUjob,10minute cap. This comparison is an addendum after the pilot,
not a retroactively preregistered initial candidate. Retain the original declared
gate and the fact the negative control passes it, even if the simple baseline
dominates detection/FPR. Compare localization as a separate outcome. The additional
neural seeds study the reproducibility of the surprising control ordering, not an
assumed improved method.
