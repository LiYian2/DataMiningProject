# Plotting-only repair, 2026-10-31

Job13429343 (source d69bf21) completed every numerical stage and failed after
8 Slurm seconds at figure creation: `Axes.set` does not accept `linthresh`.
The failed `results/inspection_cases/cpu-v1` is immutable. Its original source
and FREEZE.json remain recoverable at d69bf21; no failure is overwritten.

Use `Axes.set_yscale('symlog', linthresh=1)` and set the ylabel separately.
This does not change any array, score, threshold, case rule, denominator or
scientific conclusion. The numerical source functions remain unchanged.
The wrapper accepts a new freeze and output directory, and checks every CSV
plus thresholds/case-selection/normal-metadata JSON byte for byte against v1
before drawing. The new freeze is FREEZE-v2.json; output is cpu-v2. The CPU
budget remains 2 cores, 8GB and 5 minutes, with no model forwards or fits.
