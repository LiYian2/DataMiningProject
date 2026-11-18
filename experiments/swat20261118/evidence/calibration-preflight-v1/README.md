# Calibration adapter CPU preflight

The final v4 run passes all 15 checks. It reads no real SWaT values, submits no GPU job, and counts zero formal fits. The native normal loop parity fixture uses seed999, 240×4 generated normal values, a deliberately small 36,800-parameter software model and 33 updates per compared loop. Both the untouched official loop and the split-recording adapter produce bitwise equal terminal/best tensors and CPU RNG, with the scaler restricted to the first160 fit rows. Full production profile configurations are separately asserted.

v1/v2 logs preserve missing unused local optional dependency errors; v3 preserves a fixture construction typo. The parity fixture passed in v2/v3/v4. The final tests also cover role gaps, complete-window tails, unscored positive label-runs, last-minimum ties, float64 q99/q97 comparisons at adjacent float32 scores, immutable bytes, completed outer wrappers and final-main gates. None of these fixtures changes the frozen scientific rules or uses attack performance to choose settings.

The parent calibration_preflight.json records source hashes, final status and the local environment distinction. Formal work runs under the existing remote uv environment and the durable job.py wrapper.
