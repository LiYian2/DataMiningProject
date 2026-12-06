# SWaT Benchmark and Classical Baselines

The reproducible input is the benchmark-format `dataset/anomaly_detect/data/SWAT.csv`.
See the [source guide](../../README.md#swat-benchmark) for access and preparation.
The protocol retains the released configurations for the score and label
profiles and provides separate scikit-learn PCA reconstruction and Isolation
Forest models. Model fitting uses the normal prefix, and the comparison uses
the same scored test prefix for both CATCH profiles and the classical baselines.

The benchmark's released label protocol uses its own pooled-score threshold
and tail padding. The shared-prefix comparison instead applies a normal
validation quantile to the supported scores. See [protocol.json](protocol.json)
for the split and model settings.
