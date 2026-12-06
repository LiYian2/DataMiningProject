# Independent Numerical Audit

The audit consumes frozen calibration and implementation bridge packages.
It verifies the complete identity matrices, source and artifact digests, native
and wrapper completion records, and the ordering of fit, threshold freeze,
and evaluation. The audit uses stored scores and labels rather than model
forwards.

For independent calibration, reconstruct the normal empirical quantiles by
interpolating adjacent order statistics. Evaluate strict threshold decisions,
unadjusted point metrics, coverage and label-run event metrics. Retain the
common scored prefix and native scored supports separately. Include full-record
label runs even when they have no scored support.

For the label implementation bridge, preserve the original pooled-score
percentile and native tail padding. Recompute decisions from authenticated
threshold-input arrays where they are available, preserving the producer's
percentile dtype semantics. For historical identities without those arrays,
audit stored decisions and metrics separately. Summarize per-seed effects
before aggregating across seeds.

Use the CPU `audit` or `audit_calibration_v2` entry point after the corresponding
scientific packages are complete. Audit outputs belong in a new run directory.
