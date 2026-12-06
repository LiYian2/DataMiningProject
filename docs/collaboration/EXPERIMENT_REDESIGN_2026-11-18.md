# Experimental Design

The study examines how context, frequency-specific connectivity, and direct target access affect multivariate anomaly detection with a CATCH-based model. HAI/HAIEnd supplies paired event and feature records. The SWaT benchmark retains the released CATCH score and label profiles as a separate comparison.

The main HAI factorial crosses three input views with frequency-specific or shared connectivity. The views are the HAI base features, the base features plus three controller observations, and the base features plus three copied context channels. The copy arm controls feature count without adding observations. A separate factorial crosses controller or copy context with visible or hidden target access. In the hidden condition, each target has its own view and is removed before that target is reconstructed.

Window length, training budget, inference draws, and checkpoint choice are determined on normal validation. Alarm thresholds are determined on a separate normal calibration segment. Evaluate matched seeds, compare methods on common support, and distinguish offline point scores from report-time availability. Detection uses all labeled events. Variable retrieval uses exact named-target eligibility and does not equate an affected signal with a causal root cause.

See the [model and evaluation protocol](../../experiments/redesign20261118/PROTOCOL.md) and the [data contract](../../experiments/redesign20261118/DATA_CONTRACT.md) for the implementation and frozen specifications.
