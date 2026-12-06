# Experimental Design Review

The implementation proceeds under six methodological decisions.

1. Score offline windows and report cadences on explicitly defined support. Report timestamps represent the availability of a prediction.

2. Estimate operating thresholds from complete normal calibration reports at each cadence. Preserve partial reports for event coverage.

3. Define the strict-mask forward path and straight-through backward path separately, and check gradient routes for allowed and blocked edges.

4. Select a common training budget across all main and target-access pilot cells using only the normal validation trajectories.

5. Preserve the published SWaT score and label protocols. Describe the origin of historical checkpoint identities separately from new fits.

6. Audit the representation of the added controller and matched copy channels before attributing any differences to contextual information.

   The [frozen protocol](../../experiments/redesign20261118/PROTOCOL.md) gives the operational definitions and acceptance criteria.
