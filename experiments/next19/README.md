# Two questions beyond the previous graph/scale pilots

This round follows the user's 2026-10-19 request for motivated, useful research
extensions. It does not require a positive result and does not reopen old STOPs.

**Completed:** all four bounded jobs and independent results reviews. Read
`RESULTS.md` for the Chinese research narrative, `DELIVERY.md` for recovery,
and `jobs.json`/`receipts/` for actual Slurm status. The phase candidate failed;
localization passed both fixed development gates, but simple RMS matches GLRT
for single targets and does better on the paired stress. No GLRT-specific
advantage or causal root-source claim. No necessary compute remains this round.

1. **Can temporal relationships reveal otherwise plausible channel readings?**
   `PHASE_PROTOCOL.md` fixes an amplitude/power-preserving timing stress, linear
   real/complex shared/frequency controls, a simple power-profile null and the
   old LOO predictor. One frequency-specific complex candidate must pass every
   development gate before noncircular confirmation. `PHASE_CATCH_PROTOCOL.md`
   independently tests the same cases against the unchanged CATCH reference.
2. **Can known residual propagation improve variable retrieval?**
   `LOCALIZATION_PROTOCOL.md` fixes the existing detector/alarms and compares
   five attribution readouts on the full680 development cases. Only GLRT is the
   candidate. Normal-fit geometry, inverse/context-only equivalence and context
   ambiguity certificates bound any practical localization claim.

Both address explicit proposal goals: frequency-dependent channel relations and
localization. The old intervention atlas mainly varied target amplitudes, so it
did not isolate value-preserving timing anomalies. Its localization readout did
not account for the full known LOO error-transfer matrix. These are new questions
in this project, although related methods have substantial prior art.

The review memos document proposal coverage, related literature and alternatives.
The narrow possible novelty is controlled industrial evidence with explicit
mechanisms, strong controls and useful reliability limits; algorithmic firstness
or real-attack improvement is not assumed. Leave-one-variable-out/RBC and phase
methods must be credited in the eventual report.

Only original normal train1/2 fit and calibration plus existing train3 development
are accessed. No new dataset, attack-label tuning, train4, threshold search or
neural grid. Short A40 debug use is authorized; long GPU use requires notifying
the user. Every job has an internal deadline and fresh output directory, with
failures preserved. Check `jobs.json`, actual output and queue before submission.
Keep existing official reproductions and completed capsules immutable. Commit
frozen source before computation, actual findings afterward.
