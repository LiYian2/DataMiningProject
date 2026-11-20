# Completed SWaT implementation bridge

Nine new fits, nine native label evaluations, the twelve-identity summary and the independent arithmetic audit all completed successfully. The three released/released official label baselines were reused; this is not twelve new fits. All nine new fits completed five epochs, selected epoch five by normal validation, and used the released mask sampler without fallback. No new test forward preceded the complete twelve-checkpoint freeze.

- [Result interpretation](RESULTS_REVIEW.md)
- [Original per-seed results](package/summary/per_seed.csv), [cell means/sample SD](package/summary/cell_summary.csv), [paired differences](package/summary/paired.csv), [paired summary](package/summary/paired_summary.csv)
- [Summary receipt](package/summary/receipt.json), [full checkpoint freeze](package/checkpoint_freeze.json)
- [Independent audit receipt](independent-audit/receipt.json), [audit review](independent-audit/REVIEW.md), [independently recomputed thresholds](independent-audit/thresholds.csv), [audit outer job](independent-audit-job/receipt.json)
- [Producer archive manifest](PRODUCER_ARCHIVE_MANIFEST.json), [unaltered producer small-artifact manifest](producer_small_artifacts.original.json), [independent audit archive manifest](INDEPENDENT_AUDIT_ARCHIVE_MANIFEST.json), [supervision completion](SUPERVISION_COMPLETION.json)

The producer archive contains all 246 declared small originals, plus the original manifest and a separately preserved final controller stdout. Its manifest captured `controller.stdout.log` before the controller appended its final completion line. `package/controller.stdout.log` is the exact 9,350-byte authenticated prefix; `supplement/controller.stdout.final.log` is the complete 9,861-byte terminal log. Both hashes and the append are explicitly recorded. No original manifest was rewritten or original byte identity relaxed.

Twenty separate audit originals include the five independently recomputed tables, receipt/review, outer job/submission, final waiter records and frozen audit sources. All copied bytes and all declared audit outputs were SHA256-checked. Checkpoints, scalers, RNG tensors and large score/decision arrays remain on the shared remote filesystem at their authenticated paths. The original failed/superseded bridge-v1 attempts remain in the earlier recovery archive; no v1 result was adopted into this bridge-v2 summary.

Both remote controllers ended naturally after completion (producer PID1513186; audit successor PID1524403), and the local read-only observer exited 0. No scientific process was killed during closure. Root owns final execution/resource consolidation and the combined SWaT report; this archive does not claim a human clean-checkout replay.
