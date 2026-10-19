# 2026-10-19 research extension delivery

Read `RESULTS.md` first. Two independent questions and one localization follow-up
were actually executed; all four jobs completed with exit0:0. See `jobs.json`,
four Slurm receipts and the independent results audits in `reviews/`.

## What is included

- Frozen source/protocol/input ledgers for phase CPU, fixed CATCH, localization
  pilot and prospective localization stress; no changed historical gates.
- Complete outputs:512 timing cases ×6 linear/power arms; the same512 cases
  ×3 fixed-CATCH scores;680 old localization cases ×5 readouts;832 new stress
  cases ×5 readouts. No case was dropped for zero dose, misses or unfavorable results.
- Exact prior replay, actual resource usage, all threshold and metric definitions,
  provenance, explanatory geometry derivation and primary-literature boundaries.
- Two exportable figures in PNG/PDF/SVG plus their small-table plotting source.
- Independent source and actual-result checks, including196 product hashes across
  four result packages, full denominators, saved-curve/ranking replay and gate recomputation.

Remote results are `~/dm/results/next19/{phase-cpu-v1,phase-catch-v1,
localization-pilot-v1,localization-stress-v1}` on **dm1**. Local complete mirrors
and downloaded archives are under this task's `outputs/catch-next19/`.
The four local download sizes/hashes are recorded in `evidence/local_downloads.json`.
Git contains the small summaries, source, protocols and figures; datasets, model
weights and bulk arrays remain outside Git. The input ledgers specify the existing
remote normal caches and checkpoint dependencies; a Git bundle alone is not a data backup.

## Git history and recovery

Frozen-source commits:3117b71 (two CPU pilots and CATCH source), b130676
(completed-CPU-bound CATCH freeze), a82e2d2 (new832 stress). Initial results and
figures were committed atce9a9d2; the final result/documentation commit follows it.
The CATCH submodule remains26ca0ae58905d133d53476fdd3f53172e8cdabf2.

The final parent history is archived as `results/next19/git-backup-v3/dm.bundle`
on dm1 and `outputs/catch-next19/git-backup-v3/dm.bundle` locally. Its companion
`verification.json` records the actual commit/count/size/SHA; `local-restoration.json`
records an actual local restoration and source-hash check. Those files are outside
tracked source to avoid a self-referential commit/hash. Read the receipts to confirm
completed verification. The previously verified CATCH bundle and v1/v2 parent
backups stay intact; nothing in the old completion capsule was overwritten.

## Decision and practical scope

Keep the phase candidate's STOP. Keep both literal GLRT development PASS decisions
and the stronger RMS comparison; do not turn a control into a newly discovered
algorithm. RMS is a useful attribution baseline at unchanged alarms. The new
stress still has only148/600 single-event hits and6.893% mean internal coverage;
target-only recommendations do not identify a context fault's source.

No new long GPU allocation, seed grid or covariance-loading search is warranted
by these results. If further research is undertaken, the meaningful next checks
are an independently frozen normal-period confirmation and a clearly specified
fault-candidate set including context. They have **not** been evaluated here.
Train4 and new attack labels remain unused in this round. Formal report/poster,
student understanding and broader generalization remain separate deliverables;
no grade or algorithmic novelty guarantee is made.
