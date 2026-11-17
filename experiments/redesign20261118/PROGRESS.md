# Execution evidence — 2026-11-18

The campaign is in progress. No new HAI attack prediction has been evaluated.
The selected normal-only window is **L256**, batch32. All ten cells completed4000 updates. At4000, six ordinary-target cells still
improved18.8–18.9% over the preceding1000 updates; all four access cells improved0%.
The entire matrix therefore continues to the predeclared8000 maximum.

At the earlier2000-update checkpoint, Six ordinary-target cells still improved
14.0–14.2% over the previous1000 updates, so the fixed rule extends every cell
to4000 on its existing optimizer trajectory. All four access cells were below1%;
that does not exempt them from the common budget. Final budget and inference
draw count remain pending. The repeated B/frequency L256 seed9001 run on the
other A40 reproduced the initial/final state, sample-order chain and selected
checkpoint SHA256 exactly.

## Completed acceptance

- Full HAI/HAIEnd preparation preserves all52 events and13 direct-target
  eligible events; input checks and normal representation diagnostics passed.
- Frozen study-model acceptance passed, including strict gate derivatives,
  target exclusion, paired randomness and exact optimizer-state resume.
- Both A40s passed the L2048/batch32 largest-workload preflight.
- The three2000-update normal window pilots selected L256: best normal MSE
  0.00861254, versus0.01443293 atL512 and0.03536903 atL2048. These are window
  selection results, not attack comparisons or a pure window-mechanism result.
- Historical synthetic GPU replay passed828 numerical checks. All126 complete
  prediction digests equal the archived originals. No recovery fit was needed.
  Source/data/checkpoint audits and comparison tables are in
  `evidence/synthetic-replay-v1/`; the experiment retains its separate old protocol.
- CPU normal fitting completed3 PCA,9 Isolation Forest and1 LOO models.
  Their frozen identity list is `evidence/baselines-v1/baseline_fit_manifest.json`.

## Resource and timing checks

The dedicated tsp queues currently trial3 tasks per GPU: one official SWaT fit
plus two study-model pilots. The first four main pilots each completed2000
updates in179–182seconds; measured aggregate card allocations were about11.7
and16.9GB. Access validation evaluates15 target views and costs more; the
complete matrix, not these four early cells, decides the shared budget.

Slurm debug job13989625 completed on an independently allocated A40 (`gpu3-9`).
The same shared uv environment and frozen L256 B/frequency pilot checkpoint
were used. With8 draws and one-window requests,50 normal validation windows
after5 warmups gave median22.21ms andp95 44.69ms from cached raw physical-unit
input through scaling, inference and report/rank calculation. GPU process
snapshots established exclusive use during this check. This is a pilot latency
check; final model/draw-count costs must be measured after normal selection.
The debug node's driver575.57.08 differs from the container's570.195.03 and is
recorded in the receipt. CSV loading/checkpoint loading/operator delay are
excluded, and the separate instrumented stage measurements are not substituted
for the uninstrumented end-to-end times.

## Remaining required work

Finish ten-cell budget and draw diagnostics, freeze settings, run all formal
main/access cells, then freeze checkpoints/calibration before attack inference.
Both original SWaT2021 fits are now ADMITTED: exact source/config/data/cache
identity, transfer SHA, saved metric arithmetic and repeated normal CPU forwards
passed. Their new duplicate fits were superseded after about one hour each;
all partial artifacts and explicit supersession records are preserved. They
are not completed new fits. New3021 fits are running;4021 still needs scheduling.
No new SWaT test forward occurs before all six checkpoint identities freeze.
The later A40 replay verdict remains separate from the original archive status.

Slurm normal-prediction acceptance13989730 also passed:861 validation windows,
all six saved score components, actual availability/timestamps and float64
aggregates agreed under the correctedR=L replay contract. Bulk arrays remain
remote; the small acceptance evidence is committed. No new HAI attack output
has been inspected.

Complete or independently verify all six official SWaT profile/seed identities.
Produce baseline, fixed-alarm localization, timing, terminal-checkpoint and
scoring-sensitivity tables and figures. The declared physics, local phase and
E-only IF enhancements follow the complete main package. Preserve all failures,
including the initial data-event serialization attempt; human team replay is a
separate deliverable and is not claimed by these automated checks.
