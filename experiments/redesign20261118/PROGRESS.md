# Execution evidence — 2026-11-18

The 36-identity MAIN package is complete: thirty HAI fits and both checkpoint
evaluations, six official SWaT identities, all required tables, costs, figures
and the three predeclared cases. Its final receipt authenticates 3,257 artifacts
and is retained in `evidence/main-final-v1/`; the reviewed main results are
`evidence/main-final-v1/RESULTS.md`. The predeclared enhancement package remains.
Two historical official GPU replays completed with numerical `DISCREPANCY`,
fully retained rather than described as exact agreement.
The selected normal-only window is **L256**, batch32. All ten continuous pilot
trajectories completed8000 updates, and the common budget is **U8000**, the
predeclared maximum. Six ordinary-target cells still improved1.66–2.41% over
their last1000 updates; all four access cells improved0%. This is a fixed maximum
budget comparison, not a claim that every method has converged.

At4000, six ordinary-target cells still improved18.8–18.9% over the preceding
1000 updates; all four access cells improved0%. This triggered the uniform
extension to8000, preserving the original optimizer trajectories.

At the earlier2000-update checkpoint, Six ordinary-target cells still improved
14.0–14.2% over the previous1000 updates, so the fixed rule extends every cell
to4000 on its existing optimizer trajectory. All four access cells were below1%;
that does not exempt them from the common budget. All ten Monte Carlo checks
support **8 inference draws**: the largest disjoint-eight relative RMS score
difference is0.006553 and the largest union-q99 flip fraction is0.0002984,
below the frozen0.05 and0.005 cutoffs. Validation continues to use eight draws.
The repeated B/frequency L256 seed9001 run on the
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

The dedicated tsp queues initially returned to3 tasks per GPU after a measured4-task trial.
Initially this was one official SWaT fit plus two study-model pilots.
The first four main pilots each completed2000
updates in179–182seconds; measured aggregate card allocations were about11.7
and16.9GB. Access validation evaluates15 target views and costs more; the
complete matrix, not these four early cells, decides the shared budget.

With two official fits and two access pilots per card, S4 increased aggregate
official throughput by21.2% (score) and18.9% (label), but reduced aggregate
access throughput by36.0% (visible) and36.9% (hidden), relative to the measured
S3 mix. Both GPUs were100% busy; a5-second CPU sample used8.34 of16 cores with
zero quota-throttle increments. Admission was restored toS3 without stopping
the four existing processes. In the subsequent two-official/one-ordinary-study
mix, the eight complete200-update intervals from600 through2000 took medians
23.347/24.038seconds on the two cards; validation took3.088/3.138seconds.
The corresponding access mix was then observed through eight complete intervals
from600 through2000: median200-update/validation times were95.045/72.246seconds
onG0 and106.705/82.150seconds onG1. Comparing the same two-official load to the
earlierS4 access run gives71.8%/74.6% higher aggregate study throughput atS4,
with11.9%/10.5% lower official aggregate throughput. This new comparison supports
four slots for the remaining formal access work. Unlike steps from different
workloads are not summed as a universal throughput metric, and a whole-package
completion-time improvement remains unmeasured.

The change was applied at2026-11-17T21:10:54.839219Z. A second, entirely formal
S4 observation retained eight predeclared complete intervals per access worker.
Study aggregate throughput was3.7105/3.3678 updates/s,76.31%/79.65% above the
preceding formalS3 windows. A separate21:34:05Z resource sample used8.462 of16
CPU cores with zero added quota throttling,23,244/34,542MiB GPU memory and100%
GPU utilization. The official jobs crossed native epoch validation in these
windows, so a paired official training aggregate is unavailable; no replacement
window was selected. `evidence/throughput-s4-formal-v1/access/` retains the raw
snapshots, selection rule, missing measurements and comparison limitations.

Four normal validation batching benchmarks and two full U4000 controller
selection audits completed on Slurm debug. Cap128 passed every selected/terminal
numeric, state and ranking check, but isolated speedup was only1.092–1.121×.
Cap512 failed the predeclared numeric gate in controller-visible. Formal
training, validation and prediction retain cap32, with unchanged frozen core
and no execution wrapper. The audits are diagnostic, not adoption evidence.
See `evidence/validation-batching-u4000-v1/` for all results, including failures.

The complete400-row pilot learning-curve table and PNG/PDF/SVG are in
`evidence/learning-curves-pilot/`. They retain every200-update validation point.
Visible-access validation worsens after its early normal minimum, while ordinary
validation continues to improve; selected-best and terminal checkpoints remain
distinct predeclared outputs. The full ten-panel figure was visually checked.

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

All13 baseline methods were separately timed on the same debug host with two
CPU threads and50 fixed normal validation windows after5 warmups. Median
processing latency was0.132ms for LOO,0.352–0.378ms for PCA, and21.744–22.159ms
for IF. LOO's additional fit-RMS ordering is separately timed. This is a
one-window processing comparison; native baseline scores are contemporary.
The original LOO fit duration was unavailable and is not reconstructed.
The authenticated receipts and method table are in `evidence/baseline-cost-debug-v1/`.

## Formal execution and main-package completion

The completed normal selections were committed as `cc2a793`. All30 formal
main/access fits were submitted at2026-11-17T19:53:44Z (November18 03:53:44
China time), with distinct identities and no pilot resume. Their ledger is
`evidence/formal-submissions/`; queued is not completed. Finish all fits, then
freeze checkpoints/calibration before attack inference.
By2026-11-18T01:44Z, all thirty formal HAI fits were complete, with successful
native/job receipts, full40-point normal validation histories, consistent
source/data identities and authenticated selected/terminal checkpoints.
The final all-fit audit passed without a failed formal fit. Their small evidence
is in `evidence/fits/` and `evidence/jobs/`. Checkpoint freezing and normal
prediction/calibration follow this completed training block; no new attack
prediction has been evaluated at this timestamp.
The subsequent industrial inference/evaluation package completed at
2026-11-18T04:15Z:208 normal neural predictions,104 test neural predictions,
13 adopted baselines, both normal calibrations and all three evaluators passed
their native/job gates. The final package SHA256 is
`c3b3530e984dccf443a2beeaf9a427a19e857b948fce6e6a547a2c4c170b3766`.
It remains an industrial intermediate, not the complete main package.
Best and terminal each retain30 candidates;52 distinct checkpoint hashes avoid
duplicating identical model predictions. Each report calibration retains857/428
complete reports atR128/R256, excludes four partial reports per cadence, and
selects the predeclared sharedq95. All attack work followed the normal gates.

The completed summaries and comparison/diagnostic/event consumers preserve all
seeds, records and signed results. Best-checkpoint equal-record mask interaction
is-0.000418 with sampleSD0.000812; access interaction is-0.000044 with
sampleSD0.000895. These are descriptive three-seed summaries. All eight generated
result PNGs and the separate Figure1 pipeline were visually inspected; their
source tables, receipts and review are in `evidence/main-analysis-v1/` and
`evidence/industrial-consumers-v1/`.
Both original SWaT2021 fits are now ADMITTED: exact source/config/data/cache
identity, transfer SHA, saved metric arithmetic and repeated normal CPU forwards
passed. Their new duplicate fits were superseded after about one hour each;
all partial artifacts and explicit supersession records are preserved. They
are not completed new fits. Both new score fits completed in released mode
without a numerical fallback at02:01/02:36 UTC on November18. Both new label
fits also completed their full five-epoch schedules without fallback, at
05:43/06:06 UTC. All six checkpoint identities froze at06:08 before new SWaT
test forwards. Four fresh evaluations and two full historical replays finished
by07:36; their native/job receipts and full artifact checks passed.
Both historical replays have `DISCREPANCY` numerical verdicts under the unchanged
tolerances. The label replay changes1,237 padded decisions. Original admitted
2021 metrics remain primary; neither a tolerance nor a historical metric was
replaced. The complete evidence is `evidence/official-complete-v1/`.
Official three-run mean/sampleSD are ROC-AUC0.342604/0.002605,
AP0.154035/0.007863, affiliationF1 0.747942/0.007268 andF1 0.087078/0.003039.
These mix historical/current hardware and runtime; they do not isolate seed
variance or establish a hardware cause of replay drift.

Slurm normal-prediction acceptance13989730 also passed:861 validation windows,
all six saved score components, actual availability/timestamps and float64
aggregates agreed under the correctedR=L replay contract. Bulk arrays remain
remote; the small acceptance evidence is committed. That pre-attack acceptance
read no HAI attack output.

Table2/A7 and all three predeclared case plots are complete. Their original
PNG/PDF/SVG exports, receipts and automated visual review are in
`evidence/main-cases-v1/`; A102, A233 and the train3 heater switch were not
reselected. The final main assembler completed with36 identities,34 fresh fits,
two historical fits, and two separately recorded superseded duplicate attempts.
The final receipt SHA256 is
`92ec410c60994cccdc1fd46adff4ad93c7f2818c5f2340165ea6833a1f512523`;
the reviewed main RESULTS.md SHA256 is
`e6843d146e853566d745e40a34ab7c2ea1555113728f122672d82769b8482a82`.
Both the original report and every bound main artifact are now immutable inputs
to the enhancement adapter.

## Final completion on November18

All three predeclared enhancements are complete. Eight normal-only pilots froze
physical/shuffled strength0.02 and generic strength0.005 before all nine new
U8000 formal fits. The pipeline completed20 normal workers, both calibrations,
15 attack workers, both checkpoint evaluations and the final prior summary.
All formal prior density matches meet the frozen0.005 tolerance. Independent
review recomputed all signed contrasts and retained negative/null outcomes.

E-only IF completed three CPU fits and independent normal calibration; its
three-seed equal-record AP is0.041330±0.004839. The local-phase block reuses18
historical models, passed original replay/equivalence checks, and retains all72
primary cells and432 raw result rows with no new neural fit.

The complete enhancement package ended2026-11-18T09:09:04.518910Z. It binds4,083
artifacts and the immutable main package, with45 formal identities:43 fresh and
two historical. Its receipt SHA256 is
`1b6a4793105c18e2c42b37721371acec2fee6c2c1d8d32615e820667bb5c3283`.
Original small outputs and verification are in `evidence/enhancement-final-v1/`;
complete prior stages and independent review in `evidence/enhancement-prior-v1/`;
E-only and original phase figures in `evidence/enhancement-e-phase-v1/`.

The resource ledger is complete, SHA256
`cffcac8b2b9fb2275de1103f4aad8be1ff727182f79f6ef75801f68f2ef2e078`.
It inventories520 native jobs,517 known native runtimes, two authenticated
SUPERSEDED attempts and its own ACCOUNTING_SELF_RUNNING snapshot. There are no
unexplained running or unclassified jobs. One failed data-preparation attempt
remains counted. Known GPU workload totals76.764426 worker-hours; same-container
GPU0/1 interval unions are10.312220/13.851983 hours, not exclusive GPU activity.
The19 Slurm GPU allocations remain separate. Native-duration coverage remains
explicitly incomplete; the final outer receipt does not rewrite its live snapshot.

The final queue snapshot verifies no running or queued jobs in this campaign's
three dedicated tsp sockets; all recorded entries are finished. See
`evidence/campaign-terminal-v1/`. Other projects' queues and processes were not
changed. The separate `FINAL_RESULTS.md` links all completed scientific packages,
original figures/tables, resource records and limitations without changing the
bound main results. Two historical SWaT replays remain DISCREPANCY. Human team
clean-checkout replay is still a human deliverable, not an automated claim.
