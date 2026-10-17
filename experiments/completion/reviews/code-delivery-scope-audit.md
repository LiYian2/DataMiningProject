# Code delivery and course-rubric scope audit

Audit date: 2026-10-17. This is a static local review of the actual source,
protocols, saved clean-run verification and current delivery scripts. No SSH,
training, packaging, new environment installation or reader execution was done
for this audit. The LP family and completion capsule/replay did not yet have
final successful acceptance records at the time this review was written.

## Verdict

The project has a demonstrated complete **normal-only** raw-data lane and a
well-specified **saved-table** replay lane. These are substantial, useful code
deliverables. They do not currently demonstrate fresh reproduction of every
reported anomaly-detection main table. Final all-project or Code-Excellent
acceptance would therefore be premature, even after a successful package hash
check. This finding does not require replaying every historical exploration on
GPU; it requires an honest, executable route for the results the final report
actually calls its main results.

The new [READER_GUIDE.md](../remote-files/experiments/completion/READER_GUIDE.md)
closes the immediate source/data/command navigation gaps using existing code.
It explicitly separates independent fitting, historical equality evidence and
saved-result analysis. It does not conceal the remaining attack-evaluation
delivery boundary.

## What the rubric actually requires

The supplied [rubric](../research/7-02.%20Project_Assessment_Rubrics%282%29.txt), Code
Functionality Excellent, says: “Runs the complete workflow; reproduces reported
results with full data, or documented sample results for an explained data
exception.” Readability/Setup Excellent requires organized code and clear
dependencies, data access and commands. Its assessment note requires the full
dataset **or download instructions**; a sample-data exception requires runnable
sample data and an explained reason. A directory of saved tables is not itself
that exception. Negative scientific results are compatible with these criteria;
unavailable execution prerequisites are a separate code-delivery issue.

## Evidence and limits

| Layer | Actual support | What it cannot support |
|---|---|---|
| Fresh normal workflow | `reproduce/run.sh` calls independent raw preparation and fresh CATCH/PCA/IF fitting. Six authenticated CSVs, fit-only scaler, explicit config/runtime sources, full1152 updates and normal scoring need no old result directory. Actual job13144565 completed in389s; `CLEAN_RUN_VERIFICATION.json` and independent review confirm314 unique exact checks, selected epoch11/1056, all selected tensors equal. | No fresh attack/probe evaluation; no fresh rerun of M6, LP, SI4 or SWaT through this lane. The environment was shared, not independently installed. The actor was an agent, not evidence that another group member ran it. |
| Historical clean comparison | Saved `comparison/comparison.json`, manifests, model-state digest and receipt permit audit of the comparison that actually happened. | The minimal capsule excludes old checkpoints and large arrays needed by `compare.py`. A checkpoint hash cannot replace the checkpoint in another full-state comparison.314 scientific exact checks do not mean every provenance/history file was byte-identical. |
| Saved-table replay | `replay_summaries.py` uses the locked external environment, `-B`, fresh external outputs, before/after bundle verification and all declared summary output hashes. Mask/loop sources are preserved. | The replay had not yet actually completed at audit time. Even successful byte equality reproduces table processing, not model training or raw-data preparation. Mask AP comes from saved `metrics.csv`; its replay does not compute AP from point scores/labels. |
| Model/evaluation records | Frozen source, configs, data/weight digests, selected checkpoints' manifests, events, normal/probe data and negative results provide strong traceability. New mask predictions are saved before label parsing; all52 events and13 partial eligible targets remain. | Traceability is not an executable promise that every artifact dependency is shipped. The old five training anchors and two attack folders enter this capsule as small CSV/JSON only; omitted arrays/weights cannot be reconstructed from their hashes. |
| Git delivery | Packaging is designed to verify two full Git bundles in empty repositories and include frozen source snapshots. | Source restoration, fresh dependency installation and new-reader execution are distinct checks. Before successful packaging, bundle presence/completeness cannot be asserted; even afterward, independent environment reconstruction remains untested. |

## Concrete documentation corrections

1. **Keep immutable evidence separate from an execution checkout.** The original
   generated package README used plain Python, which could create `__pycache__`
   when loop summary imports its helper; strict verification then rejects the
   added files. Installing `.venv` inside the capsule has the same problem. The
   parent corrected this in `4582985`: `python -B`, external environment and
   external outputs. The reader guide preserves that contract. Package/replay
   still need actual successful records.

2. **Restore both source repositories at their recorded states.** The root
   bundle's recorded HEAD must be selected; the CATCH checkout must use the
   root's gitlink, not an assumed default branch or public upstream HEAD. The
   guide supplies exact restoration commands. Runtime-source checks in the clean
   lane authenticate the required CATCH files and mask helper. No bundle
   restoration was executed by this auditor.

3. **Give HAI its own data-access lane.** The root README's generic
   `scripts/prepare_catch.py` unconditionally opens
   `dataset/CATCH_dataset.zip`, so making that step mandatory blocks a valid
   HAI-only reader. The guide explicitly skips it. It invokes existing
   `context/download_normal.main` with the six keys of the clean contract,
   covering both HAI/End train1–3, the pinned official revision and Git-LFS
   content/hash handling. The old `hai/download.py` also downloads test1 files,
   so it is not the minimal normal-only command. No new downloader is necessary.

4. **Use fresh destination names and identify the executed receipt separately.**
   The frozen clean README still says only source/syntax checks were done and
   demonstrates a now-used output name. Preserve this historical snapshot, but
   supersede its status in the reader guide: `reader-normal-2021-v1` for a new
   run, actual historical artifacts under
   `hai-normal-2021-v1/artifacts/{data,run}`, and the saved314-check verification.
   Do not suggest moving/overwriting research results to make an example work.

5. **Name external dependencies instead of implying the capsule contains them.**
   The clean README's optional `compare.py` needs old normal cache, reference
   checkpoint and baseline arrays. M6/old attack evaluators additionally need
   original attack CSVs, labels, eligibility, scaler/cache assets and checkpoints;
   some wrappers contain historical absolute paths. Frozen source inventories
   identify them, but are not reader installation commands. The guide explicitly
   limits the capsule's turnkey claims to fresh normal fitting and saved-table
   replay. Use root-relative direct commands in a separate checkout for future
   documented reproductions rather than rewriting frozen historical wrappers.

6. **Provide real data-access instructions and no fictitious exception.** HAI's
   six-file download command, revision and contract hashes now have a direct
   entry. SWaT's official access-request link and expected project protocol are
   linked separately. The completion capsule intentionally contains no raw
   dataset. Do not call this a rubric-approved sample-data exception: no such
   explained runnable sample exception has been established.

## Remaining complete-workflow boundary

`mask_summary.py` reloads saved point metrics and event/localization tables,
validates the grids, recomputes aggregation and signed contrasts, and writes the
main tables. This is a meaningful reproducibility check of analysis, not an
independent recomputation of AP or neural scores. `loop_summary.py` similarly
recomputes normal/probe summaries, density matching and a gate from saved rows.

For the final report, every main result needs a small delivery matrix:
**result → actual input artifacts → execution command → expected output → tested
scope**. The matrix should clearly label fresh raw-data training, saved-prediction
evaluation, saved-table aggregation and historical evidence. The present reader
guide gives the current truthful version. It does not establish the rubric's
strongest full anomaly-workflow claim solely by redefining normal performance
as the whole reported task.

The smallest useful additional technical check, if the report's main anomaly
table is to have an executable evaluation path, is a bounded CPU replay from
already frozen residuals/scores plus authenticated labels/eligibility to that
table's point/event/localization metrics. No new fitting or broad GPU rerun is
needed. The current capsule would need an explicit input closure for this path:
its new residual/score arrays are included, but the old required label arrays
and eligibility file are not automatically supplied by the small-table summary
closure. Do not derive independent “ground truth” from the very event output
being verified. A replay should use the original frozen inputs and preserve all
52 events/13 partial-target denominators. Such a check would close evaluation
replay, still not prove fresh end-to-end training of all variants.

The parent has now authorized exactly that bounded check: a separate agent is
preparing `replay_attack_metrics.py` and its CPU job, reusing the frozen
`evaluate_saved` path for the three new mask cells. The intended result is exact
reproduction of four CSVs containing18 point-metric rows,468 event rows,9 all13
localization rows and18 by-record rows, from24 saved prediction arrays plus
original labels/eligibility. An explicit `inputs_to_package.json` will add the
needed authenticated small inputs. This is a pending correction, not an observed
PASS; no model forward, fitting, threshold update or new GPU task is required.

A stronger from-raw anomaly workflow can be bounded to a representative reported
model with its fixed evaluation, rather than rerunning every exploratory model.
The clean recipe currently stops before attack preparation/scoring; existing
historical attack preparers also have chronological result-directory guards.
Documented source plus unavailable prerequisite bytes is not enough to call this
reader path complete. Whether this stronger delivery is required for the final
submission depends on its declared scope; this audit records the limitation
instead of deleting the proposal's single-command rerun commitment.

## Acceptance still pending

- LP's full frozen family, density-control resolution, actual gate and independent
  scientific review; earlier completed arms do not imply family completion.
- A real completion package with integrity checks, both verified Git bundles and
  its omission inventory; then successful CPU replay with actual byte comparisons
  and unchanged before/after capsule state.
- The newly authorized saved-prediction CPU evaluation replay and its exact input
  closure, without confusing that check with fresh attack-model reproduction.
- A current delivery landing page mapping the final report's main tables to the
  corresponding execution/replay level and links. `READER_GUIDE.md` is the concise
  execution entry, not a fabricated successful-reader receipt.
- Separate course deliverables and human understanding: report/poster/Q&A,
  contribution/AIGC disclosure, and any claimed cross-member run. Agent review
  and a source-isolated run cannot establish those human requirements.

Scientific exploration may reasonably stop after the outstanding frozen checks
resolve. This does not automatically mark all named proposal commitments, every
course deliverable or the Code Excellent band as achieved. No additional model
grid is recommended by this audit.
