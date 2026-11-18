# Formal normal-only processing-cost evidence

All ten selected-best seed2021 identities completed with the frozen all30 checkpoint registry. This archive contains only small measurement tables, native receipts, wrapper logs, Slurm logs, submission records and administrative acceptance evidence; no weights, prepared arrays or attack predictions were copied.

- Checkpoint freeze SHA256: `89a4c4f7792a6b6e2a85b34aafe5b4384e497e0a703217c6a280df7145beedee`.
- Cost source is bound to freeze source commit `0b2ba1e71dda979690b8ecb2e4c23fef9487e3bd`; the submitted wrapper source was unchanged.
- Protocol: one cached raw L256 window, TIME, 8 draws, model-example cap32, two CPU threads, 5 warmups and 50 measured requests; access methods evaluate all15 target views.
- Every cost runs on gpu3-9 with one allocated A40. Seven native snapshots per method identify its physical GPU, its own compute process, no other compute process, and successful queries. Each concurrent pair used distinct physical GPU UUIDs.
- All ten native wrappers and all ten Slurm array tasks completed with exit0. CSV hashes and paired instrumented/uninstrumented score hashes were verified before proceeding to each next wave.

## Scheduler adaptation

The first `--array=0-9%2` submission was rejected before a Slurm ID was allocated: `QOSMaxSubmitJobPerUserLimit`. The original intent and failed submission remain unchanged. `sacctmgr` reported debug `MaxSubmitJobsPU=8`, `MaxJobsPU=10`, and `MaxTRESPU=cpu=16,gres/gpu=2`; the ten submitted array elements exceed the submission limit even when concurrent execution is capped at two.

Five two-index waves retained the exact same frozen wrapper, cost identities and output paths. Each next wave was submitted only after the previous wave passed Slurm/native/exclusivity/SHA acceptance. No task was restarted or overwritten.

| Wave | Slurm array ID | Indices |
|---|---:|---|
| 1 | 13990935 | 0, 1 |
| 2 | 13990939 | 2, 3 |
| 3 | 13990941 | 4, 5 |
| 4 | 13990943 | 6, 7 |
| 5 | 13990953 | 8, 9 |

The per-wave acceptance JSON includes the complete `sacct` output and allocation fields. Native receipts preserve actual job IDs, timestamps, GPU visibility and wrapper duration. Slurm-local visibility can be `0` in both jobs; physical UUIDs, rather than that logical index, establish distinct GPUs.

## Cost table

`cost-summary/` is the completed required main-package consumer output: 10 neural cells plus13 previously authenticated baseline candidates. Its 62 input-artifact hashes and both table hashes were rechecked remotely. The CPU summary wrapper completed in0.212seconds; this is metadata-join runtime, not a model cost measurement.

Median/p95 processing costs describe the50 fixed normal requests for each selected checkpoint, not three-seed statistical uncertainty or full deployment latency. The table excludes CSV reading, joining, model loading, output writing, and network/operator delays. Instrumented stages remain separate from the main uninstrumented measurement. No training or attack-value inspection occurred.

Remote paths in native receipts are preserved verbatim. `evidence_manifest.json` authenticates the copied bytes under this directory; large upstream dependencies remain at their recorded remote paths.
