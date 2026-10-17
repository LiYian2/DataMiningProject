# Actual raw-attack reproduction audit

2026-10-17. **PASS for the representative R50 CATCH seed2021 raw-to-attack lane.**
The completed attack job extends the earlier fresh normal fit through original
feature CSVs, new predictions, original label reconstruction and the four
historical evaluation tables. No further GPU calculation is needed for this
claim. Package construction, reader replay and local verification remain
separate CPU delivery work; this audit does not mark them complete.

I independently inspected source, receipts and downloaded small JSON/CSV/log
artifacts. I did not SSH, rerun inference, read remote raw CSVs or load large
weights/arrays. Their hash/equality checks were performed by the reviewed Slurm
script; below I separate those recorded checks from local byte verification.

## Actual execution and source

- Job13146068: ordinary A40 partition`i64m1tga40u`, node`gpu3-6`,4CPUs/16GB,
  `COMPLETED`, exit`0:0`, source commit`e276a7a`. Receipt timestamps14:53:29–
  14:53:54 CST differ by25s, matching the recorded elapsed time. Receipt SHA256:
  `fac1e0e0da8386ab4b9bf8fa4637213a8f7dbc9b0a5b0ea2b6a0f9fd98123649`.
- Script manifest time18.672145989s and stdout time18.684587212s are two successive
  elapsed measurements; neither is the25s scheduler interval. Stderr is empty.
  Peak allocated GPU memory is1,571,358,208 bytes; this is an inference-stage
  measurement, not the fresh training cost.
- All34 execution-source ledger entries match available local source copies.
  The five attack source/contract hashes exactly match the final independent
  source audit, including the corrected`--root` resolution and protocol wording.
- The freeze records19 inputs. Four raw-file digests match the versioned attack
  contract. I rehashed all six locally available fresh-normal JSON inputs and
  matched the freeze. The other nine are scaler/cache/checkpoint/normal arrays
  retained remotely; their actual bytes were verified in the job, not rehashed
  by this local reviewer. Runtime versions match the earlier fresh normal run.

`RAW_ATTACK_VERIFICATION.json` agrees with the receipt, counts and underlying
files. Manifest links to `comparison.json` and `freeze.json` also match their
locally recomputed hashes:

- comparison: `1f081292bbd6a3ff776bf56b65cd561c99c59db8fd67888fff9faedd29862a4e`
- freeze: `8266e914ed6a19b5c073ee2dac7401e73a80ea18fec2348d283d9f266e7e44e4`

## The complete acceptance chain

| Check | Actual evidence |
|---|---|
| Fresh-model provenance | Input path points to the completed raw-normal run's artifacts, not the old research checkpoint. Source/config/version/checkpoint bindings passed; the earlier normal run independently passed314 exact checks after12epochs/1152updates. |
| Raw attack inputs | Two HAI CSVs rebuilt53248×50 and229376×50 arrays. The29 active columns match the frozen order and columnwise float64 standardization→C-float32;21 slots are zero. Scaler is not refitted and no HAIEnd attack file is read. |
| Normal exact replay | Four unique checks—validation1 residuals and time/frequency/joint scores—are exact, all maximum absolute differences zero. |
| Prediction barrier | Both residual arrays and all six scores are listed in `ALL3_FORMS_BOTH_RECORDS_SAVED_BEFORE_LABEL_LOAD`; its hashes exactly match the manifest and fixed reference. Source control flow persists/checks this barrier before label and eligibility parsing. |
| Original labels | Both prefix NPY digests exactly match the frozen original-label digests. Prefixes53248/229376 exclude752/1024 tail rows. Test1 is exact-second alignment; test2 retains original row order with minute-level timestamp agreement only. |
| Unchanged model | Before/after state hashes equal the fresh selected-state digest; all gradients remain absent and trained gradient flags remain unchanged. |
| Final comparison | Exactly16 unique expected checks:1 selected-state digest +3 thresholds +8 prediction hashes +4 tables. All are true; there are no missing or duplicate checks. |
| No refit | The source has no fit/optimizer/calibration path in this stage. Manifest records0 training updates and0 threshold updates, with all input/source hashes unchanged at exit. |

The selected-state digest before and after inference, the fresh normal run and
the frozen reference all agree:

`4c5b2e04253ea4d2e8331c00aac8e1421d00ab21d5686ee34868f5ff8fc3363e`

The sixteen checks were enumerated independently from the contract, rather than
accepting `all_exact` alone. The eight recorded prediction hashes match the
already frozen reference values exactly. This audit did not download those
arrays; the reviewed job computes each hash from its newly saved files.

## Four tables: actual bytes and full denominators

For each table I compared the downloaded bytes directly with the versioned
seed2021 reference asset and recomputed its SHA256. All match both the output
manifest and comparison ledger. This establishes byte equality in addition to
the script's separately enforced exact parsed-field/dtype equality.

| File | Rows | Locally verified SHA256 |
|---|---:|---|
| metrics.csv |6|3051b30422c440d078be53537468e72502017fc207e09feb126cc94a597049e1|
| events_and_localization.csv |156|545026887c7b8abca9493e5b555632a5bfe23e99ec2f5e07251bb1a163a5299f|
| localization_all13.csv |3|24f357179dad2174edda8f25982372fdcee7bd953f664783832d4b301db24366|
| localization_by_record.csv |6|cc8fc51c20e39022b498faa39a437a4f7fefcb55c29c7d07f73b128ba7569aa5|

I also checked the downloaded event records independently:156 unique model/
record/event rows; all intervals and truth fields match the52-event asset;
each ranking is a permutation of all15 targets. Every eligible per-event
Hit/Recall/joint value agrees with the ranking and detection flag, including
zero joint success for misses. All13 and by-record Hit/joint aggregates retain
their full13 and4/9 denominators. These are partial direct-target labels, not
complete causal root truth.

Point support is53240/229368 after the fixed8-row exclusion; positives2981/8403
equal the sums of the14/38 event durations. Event-hit counts and normal-hours
denominators agree with the event/metric tables. I did not independently recompute
AP from large score arrays; that computation was executed by the reviewed job.
No point adjustment, dropped missed event or attack-based threshold change was
introduced. The barrier is a software execution-order guarantee, not an OS file
access trace or evidence that these historical labels were never previously seen.

## Separate CPU metric replay also passed

Job13145746 completed in25s on the ordinary CPU partition, exit`0:0`; its script
time is23.691s. From three M6 cells'24 saved residual/score arrays, the frozen
implementation regenerated18 metric,468 event,9 all13 and18 by-record rows plus
`label_audit.json`. I independently compared all five downloaded output files
byte-for-byte with `mask-attacks-v1` and rehashed them; all five actual/expected
digests agree. The four core source hashes also match the execution ledger.
This reviewer authored the small CPU replay harness earlier; these byte checks
are a fresh examination of its output, not an independent metric implementation.

The two label digests required by this replay are exactly the two prefixes newly
reconstructed in the raw-attack job. Its manifest reports no training, model
forward, loaded weights, raw feature read or train4 use. This closes the
saved-prediction→AP/event/retrieval calculation path; it is not fresh training
of the three M6 cells and not an independent implementation of the metrics.

## Scope and remaining resource need

The evidence now supports a staged chain from six raw normal CSVs to a freshly
fitted R50 CATCH, then two original attack feature CSVs to new predictions and
original-label evaluation, with exact historical agreement in the disclosed
same environment. Selection remains epoch11/1056updates after completing all
12epochs/1152updates. The attack stage adds no optimization or recalibration.

This is same-implementation reproduction on already observed fixed prefixes,
not new generalization evidence. PCA/IF fresh clean verification covers normal
fitting/scoring only; this attack lane evaluates CATCH only. It does not claim
all exploratory models, all seeds/datasets, a new environment installation or
cross-hardware determinism. Test2 subminute ordering remains uncertified.

**No additional GPU experiment is necessary for research or these reproduction
claims.** Remaining package/reader/local-integrity checks can run on CPU. Complete
those separately before declaring delivery finished; if a packaging defect
appears, repair that defect rather than reopening model/threshold selection.
The owner can base resource release on the overall final delivery gate, without
adding a speculative GPU run to fill an already completed research budget.
