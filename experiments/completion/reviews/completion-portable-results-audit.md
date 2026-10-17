# Portable completion results: independent acceptance

Date: 2026-10-17. **PASS for this bounded delivery. No further GPU experiment,
training repeat, or prediction replay is necessary.** This closes the previously
pending capsule/portable-replay execution check. It does not convert explicitly
reduced proposal scope, human cross-member reruns, or final report/poster work
into completed deliverables.

I read the actual local replay outputs, manifests, comparison records, command
logs, archive metadata and the corresponding 41 files in the extracted capsule.
I used only small local file/hash/CSV checks. No SSH, raw CSV, array loading,
weights, model execution, GPU, archive extraction, or capsule modification was
performed. The parent owns full local archive verification and actual Git bundle
restoration; I checked the supplied local verification JSON against the remote
records, not by repeating its full 763 MB hash pass.

## 1. Exactly 41 distinct numerical/report outputs

Evidence root: `outputs/catch-completion/completion-replay-v1/`.
`comparison.json` and `output_checks.json` contain the same 41 checks. The
`(summary, file)` keys are all unique; the three scopes have exactly 16, 20 and
5 entries. For every entry I independently checked:

1. Actual replay bytes equal the original local result bytes and the extracted
   capsule's corresponding bytes.
2. The actual digest equals all three comparison digests, the original summary
   output digest where applicable, and the capsule manifest's digest.
3. Both actual file sizes equal the comparison and capsule manifest sizes.
4. Every CSV's actual data-row count equals its child manifest's declared count.

| Scope | Declared and actual outputs | CSV rows | Result |
|---|---:|---:|---|
| mask summary | 16 CSV | 16024 | all byte exact |
| loop summary | 17 CSV + 2 JSON + RESULTS.md = 20 | 15059 | all byte exact |
| saved-prediction attack metrics | 4 CSV + label_audit.json = 5 | 513 | all byte exact |
| Total | 41 unique files; 3,736,417 bytes | 31,596 rows in 37 CSV | PASS |

The mask and loop replay manifests' entire input-digest, source-digest,
output-digest and row-count maps equal their originals. Their declared output
sets exactly equal the checked file sets; no declared output was omitted from
the 41. All three child statuses are COMPLETED. The metric child separately
records five exact comparisons, 24 prediction arrays, and 41 frozen inputs.

The inventories retain the important denominators: mask 1920 probe rows, 1248
event rows, 24 all13 rows, 7776 main contrasts and 3888 copy contrasts; loop 7200
score-probe rows, 4992 probe contrasts, 72 density contrasts and all 16 gate
checks; metric replay 18/468/9/18 rows. These repeated cells/scores remain table
rows, not additional independent events, backgrounds or training seeds.

The replayed `gate.json`, `generic_matching.json` and `RESULTS.md` also match
actual original/capsule bytes. LP remains STOP with the matched control and
eight failed primary checks; portable replay did not alter the scientific
decision or choose a more favorable candidate.

## 2. Before/after integrity and archive linkage

The following JSON objects are exactly equal:

- `completion-replay-v1/verify_before.json` and `verify_after.json`;
- the parsed actual stdout of the before/after verifier subprocesses;
- top-level `verification.json`;
- `archive.json`'s `verification` object;
- the parent's newly produced `local-verification.json`.

They report 3010 listed payload files, 763,665,574 bytes, 14 omitted weight
files, no raw dataset, and the same repository heads:

| Repository | Packaged head |
|---|---|
| dm | f3d1d73f4fdc90cbc297687a7826028b9e4a1d14 |
| CATCH | 26ca0ae58905d133d53476fdd3f53172e8cdabf2 |

I independently hashed the small extracted `BUNDLE_MANIFEST.json`; its digest
equals both archive metadata and the replay comparison:
`02300130a139aa0f83e97a371f50bfe3b06d009da8c731980946266c55fd00b6`.
Its inventory has exactly 3010 entries whose recorded sizes sum to the reported
payload total. The manifest itself is outside that payload inventory. It records
both full Git bundles verified in an empty repository, 14 omitted weights and
three omitted prepared normal-training arrays. This is distinct from actually
restoring and checking out both repositories, which belongs to the parent lane.

Archive metadata records 573,865,063 compressed bytes and SHA256
`6bc61b0fcff2b0eabfa7505ffe53926be943bfa4088be284e9e3b6eb01d77826`.
I did not duplicate the parent's whole-archive download/hash pass.

The comparison has `bundle_verified_before/after=true`, `bundle_unchanged=true`,
unchanged manifest hash, and no errors. The reviewed wrapper's final verifier
checks the exact file set and hashes all listed payload bytes, so matching
before/after summaries are backed by successful full checks, not merely by
comparing file counts. No `__pycache__` exists in the extracted capsule. The
saved wrapper/sbatch source hashes match both their actual snapshots and the
packaged copies.

## 3. Executed commands, runtime and scope

The command log contains exactly five subprocesses in the required order:
verify-before → mask replay → loop replay → metric replay → verify-after. Each
has return code 0, uses `-B`, runs the packaged script with capsule cwd, and sends
outputs to fresh sibling directories. The final top-level status is COMPLETED.

Parent supplied successful Slurm receipts: package13146283, 73s, exit0:0;
portable replay13146376, 23s, exit0:0. Actual script records are 72.466989s for
packaging and 22.536573s for portable replay. These are execution durations,
not queued time or a billing assertion.

Recorded runtime is Python 3.13.16, NumPy 2.5.4, pandas 2.3.3, SciPy 1.18.1,
scikit-learn 1.9.1, Torch 2.13.0+cu126 and einops 0.8.2. The wrapper required
the external locked environment and matching versions. The metric command's
stderr has two preserved SyntaxWarnings from unused upstream Crossformer
imports (`is 0`); all commands exit successfully. These are not numerical
failures or a reason to modify frozen upstream source/capsule.

This run records zero training updates, zero threshold updates, no model-weight
loading, no raw-data reads and no train4 use. Summary stages read saved small
tables; the metric stage loads saved residuals/scores and labels. Integrity
verification hashes packaged array bytes. It is therefore a real functional
re-execution from relocated packaged inputs, with the same scoring code, rather
than independent metric implementation or fresh model inference.

## 4. Acceptance limits and GPU decision

This proves the stated capsule's table/report/metric replay in the same locked
environment and its integrity through that replay. It does not establish a new
environment installation, cross-hardware training identity, an independent human
member's successful run, new attack generalization, or scientific novelty by
itself. The raw-attack lane and clean normal lane have separate acceptance
records; the capsule gate preserves their 16 and 314 exact checks without
retraining them. The replay does not expand their one-reference-seed scope.

Combined with the independently audited M6/LP results and separate fresh
raw-attack acceptance, **no necessary GPU work remains in the approved bounded
research and delivery scope**. Additional seeds, masks or prior strengths would
be new exploratory work rather than a missing acceptance check. Retain the
negative gates and focus any remaining work on final explanation, figures,
course artifacts and human understanding. A new detector/SOTA claim remains
unsupported; the defensible contribution is the controlled information-path,
relationship-prior and evaluation audit with explicit operational limits.

Traceability hashes of the two small acceptance records inspected here:

- `comparison.json`: `8222f90d327556b332ce212df786a54c6834b9bdfa36f842978a9bf89f39243d`.
- `output_checks.json`: `9e4983be3da9398ac4d5f93494aedbcdcfa5b233101dc4567f4abeb499c710ee`.
