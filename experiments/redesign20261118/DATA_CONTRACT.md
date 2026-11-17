# HAI/HAIEnd data contract — 18 November 2026

This preparation implements §3 of the redesign and the representation audit in
review R6. It reads raw feature values and label metadata, never model predictions
or historical attack performance. Data, environments and generated arrays remain
outside Git. Freeze the preparation manifest before evaluating any model on attacks.

## Sources and field semantics

The source is official `icsdataset/hai` commit
`2a814cebc9a66b06c9e5cd545e2d72e65d383737`, HAI/HAIEnd 23.05.
`--raw-root` contains `hai-23.05/` and `haiend-23.05/`. All 12 full feature
CSVs for train1–4/test1–2 and both HAI label CSVs are required. There is no fallback
from missing End train4 to zero fields. The supplied raw manifest identifies this
commit and declares the pinned LFS SHA256 and byte count for every source:

```json
{"commit":"2a814cebc9a66b06c9e5cd545e2d72e65d383737","files":[
  {"file":"hai-23.05/hai-train1.csv","sha256":"...","bytes":123}
]}
```

`files` can alternatively map relative filenames to SHA/byte metadata. Preparation
verifies every declared hash before reading values. The raw manifest itself, all
source hashes, preparation code and resulting arrays are hashed in `manifest.json`.
No previous prepared array or model result is an input.

The ordered 15 targets and 14 existing observations are fixed in
`data.TARGETS` and `data.EXISTING_CONTEXT`; they reproduce the design's exact raw
column spellings. The targets occupy columns 0–14 in every view.

| View | Columns | Definition |
|---|---:|---|
| `B` | 29 | T15 plus the 14 frozen existing observations |
| `controller` | 32 | B plus `DM-PWIT-03`, `DM-HT01-D`, `DM-TWIT-04` |
| `copy` | 32 | B plus exact standardized copies of `P1_FCV01D`, `P1_FCV02D`, `P1_FCV03D` |

The [official manual](https://github.com/icsdataset/hai/blob/2a814cebc9a66b06c9e5cd545e2d72e65d383737/hai_dataset_technical_details.pdf)
identifies the added fields as TK02 heating-water-tank pressure (bar), heater start
command (Boolean), and TK03 return-water-tank temperature (°C), respectively
(printed pp21–23). The command copies are valve-position commands (%) and the
corresponding Z targets are measured valve positions (%), not aliases (p12).
These facts were rechecked against the existing manual text at SHA256
`edc1582c73e13f0c51c395cf77920ff98d7ae76a24dc5a4742dd577ad791fbc1`.
The existing semantic correspondence file
`experiments/completion/semantics/manual_correspondences35.json` distinguishes
physical meaning from numerical identity. In particular, the old `P1_B2016` to
`x1001_15_ASSIGN_OUT` hypothesis and converted FT tags are not silently promoted
to certified aliases. This preparation uses the exact current raw columns and
never substitutes old manual names. The normal diagnostic records any accidental
exact equality between command sources and targets without calling it an alias.

## Time support, splits and scaling

Raw feature headers must contain 86 HAI or 225 HAIEnd unique fields. Timestamps
must be unique, strictly increasing and on exact seconds. Duplicate or out-of-order
keys fail; they are never averaged or silently sorted. Each run is joined one to
one by exact second. All three views use the same intersection and finite support
of the 32 actually used source fields. Missing/nonfinite rows are recorded and
removed for all views. Gaps become segment boundaries. No window spans a gap,
a run boundary or a split boundary. Missing values and short segments are never
padded or interpolated. Full raw records are read and full valid tails retained.

For train1/2 separately, elapsed seconds on the paired run clock,
whose bounds are fixed before nonfinite-row removal, define
`a=floor(0.6N)`, `b=floor(0.8N)`: fit `[0,a)`, validation `[a+2047,b)`, calibration
`[b+2047,N)`. On complete 1 Hz support this is exactly the design's row-index rule.
With missing seconds the elapsed-time cut remains fixed and its intersections
with continuous segments are saved. train3/4 are normal evaluation only;
test1/2 are attack evaluation only. The retrospective use of train2, which is
later than test1, is retained and must be stated in the report.

One StandardScaler uses only the union of train1/2 fit segments, population
variance (`ddof=0`). Its raw variance, mean, actual safe scale and sample count are
saved. Scikit-learn's constant/near-constant safety rule uses scale 1. Every other
split only applies this scaler. Copy columns directly reuse their source's
float32 standardized values and scaler identity; there is no second fit or
rounding operation for copies. All arrays contain active input fields only.

## Prepared files and consumer API

For every `record` in train1–4/test1–2:

- `<record>/{B,controller,copy}.npy`: C-order float32, shape `[N,29/32/32]`.
- `<record>/timestamps.npy`: datetime64[ns], shape `[N]`, complete valid time list.
- `<record>/segments.npy`: int64 `[K,2]`, absolute half-open row bounds `[a,b)`.
- `<record>/{hai,end}_row_indices.npy`: exact original CSV row provenance.
- `<record>/labels.npy`: uint8 `[N]`, for test records only.

Root files are `scaler_state.npz`, `events.csv`, `events.json`, `manifest.json`
and `status.json`. Scaler arrays are `mean`, `var`, `scale`, `n_samples_seen`, and
`columns`, in controller32 order. Manifest `columns_by_view`, `targets`,
`target_indices`, `copy_sources`, `copy_source_indices`, `raw_sha256` and
`array_sha256` are explicit. A complete status contains the final manifest SHA.

`data.load_view(root, record, view, mmap=True)` loads an input;
`data.load_manifest(root)` loads its identity; and
`data.split_segments(manifest, record, split)` returns `(start,end)` tuples.
The exact path is `manifest['records'][record]['splits'][split]['segments']`.
Every record has `all`; train1/2 additionally have `fit`, `validation`,
`calibration`; other records have `evaluation`. The split entry also stores row
count and absolute elapsed-second/timestamp bounds.

Support metadata under `records[record]['support'][str(L)]` is independent of the
selected L: `offline_segments` contains full segments of at least L samples,
`report_common_segments` contains `[segment_start+L-1,segment_end)`, and
`short_segments` lists every shorter segment. For offline inference, score
nonoverlapping complete windows and then a complete window ending at the true
segment end, consuming only its previously uncovered tail. `window_starts`
returns that final legal window. It is not a rule to double-count overlap.

## Labels and frozen populations

First align labels against the **complete original HAI record**, then select by
saved HAI row indices after the separate HAI/HAIEnd join. Test1 requires exact
seconds; test2 requires equal lengths and every original-row label timestamp to
equal `floor(feature_timestamp, minute)`. The minute strings are never join keys.
This checks provided minute precision and original order; it cannot independently
certify subminute label order or justify precise response-delay claims.

Rebuild all raw contiguous label runs, match each by record and start minute to
exactly one official event in `experiments/context/attack_catalog.csv`, and keep
raw boundaries, durations and discrepancies. The expected population is test1
14 events/4 directly eligible and test2 38/9, totaling 52/13. A mismatch fails
before freezing. Official named targets intersect T by exact name; D→Z,
FT→FTZ, ambiguous setpoint aliases and internal parameters do not enlarge truth.
Every event stays in the ledger even if aligned or scorable support is empty.

`events.csv/json` include string record, numeric record_number, attack_id,
start_index/end_exclusive in prepared coordinates, raw_start_index/raw_end_exclusive,
original feature times and ns boundaries, supported_points/missing_label_points,
direct_eligible/direct_scored_targets (semicolon names), manual_targets, notes,
P1_scope, loops, and mixed_process. Per-L offline/report-common supported-point
counts make incomplete coverage explicit; these are geometry, not detections.

The manual's event-table controller scopes (pp31–32) place **all 52 events in P1**;
6 also involve P2/P3 (A224/A225/A228/A231/A232/A233). Thus this particular dataset's
P1 stratum is 52 in-scope, zero out-of-scope and zero unknown, with mixed events
reported separately. An internal parameter without a `P1` tag is not evidence
of an out-of-scope event. Loop scope follows the event table; noted conflicts with
generic scenario descriptions remain unresolved for causal localization.

## Normal diagnostics and checks

```bash
python experiments/redesign20261118/data_checks.py --self-test
python experiments/redesign20261118/data.py --raw-root /data/raw --raw-manifest /data/raw.json --out /data/prepared
python experiments/redesign20261118/data_checks.py --data-dir /data/prepared --out /data/preparation-checks
```

`verify_prepared` authenticates all arrays, view equality, exact copies, support and
the frozen 52/13 population; it never scores attacks. `normal_diagnostics` reads
only train1/2 fit and validation. For L=256/512/2048 and both added-field views,
its fixed phase-0 stride-L/4 windows plus legal tails report constant-window
fraction, heater/other transitions, raw window level and shape variation,
post-RevIN variance and first-difference energy, and removal of a constant offset.
It uses actual fit-standardized inputs with population variance and epsilon 1e-5.
This describes representation information; it is not a model performance test.
A fixed Ridge(alpha=1) fitted on B29 normal fit predicts the three controller
fields on validation to describe redundancy without reselection. Whole-window
heater-off and heater-on states both become zero, while transitions can remain.
Interpret any incremental benefit as information available after this representation.
