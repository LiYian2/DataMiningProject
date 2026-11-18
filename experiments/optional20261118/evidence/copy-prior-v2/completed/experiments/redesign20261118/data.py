"""Prepare full, authenticated HAI/HAIEnd 23.05 inputs without model evaluation."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
import platform
import time

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
UPSTREAM_COMMIT = "2a814cebc9a66b06c9e5cd545e2d72e65d383737"
TARGETS = (
    "P1_FCV01Z", "P1_FCV02Z", "P1_FCV03Z", "P1_FT01Z", "P1_FT02Z", "P1_FT03Z",
    "P1_LCV01Z", "P1_LIT01", "P1_PCV01Z", "P1_PCV02Z", "P1_PIT01", "P1_PIT02",
    "P1_TIT01", "P1_TIT02", "P1_TIT03",
)
EXISTING_CONTEXT = (
    "x1001_05_SETPOINT_OUT", "x1001_15_ASSIGN_OUT", "x1002_07_SETPOINT_OUT",
    "x1002_08_SETPOINT_OUT", "x1003_10_SETPOINT_OUT", "x1003_18_SETPOINT_OUT",
    "x1003_24_SUM_OUT", "P1_FCV01D", "P1_FCV02D", "P1_FCV03D", "P1_LCV01D",
    "P1_PCV01D", "P1_PCV02D", "P1_PP04SP",
)
BASE_COLUMNS = TARGETS + EXISTING_CONTEXT
CONTROLLER_COLUMNS = ("DM-PWIT-03", "DM-HT01-D", "DM-TWIT-04")
COPY_SOURCES = ("P1_FCV01D", "P1_FCV02D", "P1_FCV03D")
COPY_INDICES = tuple(BASE_COLUMNS.index(name) for name in COPY_SOURCES)
COLUMNS_BY_VIEW = {
    "B": list(BASE_COLUMNS),
    "controller": list(BASE_COLUMNS + CONTROLLER_COLUMNS),
    "copy": list(BASE_COLUMNS) + [f"copy::{name}" for name in COPY_SOURCES],
}
RECORDS = ("train1", "train2", "train3", "train4", "test1", "test2")
LENGTHS = (256, 512, 2048)
GAP = 2047
SECOND = 1_000_000_000


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha256(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n")


def load_manifest(root):
    return json.loads((Path(root) / "manifest.json").read_text())


def load_view(root, record, view, mmap=True):
    require(record in RECORDS and view in COLUMNS_BY_VIEW, "Unknown record or input view")
    return np.load(Path(root) / record / f"{view}.npy", mmap_mode="r" if mmap else None,
                   allow_pickle=False)


def split_segments(manifest, record, split):
    """Return absolute, half-open row bounds; each range is a continuous 1 Hz segment."""
    return [tuple(map(int, x)) for x in manifest["records"][record]["splits"][split]["segments"]]


def contiguous_segments(timestamps):
    stamps = np.asarray(timestamps, dtype="datetime64[ns]").astype(np.int64)
    require(len(stamps) > 0, "Empty timestamp support")
    require(np.all(stamps % SECOND == 0), "Subsecond feature timestamps are not supported")
    differences = np.diff(stamps)
    require(np.all(differences > 0), "Timestamps must be unique and strictly increasing")
    edges = np.r_[0, np.flatnonzero(differences != SECOND) + 1, len(stamps)]
    return np.stack([edges[:-1], edges[1:]], axis=1).astype(np.int64)


def intersect_segments(segments, begin, end):
    return [[max(int(a), int(begin)), min(int(b), int(end))]
            for a, b in segments if max(a, begin) < min(b, end)]


def make_splits(timestamps, segments, record, clock_bounds=None):
    """Cut elapsed time before windowing; missing seconds never compress the split clock."""
    stamps = np.asarray(timestamps, dtype="datetime64[ns]").astype(np.int64)
    first, last = (int(stamps[0]), int(stamps[-1])) if clock_bounds is None else clock_bounds
    elapsed_seconds = int((last - first) // SECOND + 1)
    a, b = elapsed_seconds * 3 // 5, elapsed_seconds * 4 // 5
    clock = {"all": (0, elapsed_seconds)}
    if record in ("train1", "train2"):
        require(a + GAP < b and b + GAP < elapsed_seconds, "Run too short for frozen gap")
        clock.update(fit=(0, a), validation=(a + GAP, b), calibration=(b + GAP, elapsed_seconds))
    else:
        clock["evaluation"] = (0, elapsed_seconds)
    splits = {}
    for name, (left, right) in clock.items():
        indices = np.searchsorted(stamps, first + np.array([left, right]) * SECOND)
        ranges = intersect_segments(segments, *indices)
        splits[name] = {"segments": ranges, "rows": sum(y - x for x, y in ranges),
                        "elapsed_seconds_bounds": [left, right],
                        "timestamp_ns_bounds": [int(first + left * SECOND),
                                                int(first + right * SECOND)]}
    return splits


def window_starts(segments, length, stride=None, phase=0, include_tail=True):
    """Full windows only, with a legal final window in every sufficiently long segment."""
    stride = length if stride is None else int(stride)
    require(length > 0 and stride > 0 and 0 <= phase < stride, "Invalid window grid")
    starts = []
    for a, b in segments:
        if b - a < length:
            continue
        current = list(range(int(a) + phase, int(b) - length + 1, stride))
        if include_tail and (not current or current[-1] != b - length):
            current.append(int(b) - length)
        starts.extend(current)
    return np.asarray(starts, dtype=np.int64)


def source_inventory(raw_root, manifest_path):
    source = json.loads(Path(manifest_path).read_text())
    require(source.get("commit", source.get("upstream_hai_commit")) == UPSTREAM_COMMIT,
            "Raw manifest must identify the pinned official HAI revision")
    files = source.get("files", source.get("raw_files", {}))
    if isinstance(files, list):
        files = {row["file"]: row for row in files}
    expected = [f"{folder}/{prefix}-{record}.csv" for record in RECORDS
                for folder, prefix in (("hai-23.05", "hai"), ("haiend-23.05", "end"))]
    expected += [f"hai-23.05/label-test{number}.csv" for number in (1, 2)]
    inventory = {}
    for relative in expected:
        metadata = files.get(relative, files.get(f"dataset/{relative}"))
        require(metadata is not None, f"Raw manifest lacks {relative}")
        if isinstance(metadata, str):
            metadata = {"sha256": metadata}
        path = Path(raw_root) / relative
        require(path.is_file(), f"Raw source missing: {path}")
        digest = sha256(path)
        require(digest == metadata["sha256"], f"Raw SHA mismatch: {relative}")
        require("bytes" not in metadata or path.stat().st_size == metadata["bytes"],
                f"Raw byte count mismatch: {relative}")
        inventory[relative] = {"sha256": digest, "bytes": path.stat().st_size}
    return inventory


def read_features(path, count, selected):
    """Reuse the earlier loader's schema/clock checks, while preserving real gaps."""
    with Path(path).open(newline="") as stream:
        header = next(csv.reader(stream))
    require(header[0].lower() == "timestamp" and len(header) == count + 1,
            f"Unexpected raw schema: {path}")
    require(len(set(header)) == len(header), f"Duplicate raw column names: {path}")
    require(set(selected) <= set(header[1:]), f"Required columns missing: {path}")
    frame = pd.read_csv(path, usecols=[header[0], *selected], dtype={x: np.float64 for x in selected})
    stamps = pd.DatetimeIndex(pd.to_datetime(frame.pop(header[0]), errors="raise"))
    require(not stamps.hasnans, f"Missing timestamp: {path}")
    stamps = pd.DatetimeIndex(stamps.to_numpy(dtype="datetime64[ns]"))
    segments = contiguous_segments(stamps)
    frame = frame.loc[:, list(selected)]
    frame.index = stamps
    values = frame.to_numpy()
    audit = {"rows": len(frame), "columns": count, "duplicate_timestamps": 0,
             "first": str(stamps[0]), "last": str(stamps[-1]),
             "segments": segments.tolist(), "missing_seconds": int(
                 (stamps[-1].value - stamps[0].value) // SECOND + 1 - len(stamps)),
             "nonfinite_selected_by_column": dict(zip(selected, (~np.isfinite(values)).sum(0).astype(int).tolist()))}
    return frame, audit


def read_labels(path, feature_timestamps, record):
    """Test2 is an all-row minute check, never a duplicate-minute merge."""
    frame = pd.read_csv(path)
    require(list(frame.columns) == ["timestamp", "label"] and len(frame) == len(feature_timestamps),
            f"Label schema/length differs from complete HAI record: {path}")
    label_time = pd.DatetimeIndex(pd.to_datetime(frame.timestamp, errors="raise"))
    expected = feature_timestamps if record == "test1" else feature_timestamps.floor("min")
    require(label_time.is_monotonic_increasing and label_time.equals(expected),
            f"Strict original-row label timestamp alignment failed: {record}")
    require(set(frame.label.unique()) == {0, 1}, f"Labels must be binary: {record}")
    return frame.label.to_numpy(dtype=np.uint8), {
        "rule": "exact_seconds" if record == "test1" else "original_row_order_all_rows_equal_feature_floor_minute",
        "raw_rows": len(frame), "aligned_before_feature_intersection": True,
        "test2_subminute_order_independently_certified": False if record == "test2" else None,
    }


def pair_record(raw_root, record):
    hai, hai_audit = read_features(Path(raw_root) / f"hai-23.05/hai-{record}.csv", 86, BASE_COLUMNS)
    end, end_audit = read_features(Path(raw_root) / f"haiend-23.05/end-{record}.csv", 225, CONTROLLER_COLUMNS)
    common = hai.index.intersection(end.index, sort=False)
    require(len(common) > 0, f"No paired support: {record}")
    paired_clock_bounds = (int(common[0].value), int(common[-1].value))
    aligned = np.column_stack([hai.loc[common].to_numpy(), end.loc[common].to_numpy()])
    finite = np.isfinite(aligned).all(1)
    dropped_nonfinite = common[~finite]
    common, aligned = common[finite], np.ascontiguousarray(aligned[finite], dtype=np.float64)
    require(len(common) > 0, f"No finite paired support: {record}")
    hai_rows, end_rows = hai.index.get_indexer(common), end.index.get_indexer(common)
    segments = contiguous_segments(common)
    heater_values = np.unique(aligned[:, 30])
    require(set(heater_values) <= {0.0, 1.0}, f"Heater command violates Boolean field semantics: {record}")
    description = {"rows": len(common), "first": str(common[0]), "last": str(common[-1]),
        "source_views": {"hai": hai_audit, "end": end_audit},
        "alignment": "unique (record, second timestamp) inner join, then shared finite-row support",
        "hai_unmatched_timestamps": [str(x) for x in hai.index.difference(end.index)],
        "end_unmatched_timestamps": [str(x) for x in end.index.difference(hai.index)],
        "removed_nonfinite_timestamps": [str(x) for x in dropped_nonfinite],
        "segments": segments.tolist(), "paired_clock_ns_bounds_inclusive": list(paired_clock_bounds),
        "heater_raw_unique_values": heater_values.tolist(),
        "splits": make_splits(common, segments, record, paired_clock_bounds),
        "support": {str(length): {
            "offline_segments": [[int(a), int(b)] for a, b in segments if b - a >= length],
            "report_common_segments": [[int(a + length - 1), int(b)] for a, b in segments if b - a >= length],
            "short_segments": [[int(a), int(b)] for a, b in segments if b - a < length],
        } for length in LENGTHS}}
    labels = label_metadata = None
    if record.startswith("test"):
        labels, label_metadata = read_labels(Path(raw_root) / f"hai-23.05/label-{record}.csv", hai.index, record)
        description["label_alignment"] = label_metadata
    return aligned, common, segments, hai_rows, end_rows, description, hai.index, labels


def event_loops():
    """Official event-table controller scopes, printed manual v4 pp31-32."""
    result = {}
    for ids, loops in (
        (range(101, 108), "P1-PC"), (range(108, 115), "P1-FC"),
        (range(201, 206), "P1-LC"), ([206], "P1-PC"), ([207, 208], "P1-LC"),
        (range(209, 214), "P1-CC"), (range(214, 218), "P1-TC"),
        ([218, 222, 237], "P1-PC"), ([219], "P1-FC"), ([220, 238], "P1-LC"),
        ([221], "P1-HC"), ([223, 234], "P1-CC"), ([224], "P1-LC;P2-SC"),
        ([225, 233], "P1-LC;P2-TC"), ([226], "P1-PC;P1-FC"),
        ([227], "P1-FC;P1-LC"), ([228], "P1-PC;P2-SC"),
        ([229, 230], "P1-TC;P1-PC"), ([231], "P1-FC;P3-LC"),
        ([232], "P1-TC;P2-SC"), ([235, 236], "P1-TC"),
    ):
        result.update({f"A{number}": loops for number in ids})
    return result


def rebuild_events(catalog, record, raw_timestamps, raw_labels, paired_timestamps, hai_rows, support):
    """Retain every official event, including events with zero prepared/scorable support."""
    edges = np.diff(np.r_[0, raw_labels, 0].astype(np.int8))
    begins, ends = np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)
    subset = catalog[catalog.record == int(record[-1])]
    require(len(begins) == len(subset), f"Binary label runs differ from official catalog: {record}")
    rows, matched = [], set()
    loops = event_loops()
    for number, (a, b) in enumerate(zip(begins, ends), 1):
        stamp = raw_timestamps[a]
        candidates = subset[pd.to_datetime(subset.start_minute) == stamp.floor("min")]
        require(len(candidates) == 1, f"Ambiguous/unmatched official event: {record}/{stamp}")
        event = candidates.iloc[0]
        require(event.attack_id not in matched, f"Repeated event match: {event.attack_id}")
        matched.add(event.attack_id)
        named = set(filter(None, event.manual_targets.split(";")))
        direct = named & set(TARGETS)
        left, right = map(int, np.searchsorted(hai_rows, [a, b]))
        row = {"record": record, "record_number": int(record[-1]), "attack_id": event.attack_id,
               "label_run_id": number, "raw_start_index": int(a), "raw_end_exclusive": int(b),
               "start_index": int(left), "end_exclusive": int(right),
               "feature_start_time": str(stamp), "feature_end_time_inclusive": str(raw_timestamps[b - 1]),
               "feature_start_ns": int(stamp.value),
               "feature_end_exclusive_ns": int(raw_timestamps[b - 1].value + SECOND),
               "manual_start_minute": event.start_minute, "label_duration_points": int(b - a),
               "manual_duration_seconds": int(event.manual_duration_seconds),
               "duration_difference": int(b - a - event.manual_duration_seconds),
               "supported_points": int(right - left), "missing_label_points": int(b - a - right + left),
               "manual_targets": event.manual_targets, "direct_scored_targets": ";".join(sorted(direct)),
               "unscored_named_targets": ";".join(sorted(named - set(TARGETS))),
               "direct_eligible": bool(direct), "all_named_targets_scored": named <= set(TARGETS),
               "loops": loops[event.attack_id], "P1_scope": "in_scope",
               "mixed_process": any(not x.startswith("P1-") for x in loops[event.attack_id].split(";")),
               "loop_basis": "official event-table controller labels; conflicting generic scenarios remain unresolved",
               "notes": event.notes}
        for length in LENGTHS:
            for kind in ("offline", "report_common"):
                ranges = support[str(length)][f"{kind}_segments"]
                row[f"{kind}_supported_points_L{length}"] = sum(max(0, min(right, y) - max(left, x)) for x, y in ranges)
        rows.append(row)
    return rows


def prepare(raw_root, raw_manifest, out, catalog_path=None):
    started = time.monotonic()
    raw_root, out = Path(raw_root).resolve(), Path(out).resolve()
    require(not out.exists(), f"Output exists; use a fresh preparation directory: {out}")
    catalog_path = Path(catalog_path or ROOT / "experiments/context/attack_catalog.csv")
    inventory = source_inventory(raw_root, raw_manifest)
    catalog = pd.read_csv(catalog_path, keep_default_na=False)
    require(len(catalog) == 52 and catalog.attack_id.is_unique, "Official catalog must contain 52 unique events")
    require(set(catalog.attack_id) == set(event_loops()), "Controller-scope transcription differs from catalog")
    require(set(COPY_SOURCES) <= set(EXISTING_CONTEXT) and not set(COPY_SOURCES) & set(TARGETS), "Copy target leakage")
    out.mkdir(parents=True)
    write_json(out / "status.json", {"status": "RUNNING"})
    raw, records, labels, events, arrays = {}, {}, {}, [], {}
    try:
        for record in RECORDS:
            x, stamps, segments, hai_rows, end_rows, description, raw_stamps, raw_labels = pair_record(raw_root, record)
            raw[record], records[record] = x, description
            folder = out / record
            folder.mkdir()
            for name, value in (("timestamps", stamps.to_numpy(dtype="datetime64[ns]")),
                                ("segments", segments), ("hai_row_indices", hai_rows), ("end_row_indices", end_rows)):
                np.save(folder / f"{name}.npy", value, allow_pickle=False)
            if raw_labels is not None:
                labels[record] = raw_labels[hai_rows]
                np.save(folder / "labels.npy", labels[record], allow_pickle=False)
                events += rebuild_events(catalog, record, raw_stamps, raw_labels, stamps, hai_rows, description["support"])
        scaler = StandardScaler()
        for record in ("train1", "train2"):
            for a, b in records[record]["splits"]["fit"]["segments"]:
                scaler.partial_fit(raw[record][a:b])
        require(np.isfinite(scaler.scale_).all() and (scaler.scale_ > 0).all(), "Invalid fit-only scales")
        np.savez(out / "scaler_state.npz", mean=scaler.mean_, var=scaler.var_, scale=scaler.scale_,
                 n_samples_seen=scaler.n_samples_seen_, columns=np.asarray(COLUMNS_BY_VIEW["controller"]))
        for record in RECORDS:
            controller = np.ascontiguousarray(scaler.transform(raw.pop(record)), dtype=np.float32)
            base = np.ascontiguousarray(controller[:, :29])
            copy = np.column_stack([base, base[:, COPY_INDICES]])
            for view, value in (("B", base), ("controller", controller), ("copy", copy)):
                require(value.shape[1] == len(COLUMNS_BY_VIEW[view]) and np.isfinite(value).all(), "Bad prepared array")
                np.save(out / record / f"{view}.npy", value, allow_pickle=False)
            require(np.array_equal(copy[:, 29:], base[:, COPY_INDICES]), "Copies are not bit-exact")
        require(len(events) == 52 and sum(row["direct_eligible"] for row in events) == 13,
                "Event population changed; review metadata before freezing")
        for record, expected in (("test1", (14, 4)), ("test2", (38, 9))):
            rows = [event for event in events if event["record"] == record]
            require((len(rows), sum(event["direct_eligible"] for event in rows)) == expected, "Per-record population mismatch")
        pd.DataFrame(events).to_csv(out / "events.csv", index=False)
        write_json(out / "events.json", events)
        for path in sorted(out.rglob("*.npy")) + [out / "scaler_state.npz", out / "events.csv", out / "events.json"]:
            arrays[str(path.relative_to(out))] = sha256(path)
        manifest = {"schema_version": 1, "upstream_hai_commit": UPSTREAM_COMMIT,
            "raw_root": str(raw_root), "raw_manifest_sha256": sha256(raw_manifest),
            "raw_sha256": {name: value["sha256"] for name, value in inventory.items()}, "raw_files": inventory,
            "array_sha256": arrays, "columns_by_view": COLUMNS_BY_VIEW, "targets": list(TARGETS),
            "target_indices": list(range(15)), "copy_sources": list(COPY_SOURCES), "copy_source_indices": list(COPY_INDICES),
            "copy_scaler_rule": "copy source mean/variance/scale; append exact fit-standardized float32 source values",
            "scaler": {"fit_records": ["train1", "train2"], "fit_rows": int(scaler.n_samples_seen_),
                       "ddof": 0, "zero_variance_columns": [name for name, var in zip(COLUMNS_BY_VIEW["controller"], scaler.var_) if var == 0],
                       "safe_scale_rule": "sklearn StandardScaler; exact and numerically constant features use scale 1; raw variance saved"},
            "split_rule": {"fractions": [0.6, 0.2, 0.2], "gap_seconds": GAP, "basis": "elapsed seconds on paired run bounds before windowing"},
            "records": records, "events": {"count": 52, "direct_eligible": 13, "by_record": {"test1": [14, 4], "test2": [38, 9]},
                "catalog_path": str(catalog_path), "catalog_sha256": sha256(catalog_path),
                "P1_scope_counts": {"in_scope": 52, "out_of_scope": 0, "unknown": 0}, "mixed_process_events": 6,
                "eligibility_rule": "exact official named-target intersection; no command-position, converted-signal or unresolved alias substitution"},
            "source_sha256": {name: sha256(HERE / name) for name in ("data.py", "data_checks.py", "DATA_CONTRACT.md")},
            "versions": {"python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__},
            "model_predictions_read": False, "attack_performance_computed": False,
            "elapsed_seconds": time.monotonic() - started}
        write_json(out / "manifest.json", manifest)
        write_json(out / "status.json", {"status": "COMPLETED", "manifest_sha256": sha256(out / "manifest.json")})
        return manifest
    except Exception as exc:
        write_json(out / "status.json", {"status": "FAILED", "error": f"{type(exc).__name__}: {exc}"})
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-root", type=Path, required=True)
    parser.add_argument("--raw-manifest", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--catalog", type=Path)
    args = parser.parse_args()
    result = prepare(args.raw_root, args.raw_manifest, args.out, args.catalog)
    print(json.dumps({"status": "COMPLETED", "records": {k: v["rows"] for k, v in result["records"].items()},
                      "events": result["events"]["count"], "direct_eligible": result["events"]["direct_eligible"]}))


if __name__ == "__main__":
    main()
