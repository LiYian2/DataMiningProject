"""Audit prepared arrays and normal representations; never compute attack performance."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import tempfile

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

try:
    from . import data
except ImportError:
    import data


def verify_prepared(root):
    root = Path(root)
    manifest = data.load_manifest(root)
    data.require(manifest["schema_version"] == 1, "Unsupported prepared schema")
    data.require(manifest["columns_by_view"] == data.COLUMNS_BY_VIEW, "Changed field order")
    status = json.loads((root / "status.json").read_text())
    data.require(status["status"] == "COMPLETED" and status["manifest_sha256"] == data.sha256(root / "manifest.json"),
                 "Preparation not completed or manifest changed")
    for relative, expected in manifest["array_sha256"].items():
        data.require(data.sha256(root / relative) == expected, f"Prepared digest differs: {relative}")
    checked = {}
    for record in data.RECORDS:
        n = manifest["records"][record]["rows"]
        stamps = np.load(root / record / "timestamps.npy", allow_pickle=False)
        segments = np.load(root / record / "segments.npy", allow_pickle=False)
        data.require(np.array_equal(data.contiguous_segments(stamps), segments), "Wrong continuous segments")
        views = {view: data.load_view(root, record, view) for view in data.COLUMNS_BY_VIEW}
        for view, values in views.items():
            data.require(values.shape == (n, len(data.COLUMNS_BY_VIEW[view])) and values.dtype == np.float32,
                         f"Wrong array shape/dtype: {record}/{view}")
            data.require(np.isfinite(values).all(), f"Nonfinite prepared values: {record}/{view}")
        data.require(np.array_equal(views["B"], views["controller"][:, :29]), "Base differs across views")
        data.require(np.array_equal(views["B"], views["copy"][:, :29]), "Base differs in copy view")
        data.require(np.array_equal(views["copy"][:, 29:], views["B"][:, data.COPY_INDICES]), "Copies are not exact")
        if record in ("train1", "train2"):
            roles = [data.split_segments(manifest, record, split) for split in ("fit", "validation", "calibration")]
            support = [set(range(a, b)) for ranges in roles for a, b in ranges]
            data.require(all(not left & right for i, left in enumerate(support) for right in support[i + 1:]),
                         "Split supports overlap")
        if record.startswith("test"):
            labels = np.load(root / record / "labels.npy", allow_pickle=False)
            data.require(labels.shape == (n,) and labels.dtype == np.uint8 and set(np.unique(labels)) <= {0, 1},
                         "Prepared labels have wrong support/type")
        checked[record] = {"rows": n, "segments": len(segments), "copy_bit_exact": True}
    events = json.loads((root / "events.json").read_text())
    data.require(len(events) == 52 and sum(row["direct_eligible"] for row in events) == 13,
                 "Frozen event population differs")
    data.require({row["attack_id"] for row in events} == set(data.event_loops()), "Event IDs differ")
    for row in events:
        truth = set(filter(None, row["manual_targets"].split(";"))) & set(data.TARGETS)
        data.require(set(filter(None, row["direct_scored_targets"].split(";"))) == truth, "Direct target mismatch")
        data.require(row["direct_eligible"] == bool(truth), "Direct eligibility mismatch")
    return {"manifest_sha256": data.sha256(root / "manifest.json"), "checked": checked,
            "events": 52, "direct_eligible": 13, "attack_scores_read": False}


def quantiles(values):
    return dict(zip(("min", "q25", "median", "q75", "max"),
                    np.quantile(values, [0, .25, .5, .75, 1]).astype(float).tolist()))


def normalize_window(values, epsilon=1e-5):
    centered = values - values.mean(axis=1, keepdims=True)
    return centered / np.sqrt(values.var(axis=1, keepdims=True) + epsilon)


def representation_summary(array, segments, length, column, mean, scale):
    starts = data.window_starts(segments, length, stride=length // 4, phase=0)
    if not len(starts):
        return {"windows": 0, "status": "no_full_window"}
    # Only one channel is materialized at a time; no L x L tensor or model is used.
    windows = np.asarray(array[starts[:, None] + np.arange(length)[None, :], column], dtype=np.float64)
    variances = windows.var(axis=1)
    revin = normalize_window(windows)
    transitions = [np.count_nonzero(np.diff(array[a:b, column])) for a, b in segments]
    transition_pairs = sum(max(0, b - a - 1) for a, b in segments)
    return {"windows": len(starts), "stride": length // 4, "phase": 0, "tail_window_included": True,
        "constant_window_fraction": float(np.mean(np.ptp(windows, axis=1) == 0)),
        "constant_window_count": int(np.count_nonzero(np.ptp(windows, axis=1) == 0)),
        "within_window_transitions": quantiles(np.count_nonzero(np.diff(windows, axis=1), axis=1)),
        "record_split_transitions": int(sum(transitions)), "record_split_transition_pairs": int(transition_pairs),
        "transitions_per_hour": float(sum(transitions) / transition_pairs * 3600) if transition_pairs else None,
        "raw_window_mean": quantiles(windows.mean(axis=1) * scale + mean),
        "raw_window_std": quantiles(np.sqrt(variances) * scale),
        "fit_standardized_window_mean": quantiles(windows.mean(axis=1)),
        "fit_standardized_window_std": quantiles(np.sqrt(variances)),
        "revin_window_std": quantiles(revin.std(axis=1)),
        "revin_first_difference_rms": quantiles(np.sqrt(np.mean(np.diff(revin, axis=1) ** 2, axis=1))),
        "revin_max_abs_window_mean": float(np.max(np.abs(revin.mean(axis=1)))),
        "unit_standardized_offset_max_representation_change": float(np.max(np.abs(normalize_window(windows + 1) - revin))),
        "epsilon": 1e-5, "variance_ddof": 0,
        "interpretation": "per-window level removed; centered shape divided by sqrt(variance+epsilon); constants map to zero"}


def collect_split(root, manifest, record, split, columns=None):
    array = data.load_view(root, record, "controller")
    chunks = [np.asarray(array[a:b], dtype=np.float64) for a, b in data.split_segments(manifest, record, split)]
    result = np.concatenate(chunks, axis=0)
    return result if columns is None else result[:, columns]


def normal_diagnostics(root):
    """Descriptive diagnostics use train1/2 fit and validation; no held-out normal/test data."""
    root = Path(root)
    manifest = data.load_manifest(root)
    state = np.load(root / "scaler_state.npz", allow_pickle=False)
    rows = []
    for record in ("train1", "train2"):
        for split in ("fit", "validation"):
            segments = data.split_segments(manifest, record, split)
            for view, sources, indices in (
                ("controller", data.CONTROLLER_COLUMNS, (29, 30, 31)),
                ("copy", data.COPY_SOURCES, (29, 30, 31)),
            ):
                array = data.load_view(root, record, view)
                for source, column in zip(sources, indices):
                    scaler_column = data.COLUMNS_BY_VIEW["controller"].index(source)
                    for length in data.LENGTHS:
                        rows.append({"record": record, "split": split, "view": view,
                            "source": source, "L": length,
                            **representation_summary(array, segments, length, column,
                                                     state["mean"][scaler_column], state["scale"][scaler_column])})
    fit = np.concatenate([collect_split(root, manifest, record, "fit") for record in ("train1", "train2")])
    predictor = Ridge(alpha=1.0).fit(fit[:, :29], fit[:, 29:])
    predictability = []
    for record in ("train1", "train2"):
        validation = collect_split(root, manifest, record, "validation")
        prediction = predictor.predict(validation[:, :29])
        mse = np.mean((prediction - validation[:, 29:]) ** 2, axis=0)
        variance = validation[:, 29:].var(axis=0)
        for j, source in enumerate(data.CONTROLLER_COLUMNS):
            predictability.append({"record": record, "split": "validation", "source": source,
                "fit_standardized_mse": float(mse[j]), "validation_variance": float(variance[j]),
                "r2": float(1 - mse[j] / variance[j]) if variance[j] > 0 else None})
    alias_audit = []
    for source, index in zip(data.COPY_SOURCES, data.COPY_INDICES):
        identical = [target for j, target in enumerate(data.TARGETS) if np.array_equal(fit[:, index], fit[:, j])]
        alias_audit.append({"source": source, "is_target_name_or_alias": False,
            "manual_semantics": "valve position command D; target Z is measured position, not a spelling alias",
            "fit_exactly_equal_target_columns": identical,
            "numerical_identity_is_semantic_alias_evidence": False})
    return {"data_manifest_sha256": data.sha256(root / "manifest.json"),
        "normal_records_used": ["train1", "train2"], "splits_used": ["fit", "validation"],
        "calibration_train3_train4_and_attacks_used": False,
        "window_diagnostics": rows, "normal_predictability": predictability,
        "predictability_model": {"method": "Ridge", "alpha": 1.0, "fit_input": "B29", "fit_output": list(data.CONTROLLER_COLUMNS),
                                 "purpose": "describe redundancy; no feature reselection or tuning"},
        "copy_target_alias_audit": alias_audit,
        "copy_predictability": "exact coordinate copy of B; zero reconstruction error by definition",
        "heater_representation": "whole-window off and on states both map to zero; transitions can remain visible",
        "no_model_attack_performance": True}


def self_test():
    checks = []
    origin = np.datetime64("2022-01-01T00:00:00", "ns")
    stamps = origin + np.arange(30000).astype("timedelta64[s]")
    segments = data.contiguous_segments(stamps)
    splits = data.make_splits(stamps, segments, "train1")
    data.require(splits["fit"]["segments"] == [[0, 18000]], "60% cut failed")
    data.require(splits["validation"]["segments"] == [[20047, 24000]], "Validation gap failed")
    data.require(splits["calibration"]["segments"] == [[26047, 30000]], "Calibration gap failed")
    checks.append("60_20_20_and_2047_second_gaps")
    gapped = np.delete(stamps, [100, 101, 17000])
    gap_segments = data.contiguous_segments(gapped)
    split_gap = data.make_splits(gapped, gap_segments, "train1")
    data.require(split_gap["fit"]["rows"] == 17997, "Missing seconds compressed the split clock")
    starts = data.window_starts(gap_segments, 256, stride=64, phase=13)
    for start in starts:
        data.require(np.all(np.diff(gapped[start:start + 256]) == np.timedelta64(1, "s")), "Window crosses discontinuity")
    checks.append("gaps_preserved_and_windows_never_cross")
    trimmed = stamps[1:-1]
    trimmed_splits = data.make_splits(trimmed, data.contiguous_segments(trimmed), "train1",
                                    (int(stamps[0].astype(np.int64)), int(stamps[-1].astype(np.int64))))
    data.require(trimmed_splits["fit"]["rows"] == 17999, "Invalid boundary rows shifted the split clock")
    checks.append("removed_boundary_rows_do_not_shift_split_clock")
    data.require(data.window_starts([[0, 300]], 256).tolist() == [0, 44], "Tail coverage failed")
    data.require(len(data.window_starts([[0, 255]], 256)) == 0, "Short segment padded")
    checks.append("full_tail_window_and_no_padding")
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "labels.csv"
        feature = pd.date_range("2022-01-01 00:00:01", periods=125, freq="s")
        label = np.zeros(125, dtype=np.uint8); label[7:12] = 1
        pd.DataFrame({"timestamp": feature.floor("min"), "label": label}).to_csv(path, index=False)
        parsed, metadata = data.read_labels(path, feature, "test2")
        data.require(np.array_equal(parsed, label), "Test2 row order changed")
        data.require(not metadata["test2_subminute_order_independently_certified"], "False subminute certification")
        changed = pd.read_csv(path); changed.loc[4, "timestamp"] = "2022-01-01 00:01:00"
        changed.to_csv(path, index=False)
        try:
            data.read_labels(path, feature, "test2")
        except ValueError:
            pass
        else:
            raise AssertionError("Minute mismatch not rejected")
    checks.append("test2_minute_alignment_strict_and_original_order")
    constants = np.array([[0., 0., 0., 0.], [1., 1., 1., 1.]])
    data.require(np.array_equal(normalize_window(constants), np.zeros_like(constants)), "Constant heater RevIN failure")
    shape = np.array([[0., 0., 1., 1.]])
    data.require(np.allclose(normalize_window(shape), normalize_window(shape + 100)), "Offset invariance failed")
    data.require(np.any(normalize_window(shape)), "Heater transition erased")
    checks.append("revin_constant_levels_erased_transition_retained")
    base = np.random.default_rng(17).normal(size=(20, 29)).astype(np.float32)
    copy = np.column_stack([base, base[:, data.COPY_INDICES]])
    data.require(copy.shape[1] == 32 and np.array_equal(copy[:, 29:], copy[:, data.COPY_INDICES]), "Copy failure")
    data.require(all(index >= 15 for index in data.COPY_INDICES), "Copy target leakage")
    checks.append("three_non_target_command_copies_exact")
    catalog = pd.read_csv(data.ROOT / "experiments/context/attack_catalog.csv", keep_default_na=False)
    eligible = catalog.manual_targets.apply(lambda value: bool(set(value.split(";")) & set(data.TARGETS)))
    data.require(len(catalog) == 52 and eligible.sum() == 13, "Catalog eligibility failed")
    data.require(set(catalog.attack_id) == set(data.event_loops()), "Loop scope coverage failed")
    data.require(sum(any(not loop.startswith("P1-") for loop in loops.split(";"))
                     for loops in data.event_loops().values()) == 6, "Mixed process metadata differs")
    checks.append("official_52_and_13_eligibility_and_6_mixed_process")
    reconstructed = []
    for record_number in (1, 2):
        subset = catalog[catalog.record == record_number]
        first = pd.to_datetime(subset.start_minute).min() - pd.Timedelta(minutes=1)
        last = pd.to_datetime(subset.start_minute).max() + pd.Timedelta(hours=1)
        raw_time = pd.date_range(first, last, freq="s").as_unit("ns")
        labels = np.zeros(len(raw_time), dtype=np.uint8)
        for event in subset.itertuples(index=False):
            a = int((pd.Timestamp(event.start_minute) - first).total_seconds()) + 3
            labels[a:a + event.manual_duration_seconds + 1] = 1
        # Remove every row of the first event from paired support. Its ledger entry remains.
        original_rows = np.flatnonzero((labels == 0) | (np.arange(len(labels)) > 1000))
        time = raw_time[original_rows]
        segments = data.contiguous_segments(time)
        support = {str(length): {"offline_segments": [[int(a), int(b)] for a, b in segments if b-a >= length],
                                "report_common_segments": [[int(a+length-1), int(b)] for a, b in segments if b-a >= length]}
                   for length in data.LENGTHS}
        reconstructed += data.rebuild_events(catalog, f"test{record_number}", raw_time, labels, time,
                                             original_rows, support)
    data.require(len(reconstructed) == 52 and sum(row["direct_eligible"] for row in reconstructed) == 13,
                 "Metadata reconstruction changed population")
    data.require(reconstructed[0]["supported_points"] == 0, "Unsupported event discarded or given support")
    data.require(len(json.loads(json.dumps(reconstructed, allow_nan=False))) == 52,
                 "Event ledger must serialize as ordinary JSON scalars")
    checks.append("all_raw_events_retained_when_prepared_support_empty")
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        for subdir in ("hai-23.05", "haiend-23.05"):
            (root/subdir).mkdir()
        tiny_time = pd.date_range("2022-01-01", periods=10, freq="s")
        for folder, prefix, names, count in (("hai-23.05", "hai", data.BASE_COLUMNS, 86),
                                            ("haiend-23.05", "end", data.CONTROLLER_COLUMNS, 225)):
            names = list(names) + [f"unused_{i}" for i in range(count-len(names))]
            frame = pd.DataFrame(np.ones((10, count)), columns=names)
            frame.insert(0, "timestamp", tiny_time)
            if prefix == "end":
                frame = frame.drop(index=[0, 4])
                frame.loc[7, "DM-PWIT-03"] = np.nan
            frame.to_csv(root/folder/f"{prefix}-train3.csv", index=False)
        x, stamps, segments, hai_rows, end_rows, description, _, _ = data.pair_record(root, "train3")
        data.require(len(x) == 7 and hai_rows.tolist() == [1,2,3,5,6,8,9], "Paired support mismatch")
        data.require(segments.tolist() == [[0,3],[3,5],[5,7]], "Missing/nonfinite gap not preserved")
        data.require(len(description["removed_nonfinite_timestamps"]) == 1, "Missing row not audited")
    checks.append("raw_header_pairing_shared_missing_support_and_provenance")
    return {"status": "PASSED", "checks": checks, "raw_attack_values_or_scores_read": False}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        result = self_test()
        if args.out:
            data.write_json(args.out, result)
        print(json.dumps(result, indent=2))
        return
    data.require(args.data_dir is not None and args.out is not None, "Provide --data-dir and --out, or --self-test")
    args.out.mkdir(parents=True, exist_ok=False)
    verification = verify_prepared(args.data_dir)
    data.write_json(args.out / "verification.json", verification)
    diagnostics = normal_diagnostics(args.data_dir)
    data.write_json(args.out / "normal_representation.json", diagnostics)
    data.write_json(args.out / "receipt.json", {"status": "COMPLETED", "manifest_sha256": verification["manifest_sha256"],
        "source_sha256": data.sha256(Path(__file__)), "normal_only_diagnostics": True,
        "attack_performance_computed": False})
    print(json.dumps({"status": "COMPLETED", "representation_rows": len(diagnostics["window_diagnostics"])}))


if __name__ == "__main__":
    main()
