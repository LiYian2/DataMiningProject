"""Summarize complete frozen evaluation tables, preserving every seed and record.

Usage: python results_summary.py --evaluation EVAL [--evaluation EVAL2]
    --synthetic-replay REPLAY --normal-diagnostics NORMAL_JSON --out NEW_DIR
Only completed evaluator receipts are accepted. No predictions or labels are read.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
SEEDS = (2021, 3021, 4021)
RECORDS = ("train3", "train4", "test1", "test2")
TESTS = ("test1", "test2")
EXPECTED_EVENTS = {"test1": 14, "test2": 38}
EXPECTED_ELIGIBLE = {"test1": 4, "test2": 9}
READOUTS = ("catch", "loo", "loo_fit_rms")
QUANTILES = (.90, .95, .975, .99, .995)
IDENTITY = ("id", "family", "input", "mask", "access", "seed")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text())


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False, ensure_ascii=False) + "\n")


def bool_column(series):
    if series.dtype == bool:
        return series
    values = series.astype(str).str.lower()
    require(values.isin(("true", "false", "1", "0")).all(), f"Invalid Boolean values: {series.name}")
    return values.isin(("true", "1"))


def validate_columns(frame, columns, label):
    require(set(columns) <= set(frame.columns), f"{label} missing columns: {sorted(set(columns)-set(frame.columns))}")


def verify_evaluations(directories):
    receipts, sources, tables = [], {}, {}
    for directory in directories:
        directory = Path(directory).resolve()
        receipt_path = directory / "evaluation_receipt.json"
        receipt = read_json(receipt_path)
        require(receipt.get("all_predictions_precede_label_load") is True, "Evaluator did not certify the prediction barrier")
        require(receipt.get("expected_events") == 52 and receipt.get("expected_eligible_events") == 13,
                "Evaluator population differs from frozen 52/13")
        require(receipt.get("data_origin") != "synthetic_fixture", "Fixtures cannot enter real result summaries")
        sources[str(receipt_path)] = sha(receipt_path)
        for name, expected in receipt["table_sha256"].items():
            path = directory / f"{name}.csv"
            require(sha(path) == expected, f"Evaluation table changed after receipt: {path}")
            sources[str(path)] = expected
            try:
                table = pd.read_csv(path)
            except pd.errors.EmptyDataError:
                table = pd.DataFrame()
            tables.setdefault(name, []).append(table)
        receipts.append(receipt)
    require(bool(receipts), "At least one completed evaluation is required")
    require(len({receipt["data_manifest_sha256"] for receipt in receipts}) == 1,
            "Evaluation blocks use different prepared data identities")
    combined = {name: pd.concat(frames, ignore_index=True) for name, frames in tables.items()}
    return combined, sources, receipts


def validate_point_matrix(points, block="all"):
    validate_columns(points, [*IDENTITY, "record", "ap", "normal_fpr", "events", "eligible_events", "detected", "timely"], "point_metrics")
    selected_families = ("main", "access") if block == "all" else (block,)
    require(not points.duplicated(["id", "record"]).any(), "Duplicate point result IDs/records across evaluation inputs")
    for family in selected_families:
        axes = ("frequency", "shared") if family == "main" else ("visible", "hidden")
        key = "mask" if family == "main" else "access"
        inputs = ("B", "controller", "copy") if family == "main" else ("controller", "copy")
        expected = {(seed, record, axis, view) for seed in SEEDS for record in RECORDS for axis in axes for view in inputs}
        subset = points[points.family == family]
        observed = set(map(tuple, subset[["seed", "record", key, "input"]].to_numpy()))
        require(observed == expected and len(subset) == len(expected), f"Incomplete or unexpected {family} factorial")
        attack = subset[subset.record.isin(TESTS)]
        require(np.isfinite(attack.ap).all() and attack.ap.between(0, 1).all(), "Attack AP missing or outside [0,1]")
        for record in TESTS:
            current = attack[attack.record == record]
            require(current.events.eq(EXPECTED_EVENTS[record]).all(), "Detection denominator changed")
            require(current.eligible_events.eq(EXPECTED_ELIGIBLE[record]).all(), "Localization denominator changed")
            require(current.detected.between(0, EXPECTED_EVENTS[record]).all(), "Invalid detected-event count")
            require(current.timely.between(0, current.detected).all(), "Timely count exceeds offline detections")
    return points[points.family.isin(selected_families)].copy()


def summarize(frame, keys, metrics, expected_seeds=SEEDS):
    """Aggregate only after each replicate has its own declared estimand."""
    rows = []
    for identity, group in frame.groupby(keys, dropna=False, sort=True):
        identity = identity if isinstance(identity, tuple) else (identity,)
        require(set(group.seed) == set(expected_seeds) and len(group) == len(expected_seeds),
                f"Incomplete/duplicate replicate set in {dict(zip(keys, identity))}")
        for metric in metrics:
            values = group[metric].to_numpy(dtype=float)
            require(np.isfinite(values).all(), f"Missing metric cannot be silently dropped: {metric}/{identity}")
            rows.append({**dict(zip(keys, identity)), "metric": metric, "seeds": len(values),
                "mean": float(values.mean()), "sample_sd": float(values.std(ddof=1)),
                "minimum": float(values.min()), "maximum": float(values.max()),
                "positive": int(np.sum(values > 0)), "zero": int(np.sum(values == 0)), "negative": int(np.sum(values < 0))})
    return pd.DataFrame(rows)


def factorial_tables(points):
    raw = points[points.record.isin(TESTS)].copy()
    keys = ["family", "input", "mask", "access", "seed"]
    equal = raw.groupby(keys, dropna=False, as_index=False).ap.mean()
    equal["record"] = "equal_record_mean"
    ap = pd.concat([raw[[*keys, "record", "ap"]], equal[[*keys, "record", "ap"]]], ignore_index=True)
    ap_summary = summarize(ap, ["family", "input", "mask", "access", "record"], ["ap"])
    contrasts = []
    for (family, seed, record), group in raw.groupby(["family", "seed", "record"], sort=True):
        axes = ("frequency", "shared") if family == "main" else ("visible", "hidden")
        axis_key = "mask" if family == "main" else "access"
        values = {(getattr(row, axis_key), row.input): row.ap for row in group.itertuples(index=False)}
        delta = {}
        for axis in axes:
            delta[axis] = values[axis, "controller"] - values[axis, "copy"]
            comparisons = {f"controller_minus_copy_{axis}": delta[axis]}
            if family == "main":
                comparisons.update({f"controller_minus_B_{axis}": values[axis, "controller"] - values[axis, "B"],
                                    f"copy_minus_B_{axis}": values[axis, "copy"] - values[axis, "B"]})
            for metric, value in comparisons.items():
                contrasts.append(dict(family=family, seed=seed, record=record, metric=metric, value=float(value)))
        interaction = delta[axes[0]]-delta[axes[1]] if family == "main" else delta[axes[1]]-delta[axes[0]]
        contrasts.append(dict(family=family, seed=seed, record=record, metric="interaction", value=float(interaction)))
    contrasts = pd.DataFrame(contrasts)
    equal = contrasts.groupby(["family", "seed", "metric"], as_index=False).value.mean()
    equal["record"] = "equal_record_mean"
    contrasts = pd.concat([contrasts, equal], ignore_index=True)
    # Keep the named paired estimand separate from the aggregated value column.
    summaries = []
    for (family, record, metric), group in contrasts.groupby(["family", "record", "metric"]):
        require(set(group.seed) == set(SEEDS) and len(group) == 3, "Incomplete contrast replicates")
        value = group.value.to_numpy()
        summaries.append(dict(family=family, record=record, metric=metric, seeds=3,
            mean=float(value.mean()), sample_sd=float(value.std(ddof=1)), positive=int((value>0).sum()),
            zero=int((value==0).sum()), negative=int((value<0).sum()), minimum=float(value.min()), maximum=float(value.max())))
    return ap, ap_summary, contrasts, pd.DataFrame(summaries)


def reference(frame):
    return frame[(frame.family == "main") & (frame.input == "B") & (frame["mask"] == "frequency")].copy()


def reference_report_tables(reports):
    validate_columns(reports, [*IDENTITY, "record", "cadence", "threshold_kind", "quantile", "primary", "events",
        "timely_events", "clock_possible_events", "normal_points", "normal_hours", "reports", "positive_reports",
        "new_episodes_during_normal", "held_alarm_normal_points"], "report_metrics")
    selected = reference(reports)
    selected["primary"] = bool_column(selected.primary)
    require(not selected.empty, "Main B/frequency reference reports missing")
    cadences = sorted(selected.cadence.unique())
    require(len(cadences) == 2 and cadences[0] == 128 and cadences[1] in (256,512,2048), "Unexpected report cadence comparison")
    for (seed, record, cadence), group in selected.groupby(["seed", "record", "cadence"]):
        require(len(group) == 6 and set(group.loc[group.threshold_kind == "report", "quantile"]) == set(QUANTILES),
                "Incomplete threshold sensitivity grid")
        require((group.threshold_kind == "point_q99").sum() == 1, "Missing separate point-q99 protocol")
    require(set(selected.seed) == set(SEEDS) and set(selected.record) == set(RECORDS), "Reference records/seeds missing")
    require(len(selected) == 3*4*2*6, "Reference report cells duplicated or missing")
    primaries = selected.loc[selected.primary, "quantile"].unique()
    require(len(primaries) <= 1 and (len(primaries) == 0 or primaries[0] in (.9,.95)), "Unsupported or mixed primary report quantiles")
    keys = ["seed", "cadence", "threshold_kind", "quantile", "primary"]
    rows = []
    for identity, group in selected.groupby(keys, dropna=False):
        identity = dict(zip(keys, identity))
        attack = group[group.record.isin(TESTS)]
        normal = group[group.record.isin(("train3", "train4"))]
        require(set(attack.record) == set(TESTS) and len(attack) == 2 and len(normal) == 2, "Reference support incomplete")
        require(all(int(row.events) == EXPECTED_EVENTS[row.record] for row in attack.itertuples()), "Report event denominator changed")
        require(attack.timely_events.between(0, attack.clock_possible_events).all(), "Timely reports exceed clock ceiling")
        points = int(normal.normal_points.sum()); hours = float(normal.normal_hours.sum()); releases = int(normal.reports.sum())
        require(points > 0 and hours > 0 and releases > 0, "Empty pure-normal report support")
        rows.append({**identity, "record": "all52_and_pooled_train3_train4", "events": 52,
            "timely_events": int(attack.timely_events.sum()), "clock_possible_events": int(attack.clock_possible_events.sum()),
            "timely_fraction": float(attack.timely_events.sum()/52), "clock_possible_fraction": float(attack.clock_possible_events.sum()/52),
            "normal_points": points, "normal_hours": hours, "reports": releases,
            "positive_report_fraction": float(normal.positive_reports.sum()/releases),
            "new_episodes_per_normal_hour": float(normal.new_episodes_during_normal.sum()/hours),
            "held_alarm_normal_fraction": float(normal.held_alarm_normal_points.sum()/points)})
    pooled = pd.DataFrame(rows)
    summary = summarize(pooled, ["record", "cadence", "threshold_kind", "quantile", "primary"],
        ["timely_events", "clock_possible_events", "timely_fraction", "positive_report_fraction",
         "new_episodes_per_normal_hour", "held_alarm_normal_fraction"])
    return selected, pooled, summary


def localization_tables(frame, kind):
    validate_columns(frame, [*IDENTITY, "record", "readout", "eligible_events", "timely_events"], f"{kind}_localization_summary")
    selected = reference(frame)
    keys = ["seed", "readout"] + (["clock"] if kind == "offline" else ["cadence", "threshold_kind", "quantile", "primary"])
    if kind == "report":
        selected["primary"] = bool_column(selected.primary)
    require(set(selected.readout) == set(READOUTS), "Table3 requires all three fixed-reference readouts; evaluate with --baseline-dir")
    require(set(selected.seed) == set(SEEDS) and set(selected.record) == set(TESTS), "Localization seed/record coverage incomplete")
    require(len(selected) == (36 if kind == "offline" else 216), "Localization readout/protocol cells missing or duplicated")
    if kind == "offline":
        require(set(selected.clock) == {"sample_t", "available_q"}, "Both offline inspection clocks are required")
    rows = []
    for identity, group in selected.groupby(keys, dropna=False):
        identity = dict(zip(keys, identity))
        require(len(group) == 2 and set(group.record) == set(TESTS), "Localization record missing or duplicated")
        require(all(int(row.eligible_events) == EXPECTED_ELIGIBLE[row.record] for row in group.itertuples()), "Eligible denominator changed")
        row = {**identity, "record": "all13", "eligible_events": 13, "timely_events": int(group.timely_events.sum())}
        for k in (1,3,5):
            for prefix in ("joint", "joint_timely"):
                count = int(group[f"{prefix}_hit_at_{k}"].sum())
                require(0 <= count <= 13, "Invalid localization count")
                row[f"{prefix}_hit_at_{k}"] = count
                row[f"{prefix}_hit_fraction_at_{k}"] = count/13
                row[f"{prefix}_recall_at_{k}"] = float(np.average(group[f"{prefix}_recall_at_{k}"], weights=group.eligible_events))
        rows.append(row)
    pooled = pd.DataFrame(rows)
    summary_keys = [name for name in keys if name != "seed"] + ["record"]
    metrics = [f"{prefix}_{measure}_at_{k}" for k in (1,3,5) for prefix in ("joint", "joint_timely")
               for measure in ("hit", "hit_fraction", "recall")]
    result = summarize(pooled, summary_keys, metrics)
    return selected, pooled, result


def validate_fixed_alarms(frame, kind):
    selected = reference(frame)
    keys = ["seed", "record", "attack_id"] + (["clock"] if kind == "offline" else ["cadence", "threshold_kind", "quantile", "primary"])
    validate_columns(selected, [*keys, "readout", "first_report", "timely"], f"{kind}_localization")
    for identity, group in selected.groupby(keys, dropna=False):
        require(len(group) == 3 and set(group.readout) == set(READOUTS), f"Missing readout at fixed alarm: {identity}")
        for name in ("first_report", "timely"):
            require(group[name].nunique(dropna=False) == 1, f"Readout changes reference alarm: {identity}/{name}")
    return len(selected)


def verify_synthetic(directory):
    directory = Path(directory).resolve()
    manifest = read_json(directory / "manifest.json")
    gate = read_json(directory / "replay_gate.json")
    require(manifest["status"] == "COMPLETED" and read_json(directory / "status.json")["status"] == "COMPLETED", "Synthetic replay incomplete")
    require(gate["passed"] and gate["all_original_score_arrays_recomputed"] and not manifest["cpu_only"], "Fig3 requires the complete checkpoint replay")
    sources = {str(directory/"manifest.json"): sha(directory/"manifest.json"), str(directory/"status.json"):sha(directory/"status.json")}
    for relative, expected in manifest["output_sha256"].items():
        require(sha(directory/relative) == expected, f"Synthetic replay artifact changed: {relative}")
        sources[str(directory/relative)] = expected
    metrics = pd.read_csv(directory / "metrics.csv")
    validation = pd.read_csv(directory / "validation.csv")
    require(len(metrics) == 648 and len(validation) == 18, "Incomplete synthetic metrics/validation ledger")
    require(set(metrics.replicate) == {141111,142222,143333}, "Synthetic replicate identities differ")
    return metrics, validation, sources


def build_tables(tables, block="all"):
    points = validate_point_matrix(tables["point_metrics"], block)
    ap, ap_summary, contrast, contrast_summary = factorial_tables(points)
    products = {"point_metrics_raw": points, "ap_seed_record": ap, "ap_summary": ap_summary,
                "contrasts_seed_record": contrast, "contrast_summary": contrast_summary}
    if block in ("all", "main"):
        raw, pooled, summary = reference_report_tables(tables["report_metrics"])
        products.update(report_metrics_raw=tables["report_metrics"], reference_report_raw=raw,
                        reference_report_pooled=pooled, reference_report_summary=summary)
        for kind in ("offline", "report"):
            validate_fixed_alarms(tables[f"{kind}_localization"], kind)
            raw, pooled, summary = localization_tables(tables[f"{kind}_localization_summary"], kind)
            products.update({f"table3_{kind}_record": raw, f"table3_{kind}_seed": pooled, f"table3_{kind}_summary": summary,
                             f"table3_{kind}_event_raw": reference(tables[f"{kind}_localization"])})
        products["reference_report_events_raw"] = reference(tables["report_events"])
        products["reference_offline_events_raw"] = reference(tables["offline_events"])
    return products


def markdown_tables(products, out, fixture=False):
    lines = ["# CATCH controlled comparison summaries", "",
        "**SYNTHETIC FIXTURE — NOT EXPERIMENT RESULTS**" if fixture else "Source tables were authenticated against their completed evaluator receipts.", "",
        "AP contrasts pair each seed and record first. The two record APs receive equal weight within each seed; summaries then use three seeds and sample SD (ddof=1). SD is descriptive, not a confidence interval or a significance test.", "",
        "| Family | Record | Paired contrast | Mean | Sample SD | Positive / zero / negative seeds |",
        "|---|---|---|---:|---:|---:|"]
    for row in products["contrast_summary"].itertuples():
        lines.append(f"| {row.family} | {row.record} | {row.metric} | {row.mean:.6f} | {row.sample_sd:.6f} | {row.positive} / {row.zero} / {row.negative} |")
    if "table3_offline_seed" in products:
        lines += ["", "Table 3 uses B/frequency alarms, identical q for CATCH/LOO/LOO fit-RMS, and all 13 directly eligible events. Missing detections, late reports and missing ranks remain failures. Counts sum test1/test2; recall averages weight the 4 and 9 eligible-event populations.", "",
            "| Offline clock | Readout | Timely Top1 / 13 | Timely Top3 / 13 | Timely Top5 / 13 |",
            "|---|---|---:|---:|---:|"]
        for (clock, readout), group in products["table3_offline_seed"].groupby(["clock", "readout"]):
            cells = [f'{group[f"joint_timely_hit_at_{k}"].mean():.3f} ± {group[f"joint_timely_hit_at_{k}"].std(ddof=1):.3f}' for k in (1,3,5)]
            lines.append(f"| {clock} | {readout} | {' | '.join(cells)} |")
        lines += ["", "Report-level Table 3 is retained separately for each cadence and threshold protocol; no point-threshold table is presented as a report-threshold result. Normal burden pools train3/train4 by observed seconds/reports, with per-record values retained. Report timing uses all 52 events; test2 label precision does not independently certify subminute response ordering."]
    (out / "RESULTS_SUMMARY.md").write_text("\n".join(lines) + "\n")


def build(evaluations, out, block="all", synthetic_replay=None, normal_diagnostics=None):
    require(block != "all" or synthetic_replay is not None, "The complete figure package requires --synthetic-replay; use --block main/access for staged industrial output")
    tables, sources, receipts = verify_evaluations(evaluations)
    products = build_tables(tables, block)
    if synthetic_replay is not None:
        metrics, validation, verified = verify_synthetic(synthetic_replay)
        sources.update(verified); products["synthetic_metrics_raw"] = metrics; products["synthetic_validation_raw"] = validation
    normal = None
    if normal_diagnostics is not None:
        normal_path = Path(normal_diagnostics).resolve(); normal = read_json(normal_path)
        require(normal["no_model_attack_performance"] and not normal["calibration_train3_train4_and_attacks_used"], "R6 diagnostics used undeclared held-out records")
        require(normal["data_manifest_sha256"] == receipts[0]["data_manifest_sha256"], "R6 diagnostic belongs to another preparation")
        sources[str(normal_path)] = sha(normal_path)
    out = Path(out).resolve()
    require(not out.exists(), "Summary output exists; preserve it and use a fresh directory")
    out.mkdir(parents=True)
    for name, frame in products.items():
        frame.to_csv(out / f"{name}.csv", index=False)
    if normal is not None:
        write_json(out / "normal_representation.json", normal)
    markdown_tables(products, out)
    manifest = {"status": "COMPLETED", "data_origin": "authenticated_experiment_outputs", "block": block,
        "data_manifest_sha256": receipts[0]["data_manifest_sha256"], "evaluation_receipts": len(receipts),
        "source_sha256": sources, "script_sha256": sha(Path(__file__)),
        "seeds": list(SEEDS), "AP_record_weight": "equal within each seed", "SD": "sample, ddof=1, n=3",
        "significance_claims": False, "detection_denominator": 52, "localization_denominator": 13,
        "readout_alarm_identity_checked": block in ("all", "main"),
        "output_sha256": {path.name: sha(path) for path in sorted(out.iterdir()) if path.is_file()}}
    write_json(out / "summary_manifest.json", manifest)
    return manifest


def self_test():
    rows = []
    for family in ("main", "access"):
        key = "mask" if family == "main" else "access"
        axes = ("frequency", "shared") if family == "main" else ("visible", "hidden")
        inputs = ("B", "controller", "copy") if family == "main" else ("controller", "copy")
        for seed_index, seed in enumerate(SEEDS):
            for record_index, record in enumerate(RECORDS):
                for axis_index, axis in enumerate(axes):
                    for view in inputs:
                        # Deliberately mixed-sign paired gains, kept in all summaries.
                        value = .5 + .03*seed_index + .02*record_index + (.04 if view == "copy" else -.02 if view == "controller" and axis_index else .06)
                        rows.append(dict(id=f"{family}-{axis}-{view}-{seed}", family=family, input=view,
                            mask=axis if key == "mask" else "frequency", access=axis if key == "access" else "ordinary", seed=seed,
                            record=record, ap=value if record in TESTS else np.nan, normal_fpr=.01,
                            events=EXPECTED_EVENTS.get(record,0), eligible_events=EXPECTED_ELIGIBLE.get(record,0), detected=0, timely=0))
    points = validate_point_matrix(pd.DataFrame(rows))
    ap, summary, contrast, contrasts = factorial_tables(points)
    main = contrast[(contrast.family == "main") & (contrast.record == "equal_record_mean") & (contrast.metric == "interaction")]
    require(np.allclose(main.value, .08), "Main interaction sign/order incorrect")
    access = contrast[(contrast.family == "access") & (contrast.record == "equal_record_mean") & (contrast.metric == "interaction")]
    require(np.allclose(access.value, -.08), "Access interaction sign/order incorrect")
    require((contrast.value < 0).any(), "Negative contrasts were dropped")
    try:
        validate_point_matrix(points.iloc[1:])
    except ValueError:
        pass
    else:
        raise AssertionError("Incomplete factorial accepted")
    report_rows, localization = [], []
    for seed in SEEDS:
        identity = dict(id=f"reference-{seed}", family="main", input="B", mask="frequency", access="ordinary", seed=seed)
        for record in RECORDS:
            for cadence in (128,256):
                for kind, q in [("point_q99", np.nan)] + [("report", q) for q in QUANTILES]:
                    normal_multiplier = 1 if record == "train3" else 3
                    report_rows.append({**identity, "record": record, "cadence": cadence, "threshold_kind": kind,
                        "quantile": q, "primary": kind == "report" and q == .95,
                        "events": EXPECTED_EVENTS.get(record,0), "timely_events": 1 if record == "test1" else 2 if record == "test2" else 0,
                        "clock_possible_events": EXPECTED_EVENTS.get(record,0), "normal_points": 3600*normal_multiplier,
                        "normal_hours": normal_multiplier, "reports": 100*normal_multiplier,
                        "positive_reports": 2 if record == "train3" else 3,
                        "new_episodes_during_normal": 4 if record == "train3" else 6,
                        "held_alarm_normal_points": 360 if record == "train3" else 2160})
            if record in TESTS:
                for clock in ("sample_t","available_q"):
                    for readout in READOUTS:
                        row = {**identity, "record": record, "clock": clock, "readout": readout,
                               "eligible_events": EXPECTED_ELIGIBLE[record], "timely_events": 1}
                        for k in (1,3,5):
                            for prefix in ("joint", "joint_timely"):
                                row[f"{prefix}_hit_at_{k}"] = min(k, EXPECTED_ELIGIBLE[record])
                                row[f"{prefix}_recall_at_{k}"] = 1.0 if record == "test1" else 0.0
                        localization.append(row)
    _, pooled, _ = reference_report_tables(pd.DataFrame(report_rows))
    require(np.allclose(pooled.new_episodes_per_normal_hour, 2.5), "Normal rates must pool exposure before seeds")
    require(np.allclose(pooled.held_alarm_normal_fraction, .175), "Normal alarm time must weight actual seconds")
    _, loc, _ = localization_tables(pd.DataFrame(localization), "offline")
    require(np.allclose(loc.joint_recall_at_1, 4/13), "Localization recalls must weight 4/9 eligible events")
    report_localization=[]
    for row in report_rows:
        if row["record"] not in TESTS:
            continue
        for readout in READOUTS:
            current={**row,"readout":readout,"eligible_events":EXPECTED_ELIGIBLE[row["record"]]}
            for k in (1,3,5):
                for prefix in ("joint","joint_timely"):
                    current[f"{prefix}_hit_at_{k}"]=0
                    current[f"{prefix}_recall_at_{k}"]=0.
            report_localization.append(current)
    _, report_loc, _ = localization_tables(pd.DataFrame(report_localization),"report")
    require(len(report_loc)==108 and report_loc.eligible_events.eq(13).all(),"Report localization protocols or misses dropped")
    return {"status": "PASSED", "data_origin": "synthetic_fixture", "checks": ["complete_matrix_required", "paired_main_interaction", "paired_access_interaction", "negative_contrasts_retained", "record_equal_weight_before_seed_summary", "normal_burden_pooled_by_exposure", "all13_recall_weighted_by_eligible_events", "report_localization_all_protocols_and_zero_successes_retained"],
            "point_rows": len(points), "per_record_and_equal_record_AP_rows": len(ap)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evaluation", type=Path, action="append", default=[])
    parser.add_argument("--out", type=Path)
    parser.add_argument("--block", choices=("all", "main", "access"), default="all")
    parser.add_argument("--synthetic-replay", type=Path)
    parser.add_argument("--normal-diagnostics", type=Path)
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        print(json.dumps(self_test(), indent=2)); return
    require(args.out is not None, "--out is required")
    result = build(args.evaluation, args.out, args.block, args.synthetic_replay, args.normal_diagnostics)
    print(json.dumps({"status": result["status"], "tables": len(result["output_sha256"])}))


if __name__ == "__main__":
    main()
