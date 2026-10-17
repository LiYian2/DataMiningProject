"""Audit 35 documented paired signals using only normal HAI/HAIEnd records.

Numerical identity, affine compatibility, and documented meaning are separate
outputs. This script never certifies a physical correspondence from correlation.
"""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import platform
import resource
import shutil
import sys
import time
import traceback

import numpy as np
import pandas as pd


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
SOURCES = ("audit.py", "PROTOCOL.md", "manual_correspondences35.json")
FIT_END = 196608
VALIDATION = (198656, 231424)
CALIBRATION = (233472, 266240)
LAGS = tuple(range(-8, 9))
MARGIN = 8
NEAR_CONSTANT_RELATIVE_RANGE = 1e-12


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2,
                                     allow_nan=False) + "\n")


def write_csv(path, rows):
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with Path(path).open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def metadata():
    result = json.loads((HERE / "manual_correspondences35.json").read_text())
    entries = result["mappings"]
    assert len(entries) == 35
    assert [x["mapping_id"] for x in entries] == [f"M{i:02d}" for i in range(1, 36)]
    assert len({x["end"] for x in entries}) == 35
    assert sum(len(x["alternatives"]) for x in entries) == 1
    for row in entries:
        assert row["hai_documentation"]["meaning_zh"]
        assert row["end_documentation"]["meaning_zh"]
        assert row["source_url"] == result["manual_source"]["source_url"]
    conflict = [x for x in entries if x["document_conflict"]]
    assert len(conflict) == 1 and conflict[0]["end"] == "DM-TIT02"
    assert conflict[0]["alternatives"][0]["hai"] == "P1_TIT02"
    aliases = [x["allowed_alias"] for x in entries if x["allowed_alias"]]
    assert aliases == ["x1001_15_ASSIGN_OUT"]
    return result


def verify_freeze(path):
    frozen = json.loads(path.read_text())
    declared = frozen.get("sources", frozen)
    actual = {name: sha(HERE / name) for name in SOURCES}
    for name, digest in actual.items():
        expected = declared[name]
        if isinstance(expected, dict):
            expected = expected["sha256"]
        assert digest == expected, f"Source changed after freeze: {name}"
    return actual


def header(path, expected):
    with path.open(newline="") as stream:
        columns = next(csv.reader(stream))
    assert columns[0].lower() == "timestamp", path
    assert len(columns) == expected + 1 and len(set(columns)) == len(columns), path
    return columns


def read_selected(path, columns, requested):
    names = [name for name in columns[1:] if name in requested]
    frame = pd.read_csv(path, usecols=[columns[0], *names],
                        dtype={name: np.float64 for name in names})
    stamp = pd.DatetimeIndex(pd.to_datetime(frame.pop(columns[0]), errors="raise"))
    assert stamp.is_unique and stamp.is_monotonic_increasing
    assert (np.diff(stamp.asi8) == 1_000_000_000).all(), path
    assert np.isfinite(frame.to_numpy()).all(), path
    frame.index = stamp
    return frame


def pair_frames(hai, end, record):
    common = hai.index.intersection(end.index, sort=False)
    assert len(common) > 2 * MARGIN
    assert (np.diff(common.asi8) == 1_000_000_000).all()
    excluded = {}
    for name, frame in (("hai", hai), ("end", end)):
        missing = frame.index.difference(common)
        assert ((missing < common[0]) | (missing > common[-1])).all(), (
            record, name, "Only boundary timestamp mismatch is allowed")
        excluded[name] = [str(x) for x in missing]
    prefix = min(CALIBRATION[1], len(common))
    assert common[:prefix].equals(hai.index[:prefix]), "Existing HAI prefix changed"
    info = dict(record=record, hai_rows=len(hai), end_rows=len(end),
                paired_rows=len(common), first=str(common[0]), last=str(common[-1]),
                excluded_boundary_timestamps=excluded,
                original_hai_prefix_preserved=True)
    return hai.loc[common], end.loc[common], info


def candidates(meta, hai_names, end_names):
    output = []
    for row in meta["mappings"]:
        variants = [("table", row["manual_hai"], row["hai_documentation"])]
        variants += [("description_alternative", item["hai"], item["hai_documentation"])
                     for item in row["alternatives"]]
        for basis, requested, hai_doc in variants:
            resolved = requested if requested in hai_names else None
            status = "exact_column" if resolved else "missing_hai_column"
            if resolved is None and basis == "table" and row["allowed_alias"] in hai_names:
                resolved = row["allowed_alias"]
                status = "unverified_alias_hypothesis"
            missing_end = row["end"] not in end_names
            item = dict(candidate_id=f'{row["mapping_id"]}:{basis}',
                        mapping_id=row["mapping_id"], candidate_basis=basis,
                        manual_hai=row["manual_hai"], requested_hai=requested,
                        resolved_hai=resolved, end=row["end"], resolution_status=status,
                        missing_end_column=missing_end,
                        document_conflict=row["document_conflict"],
                        hai_documentation=hai_doc, end_documentation=row["end_documentation"],
                        source_url=row["source_url"], notes_zh=row["notes_zh"],
                        semantic_identity_certified=False)
            output.append(item)
    assert len(output) == 36
    return output


def near_constant(values):
    scale = max(1., float(np.abs(values).max()))
    return bool(np.ptp(values) <= NEAR_CONSTANT_RELATIVE_RANGE * scale)


def aligned_segment(y, x, start, stop, lag):
    """Positive lag compares End(t-lag) with HAI(t); never crosses a role boundary."""
    assert lag in LAGS and 0 <= start < stop <= len(y) == len(x)
    assert stop - start > 2 * MARGIN
    yy = y[start + MARGIN:stop - MARGIN]
    xx = x[start + MARGIN - lag:stop - MARGIN - lag]
    assert len(yy) == len(xx) == stop - start - 2 * MARGIN
    return yy, xx


def affine_fit(chunks):
    y = np.concatenate([item[0] for item in chunks])
    x = np.concatenate([item[1] for item in chunks])
    const_y, const_x = near_constant(y), near_constant(x)
    base = dict(fit_points=len(y), fit_hai_std=float(y.std()),
                fit_end_std=float(x.std()), fit_hai_near_constant=const_y,
                fit_end_near_constant=const_x,
                fit_hai_exact_constant=bool(np.ptp(y) == 0),
                fit_end_exact_constant=bool(np.ptp(x) == 0))
    if const_y or const_x:
        return base | dict(affine_identifiable=False, slope=None, intercept=None,
                           fit_affine_rmse=None)
    centered_x, centered_y = x - x.mean(), y - y.mean()
    slope = float(np.dot(centered_x, centered_y) / np.dot(centered_x, centered_x))
    intercept = float(y.mean() - slope * x.mean())
    rmse = float(np.sqrt(np.mean(np.square(y - slope * x - intercept))))
    assert np.isfinite([slope, intercept, rmse]).all()
    return base | dict(affine_identifiable=True, slope=slope, intercept=intercept,
                       fit_affine_rmse=rmse)


def choose_lag(sweep):
    valid = [row for row in sweep if row["affine_identifiable"]]
    if not valid:
        return None, "unidentifiable_constant_or_near_constant", 0
    minimum = min(row["fit_affine_rmse"] for row in valid)
    tolerance = 1e-12 * max(1., minimum)
    tied = [row for row in valid if row["fit_affine_rmse"] <= minimum + tolerance]
    chosen = min(tied, key=lambda row: (abs(row["lag_seconds"]), row["lag_seconds"]))
    status = ("multiple_fit_minima_not_identified" if len(tied) > 1 else
              "unique_empirical_fit_minimum_not_physical_delay")
    return chosen, status, len(tied)


def descriptive(y, x, doc_y, doc_x):
    difference = y - x
    result = dict(points=len(y), identity_rmse=float(np.sqrt(np.mean(difference ** 2))),
                  identity_mae=float(np.abs(difference).mean()),
                  identity_max_absolute_error=float(np.abs(difference).max()),
                  identity_mean_hai_minus_end=float(difference.mean()),
                  exact_equal_fraction=float((y == x).mean()))
    for prefix, values, doc in (("hai", y, doc_y), ("end", x, doc_x)):
        result.update({f"{prefix}_minimum": float(values.min()),
                       f"{prefix}_maximum": float(values.max()),
                       f"{prefix}_mean": float(values.mean()),
                       f"{prefix}_std": float(values.std()),
                       f"{prefix}_exact_constant": bool(np.ptp(values) == 0),
                       f"{prefix}_near_constant": near_constant(values)})
        low, high = doc["minimum"], doc["maximum"]
        result[f"{prefix}_outside_documented_range_fraction"] = (
            float(((values < low) | (values > high)).mean())
            if low is not None and high is not None else None)
    if near_constant(y) or near_constant(x):
        result["correlation"] = None
    else:
        yc, xc = y - y.mean(), x - x.mean()
        result["correlation"] = float(np.clip(
            np.dot(yc, xc) / np.sqrt(np.dot(yc, yc) * np.dot(xc, xc)), -1., 1.))
    return result


def affine_error(y, x, fitted):
    if fitted is None or not fitted["affine_identifiable"]:
        return dict(rmse=None, rmse_over_fit_hai_std=None, mean_residual=None,
                    max_absolute_error=None)
    error = y - fitted["slope"] * x - fitted["intercept"]
    rmse = float(np.sqrt(np.square(error).mean()))
    return dict(rmse=rmse, rmse_over_fit_hai_std=rmse / fitted["fit_hai_std"],
                mean_residual=float(error.mean()), max_absolute_error=float(np.abs(error).max()))


def periods(paired):
    for record in (1, 2, 3):
        yield f"train{record}_all", record, 0, len(paired[record][0]), record in (1, 2)
    for record in (1, 2):
        yield f"fit{record}", record, 0, FIT_END, True
        yield f"validation{record}", record, *VALIDATION, False
        yield f"calibration{record}", record, *CALIBRATION, False


def flat_candidate(item):
    result = {key: value for key, value in item.items()
              if key not in ("hai_documentation", "end_documentation", "notes_zh")}
    result["notes_zh"] = " ".join(item["notes_zh"])
    for name in ("hai", "end"):
        result.update({f"{name}_documented_{key}": value
                       for key, value in item[f"{name}_documentation"].items()})
    return result


def audit_candidate(item, paired):
    ident = {key: item[key] for key in ("candidate_id", "mapping_id", "candidate_basis",
                                      "resolved_hai", "end")}
    if item["resolved_hai"] is None or item["missing_end_column"]:
        return [], [], ident | dict(numerical_status="unresolved_columns",
                                    selected_lag_seconds=None, semantic_identity_certified=False)
    arrays = {record: (hai[item["resolved_hai"]].to_numpy(), end[item["end"]].to_numpy())
              for record, (hai, end) in paired.items()}
    sweep = []
    for lag in LAGS:
        chunks = [aligned_segment(*arrays[r], 0, FIT_END, lag) for r in (1, 2)]
        sweep.append(ident | dict(lag_seconds=lag) | affine_fit(chunks))
    fitted_zero = sweep[LAGS.index(0)]
    selected, lag_status, tie_count = choose_lag(sweep)
    lag = selected["lag_seconds"] if selected else None
    output = []
    for name, record, start, stop, includes_fit in periods(paired):
        y, x = arrays[record]
        yy, xx = aligned_segment(y, x, start, stop, 0)
        line = ident | dict(period=name, record=record, segment_start=start, segment_stop=stop,
                            segment_points=stop-start, compared_points=len(yy),
                            contains_fit_points=includes_fit, margin_each_end=MARGIN,
                            selected_lag_seconds=lag, selected_lag_status=lag_status,
                            selected_lag_fit_ties=tie_count)
        stats = descriptive(yy, xx, item["hai_documentation"], item["end_documentation"])
        line.update({f"zero_lag_{key}": value for key, value in stats.items()})
        line.update({f"zero_lag_affine_{key}": value
                     for key, value in affine_error(yy, xx, fitted_zero).items()})
        line["zero_lag_fit_slope"] = fitted_zero["slope"]
        line["zero_lag_fit_intercept"] = fitted_zero["intercept"]
        if selected is not None:
            yy, xx = aligned_segment(y, x, start, stop, lag)
            selected_stats = descriptive(yy, xx, item["hai_documentation"], item["end_documentation"])
            line.update({f"selected_lag_{key}": selected_stats[key]
                         for key in ("identity_rmse", "identity_max_absolute_error",
                                     "exact_equal_fraction", "correlation")})
            line.update({f"selected_lag_affine_{key}": value
                         for key, value in affine_error(yy, xx, selected).items()})
            line["selected_lag_fit_slope"] = selected["slope"]
            line["selected_lag_fit_intercept"] = selected["intercept"]
        output.append(line)
    if not fitted_zero["affine_identifiable"]:
        numerical = "fit_constant_or_near_constant_not_identifiable"
    elif all(row["zero_lag_exact_equal_fraction"] == 1. for row in output):
        numerical = "empirical_value_identity_on_audited_normal_rows_only"
    else:
        numerical = "nonidentical_values_descriptive_affine_comparison_only"
    summary = ident | dict(numerical_status=numerical, selected_lag_seconds=lag,
                           selected_lag_status=lag_status, selected_lag_fit_ties=tie_count,
                           fit_affine_identifiable=fitted_zero["affine_identifiable"],
                           semantic_identity_certified=False)
    for record in (1, 2, 3):
        line = next(row for row in output if row["period"] == f"train{record}_all")
        for key in ("identity_rmse", "identity_max_absolute_error", "exact_equal_fraction",
                    "hai_minimum", "hai_maximum", "end_minimum", "end_maximum",
                    "hai_outside_documented_range_fraction", "end_outside_documented_range_fraction"):
            summary[f"train{record}_{key}"] = line[f"zero_lag_{key}"]
    return sweep, output, summary


def report(out, meta, resolved, summaries):
    lookup = {row["candidate_id"]: row for row in summaries}
    text = ["# 35 项文档对应：正常数据语义审计", "",
            "全部结果只描述 normal train1/2/3。物理语义、同名列、数值相同和 affine 可拟合分别记录。",
            "没有自动认证任何物理 identity；常量不提供 affine/lag 识别，范围冲突不推断编码原因。", "",
            "正 lag 表示 End(t−lag) 对 HAI(t)。lag/affine 只在 train1/2 各前196608点拟合；",
            "统一去掉每段两端8点，拟合共393184对。全记录报告包含拟合点，不能当作独立测试。", "",
            "| 项 | End | 手册 HAI → 当前候选 | 文档/列状态 | 数值状态 | lag秒 | identity RMSE train1/2/3 |",
            "|---|---|---|---|---|---:|---|"]
    for item in resolved:
        if item["candidate_basis"] != "table":
            continue
        row = lookup[item["candidate_id"]]
        errors = [row.get(f"train{r}_identity_rmse") for r in (1, 2, 3)]
        values = "/".join("NA" if value is None else f"{value:.6g}" for value in errors)
        status = item["resolution_status"] + (";文档描述冲突" if item["document_conflict"] else "")
        text.append(f'| {item["mapping_id"]} | {item["end"]} | {item["manual_hai"]} → '
                    f'{item["resolved_hai"] or "缺失"} | {status} | {row["numerical_status"]} | '
                    f'{row["selected_lag_seconds"] if row["selected_lag_seconds"] is not None else "NA"} | {values} |')
    text += ["", "## 固定的描述冲突替代", "",
             "DM-TIT02 原表指向 P1_TIT03，描述却对应加热水箱。唯一附加候选是手册中描述为加热水箱的 P1_TIT02。",
             "数值结果保留在 candidate_summary.csv；不据此静默改写原表或其他实验的输入映射。", "",
             "## 审计入口与限制", "",
             "manual_semantics.csv 是35项原承诺清单；resolved_candidates.csv 含36个预定候选及单位、范围、中文释义、页/行和来源URL。",
             "fit_lag_sweep.csv 保存全部−8…8秒的拟合曲线；pair_period_metrics.csv 保存固定模型在全记录和各角色段的结果。",
             "raw_inputs.json 保留六文件SHA256和列清单；manifest.json 保留metadata/source/freeze哈希与运行版本。", "",
             "近常量准则为range ≤ 1e−12×max(1,max|value|)。affine好拟合不保证同一物理量，零lag同值也不排除衍生拷贝。",
             "lag最小值可受强自相关影响，不是传感器或执行器物理延迟估计。所有normal记录均为已知开发数据；没有新留出集结论。",
             "P1_B2016 若由x1001_15_ASSIGN_OUT代替，始终标为未认证别名；对其原手册量纲/范围的比较仅作参考。",
             "对524320等超出手册范围的值只报告不一致，不猜测编码、告警位或通信状态。", ""]
    (out / "RESULTS.md").write_text("\n".join(text))


def self_check():
    meta = metadata()
    hai_names = {row["manual_hai"] for row in meta["mappings"]}
    hai_names.remove("P1_B2016")
    hai_names.update(("x1001_15_ASSIGN_OUT", "P1_TIT02"))
    resolved = candidates(meta, hai_names, {row["end"] for row in meta["mappings"]})
    assert len(resolved) == 36
    assert resolved[0]["resolution_status"] == "unverified_alias_hypothesis"
    assert not any(row["semantic_identity_certified"] for row in resolved)
    y, x = np.zeros(40), np.full(40, 524320.)
    assert not affine_fit([(y, x)])["affine_identifiable"]
    doc = dict(minimum=0, maximum=1)
    assert descriptive(y, x, doc, doc)["identity_rmse"] == 524320.
    rng = np.random.default_rng(2021)
    chunks = []
    for _ in range(2):
        xx = rng.normal(size=128)
        yy = np.zeros(128)
        yy[2:] = 3 * xx[:-2] + 4
        chunks.append((yy, xx))
    sweep = [dict(lag_seconds=lag) | affine_fit(
        [aligned_segment(y, x, 0, 128, lag) for y, x in chunks]) for lag in LAGS]
    chosen, _, _ = choose_lag(sweep)
    assert chosen["lag_seconds"] == 2 and chosen["fit_affine_rmse"] < 1e-12
    assert all(row["fit_points"] == 224 for row in sweep)
    constant_sweep = [dict(lag_seconds=lag) | affine_fit([(np.zeros(30), np.ones(30))])
                      for lag in LAGS]
    assert choose_lag(constant_sweep)[0] is None
    print("PASS: metadata, constant non-identifiability, signed lag and fixed support.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, default=ROOT / "dataset")
    parser.add_argument("--output", type=Path, default=ROOT / "results/completion/semantics-v1")
    parser.add_argument("--freeze", type=Path, default=HERE / "FREEZE.json")
    parser.add_argument("--self-check", action="store_true")
    args = parser.parse_args()
    if args.self_check:
        self_check()
        return
    meta = metadata()
    sources = verify_freeze(args.freeze)
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    start, cpu_start = time.perf_counter(), time.process_time()
    write_json(out / "status.json", dict(status="RUNNING"))
    try:
        for name in SOURCES:
            shutil.copy2(HERE / name, out / name)
        shutil.copy2(args.freeze, out / "FREEZE.json")
        paths = {(r, v): args.dataset_root / (
            f"hai-23.05/hai-train{r}.csv" if v == "hai" else
            f"haiend-23.05/end-train{r}.csv") for r in (1, 2, 3) for v in ("hai", "end")}
        headers, raw = {}, []
        for (record, view), path in paths.items():
            headers[record, view] = header(path, 86 if view == "hai" else 225)
            raw.append(dict(record=record, view=view, path=str(path.resolve()),
                            bytes=path.stat().st_size, sha256=sha(path),
                            columns=headers[record, view]))
        for view in ("hai", "end"):
            assert headers[1, view] == headers[2, view] == headers[3, view]
        write_json(out / "raw_inputs.json", raw)
        resolved = candidates(meta, headers[1, "hai"], headers[1, "end"])
        write_csv(out / "resolved_candidates.csv", [flat_candidate(item) for item in resolved])
        write_csv(out / "manual_semantics.csv", [flat_candidate(item) for item in resolved
                                                if item["candidate_basis"] == "table"])
        wanted_hai = {item["resolved_hai"] for item in resolved if item["resolved_hai"]}
        wanted_end = {item["end"] for item in resolved if not item["missing_end_column"]}
        paired, alignment = {}, []
        for record in (1, 2, 3):
            hai = read_selected(paths[record, "hai"], headers[record, "hai"], wanted_hai)
            end = read_selected(paths[record, "end"], headers[record, "end"], wanted_end)
            hai, end, info = pair_frames(hai, end, record)
            if record in (1, 2):
                assert len(hai) >= CALIBRATION[1]
            paired[record] = (hai, end)
            alignment.append(info)
        write_json(out / "alignment.json", alignment)
        lag_rows, metrics, summaries = [], [], []
        for item in resolved:
            lag, metric, summary = audit_candidate(item, paired)
            lag_rows.extend(lag)
            metrics.extend(metric)
            summaries.append(summary)
            print(item["candidate_id"], summary["numerical_status"], flush=True)
        write_csv(out / "fit_lag_sweep.csv", lag_rows)
        write_csv(out / "pair_period_metrics.csv", metrics)
        write_csv(out / "candidate_summary.csv", summaries)
        report(out, meta, resolved, summaries)
        write_json(out / "manifest.json", dict(
            metadata_sha256=sha(HERE / "manual_correspondences35.json"),
            source_sha256=sources, freeze_sha256=sha(args.freeze),
            raw_inputs_sha256=sha(out / "raw_inputs.json"),
            raw_six_file_hashes={f'train{x["record"]}/{x["view"]}': x["sha256"] for x in raw},
            manual_source=meta["manual_source"], original_mapping_count=35,
            candidate_count=36, missing_candidates=sum(
                item["resolved_hai"] is None or item["missing_end_column"] for item in resolved),
            fit_records=[1, 2], fit_interval=[0, FIT_END], lags_seconds=list(LAGS),
            comparison_margin=MARGIN, near_constant_relative_range=NEAR_CONSTANT_RELATIVE_RANGE,
            normal_records=[1, 2, 3], attack_data_used=False, train4_used=False,
            automatic_semantic_certifications=0, detector_model_fits=0,
            identifiable_descriptive_affine_fits=sum(row["affine_identifiable"] for row in lag_rows),
            calibration_or_label_tuning=False, python=sys.version, platform=platform.platform(),
            numpy=np.__version__, pandas=pd.__version__,
            elapsed_seconds=time.perf_counter()-start, cpu_seconds=time.process_time()-cpu_start,
            max_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            thread_environment={k: os.environ.get(k) for k in (
                "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")}))
        write_json(out / "status.json", dict(status="COMPLETED"))
    except Exception:
        write_json(out / "status.json", dict(status="FAILED", traceback=traceback.format_exc()))
        raise


if __name__ == "__main__":
    main()
