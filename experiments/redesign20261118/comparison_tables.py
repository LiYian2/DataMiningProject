"""Authenticated method comparisons, terminal sensitivity and pooled-point appendix.

Primary AP first averages the two records within each seed. Pooled-point AP is
computed from concatenated saved scores, never from a weighted mean of APs.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd

from . import inference_control as control
from .evaluate import average_precision
from .results_summary import verify_evaluations, validate_point_matrix

SEEDS = {2021, 3021, 4021}
TESTS = ("test1", "test2")
RECORDS = ("train3", "train4", *TESTS)
IDENTITY = ("id", "family", "input", "mask", "access", "seed")
BASELINE_IDENTITY = ("id", "kind", "input", "seed")
POINT_METRICS = ("ap", "f1", "precision", "recall", "normal_fpr", "detected", "timely")
REPORT_METRICS = ("timely_events", "clock_possible_events", "positive_report_fraction",
                  "complete_positive_fraction", "new_episodes_during_normal",
                  "new_episodes_per_normal_hour", "wholly_false_episodes",
                  "wholly_false_episodes_per_normal_hour", "held_alarm_normal_fraction")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def validate_matrix(rows, expected, keys, label):
    """Missing whole groups must fail, even when every surviving seed is present."""
    frame, wanted = pd.DataFrame(rows), pd.DataFrame(expected)
    require(set(keys) <= set(frame), f"{label} missing identity columns")
    def identities(table):
        return [tuple(None if pd.isna(value) else value for value in row)
                for row in table[list(keys)].itertuples(index=False, name=None)]
    actual, target = identities(frame), identities(wanted)
    require(len(actual) == len(target) and set(actual) == set(target), f"Incomplete or unexpected {label}")


def paired(best, terminal, keys, metrics):
    require(not best.duplicated(keys).any() and not terminal.duplicated(keys).any(), "Duplicate paired keys")
    joined = best.merge(terminal, on=keys, suffixes=("_best", "_terminal"), how="outer", indicator=True)
    require(joined._merge.eq("both").all(), "Best/terminal populations differ")
    output = []
    for metric in metrics:
        require(metric in best and metric in terminal, f"Missing paired metric: {metric}")
        values = joined[keys].copy()
        values["metric"] = metric
        values["best"] = joined[f"{metric}_best"]
        values["terminal"] = joined[f"{metric}_terminal"]
        values["terminal_minus_best"] = values.terminal - values.best
        output.append(values)
    return pd.concat(output, ignore_index=True)


def summarize_methods(rows):
    frame = rows.copy()
    attack = frame[frame.record.isin(TESTS)]
    for identity, group in attack.groupby(["method", "input", "seed"], dropna=False):
        require(len(group) == 2 and set(group.record) == set(TESTS), f"Both attack records required: {identity}")
    equal = attack.groupby(["method", "input", "seed"], dropna=False, as_index=False).ap.mean()
    equal["record"] = "equal_record_mean"
    ap = pd.concat([attack[["method", "input", "seed", "record", "ap"]], equal], ignore_index=True)
    summary = []
    for (method, view, record), group in ap.groupby(["method", "input", "record"], dropna=False):
        deterministic = method in ("pca", "loo")
        require(set(group.seed) == ({0} if deterministic else SEEDS), f"Incomplete seeds: {method}/{view}/{record}")
        require(len(group) == (1 if deterministic else 3), "Duplicate seed estimates")
        values = group.ap.to_numpy(float)
        require(np.isfinite(values).all(), "Missing AP")
        summary.append(dict(method=method, input=view, record=record, replicates=len(values),
                            ap_mean=float(values.mean()), ap_sample_sd=None if deterministic else float(values.std(ddof=1)),
                            uncertainty="deterministic single fit" if deterministic else "training/algorithm seed variability"))
    return ap, pd.DataFrame(summary)


def seed_summary(frame, keys, metrics, deterministic=False):
    output = []
    for identity, group in frame.groupby(keys, dropna=False, sort=True):
        identity = identity if isinstance(identity, tuple) else (identity,)
        single = deterministic and group.method.iloc[0] in ("pca", "loo")
        require(set(group.seed) == ({0} if single else SEEDS) and len(group) == (1 if single else 3),
                f"Incomplete paired replicate group: {identity}")
        for metric in metrics:
            values = group[metric].to_numpy(float)
            if np.isnan(values).all() and metric == "ap" and str(group.record.iloc[0]).startswith("train"):
                continue  # AP is undefined on a completely normal record.
            require(np.isfinite(values).all(), f"Missing replicate metric: {identity}/{metric}")
            output.append({**dict(zip(keys, identity)), "quantity": metric, "replicates": len(values),
                           "mean": float(values.mean()), "sample_sd": None if single else float(values.std(ddof=1)),
                           "minimum": float(values.min()), "maximum": float(values.max())})
    return pd.DataFrame(output)


def run(args):
    package, out = Path(args.package_dir).resolve(), Path(args.out).resolve()
    receipt_path = package / "package_receipt.json"
    receipt = control.read(receipt_path)
    require(receipt.get("status") == "COMPLETED", "Inference package is not complete")
    authenticated = {}
    for row in receipt["artifacts"]:
        path = Path(row["path"])
        path = str((path if path.is_absolute() else control.ROOT / path).resolve())
        require(path not in authenticated, f"Duplicate package artifact: {path}")
        authenticated[path] = row["sha256"]
    require(bool(authenticated), "Completed package has no authenticated artifacts")
    control.check_hashes(authenticated)
    authenticated[str(receipt_path)] = control.sha(receipt_path)
    def checked(path):
        path = Path(path).resolve()
        require(str(path) in authenticated, f"Artifact absent from completed package: {path}")
        require(control.sha(path) == authenticated[str(path)], f"Artifact changed: {path}")
        return path
    frozen = control.read(checked(package / "checkpoint_freeze.json"))
    require(frozen["block"] == "all", "Comparison table requires the complete30-fit package")
    cells = control.matrix()
    validate_matrix(frozen["fits"], cells, IDENTITY, "Frozen fits")
    root = Path(frozen["data_dir"])
    manifest = control.read(checked(root / "manifest.json"))
    data_sha = control.sha(root / "manifest.json")
    require(frozen["common"]["data_manifest_sha256"] == data_sha, "Frozen data identity differs")
    length = frozen["common"]["length"]
    labels = {}
    for record in TESTS:
        path = checked(root / record / "labels.npy")
        require(control.sha(path) == manifest["array_sha256"][f"{record}/labels.npy"], "Prepared labels changed")
        values = np.load(path, allow_pickle=False)
        require(values.ndim == 1 and np.isin(values, (0, 1)).all(), "Prepared labels must be a binary vector")
        labels[record] = values.astype(bool)
    tables, catalogs = {}, {}
    for choice in ("best", "terminal"):
        catalog_path = checked(package / f"catalog-{choice}.json")
        catalog = control.read(catalog_path)
        require(catalog["checkpoint_choice"] == choice and catalog["length"] == length, "Catalog choice/length differs")
        validate_matrix(catalog["candidates"], cells, IDENTITY, f"{choice} catalog")
        require(all(row["checkpoint_choice"] == choice for row in catalog["candidates"]), "Catalog candidate choice differs")
        catalogs[choice] = catalog
        calibration = checked(package / f"calibration-{choice}.json")
        barrier = checked(package / f"evaluation-freeze-{choice}.json")
        evaluation = package / f"evaluation-{choice}"
        native = control.read(checked(evaluation / "evaluation_receipt.json"))
        expected = dict(data_manifest_sha256=data_sha, catalog_sha256=control.sha(catalog_path),
                        calibration_sha256=control.sha(calibration), freeze_sha256=control.sha(barrier))
        require(all(native.get(key) == value for key, value in expected.items()), f"Evaluation identity differs: {choice}")
        require(set(control.TABLES) <= set(native["table_sha256"]), "Evaluation tables incomplete")
        for name in native["table_sha256"]:
            require(Path(name).name == name, "Invalid evaluation table name")
            checked(evaluation / f"{name}.csv")
        values, _, _ = verify_evaluations([evaluation])
        validate_point_matrix(values["point_metrics"])
        validate_matrix(values["point_metrics"], [dict(cell, record=record) for cell in cells for record in RECORDS],
                        (*IDENTITY, "record"), f"{choice} point metrics")
        operations = [("point_q99", None), *[("report", q) for q in (.9, .95, .975, .99, .995)]]
        expected_reports = [dict(cell, record=record, cadence=cadence, threshold_kind=kind, quantile=q)
                            for cell in cells for record in RECORDS for cadence in sorted({128, length}) for kind, q in operations]
        validate_matrix(values["report_metrics"], expected_reports,
                        (*IDENTITY, "record", "cadence", "threshold_kind", "quantile"), f"{choice} report metrics")
        validate_matrix(values["paired_contrasts"], [dict(family=family, seed=seed, record=record)
                        for family in ("main", "access") for seed in SEEDS for record in (*TESTS, "equal_record_mean")],
                        ("family", "seed", "record"), f"{choice} paired contrasts")
        tables[choice] = values
    baseline = Path(frozen["baseline_dir"])
    baseline_fit = control.read(checked(baseline / "baseline_fit_manifest.json"))
    expected_baselines = [dict(id=f"{kind}-{view}-{seed}", kind=kind, input=view, seed=seed)
                         for view in ("B", "controller", "copy")
                         for kind, seed in [("pca", 0), *[("iforest", seed) for seed in sorted(SEEDS)]]]
    expected_baselines.append(dict(id="loo-B-0", kind="loo", input="B", seed=0))
    validate_matrix(baseline_fit["candidates"], expected_baselines, BASELINE_IDENTITY, "baseline fits")
    require(baseline_fit["data_manifest_sha256"] == data_sha and baseline_fit["length"] == length
            and baseline_fit["attack_performance_read"] is False, "Baseline normal fit identity differs")
    baseline_predictions = checked(baseline / "baseline_prediction_manifest.json")
    baseline_receipt = control.read(checked(package / "evaluation-baselines/receipt.json"))
    require(baseline_receipt["complete_before_label_load"] is True and baseline_receipt["expected_events"] == 52
            and baseline_receipt["prediction_manifest_sha256"] == control.sha(baseline_predictions), "Baseline evaluation identity differs")
    baseline_metrics = pd.read_csv(checked(package / "evaluation-baselines/baseline_metrics.csv"))
    validate_matrix(baseline_metrics, [dict(cell, record=record) for cell in expected_baselines for record in RECORDS],
                    (*BASELINE_IDENTITY, "record"), "baseline point metrics")
    baseline_metrics["method"] = baseline_metrics["kind"]
    baseline_metrics["timely"] = baseline_metrics["detected"]  # Native point availability equals observation time.
    neural = tables["best"]["point_metrics"].copy()
    neural["method"] = neural.apply(lambda r: f"catch/{r.family}/{r['mask']}/{r.access}", axis=1)
    methods = pd.concat([neural, baseline_metrics], ignore_index=True)
    ap_rows, ap_summary = summarize_methods(methods)
    method_summary = seed_summary(methods, ["method", "input", "record"], POINT_METRICS, deterministic=True)
    point_pairs = paired(tables["best"]["point_metrics"], tables["terminal"]["point_metrics"],
                         ["id", "family", "input", "mask", "access", "seed", "record"], POINT_METRICS)
    equal_pairs = point_pairs[(point_pairs.metric == "ap") & point_pairs.record.isin(TESTS)].groupby(
        ["id", "family", "input", "mask", "access", "seed", "metric"], dropna=False, as_index=False)[
        ["best", "terminal", "terminal_minus_best"]].mean()
    equal_pairs["record"] = "equal_record_mean"
    point_pairs = pd.concat([point_pairs, equal_pairs], ignore_index=True)
    report_pairs = paired(tables["best"]["report_metrics"], tables["terminal"]["report_metrics"],
                          ["id", "family", "input", "mask", "access", "seed", "record", "cadence", "threshold_kind", "quantile"],
                          REPORT_METRICS)
    contrast_pairs = paired(tables["best"]["paired_contrasts"], tables["terminal"]["paired_contrasts"],
                            ["family", "seed", "record"],
                            [c for c in tables["best"]["paired_contrasts"] if c not in ("family", "seed", "record")])
    pair_summary = seed_summary(point_pairs[~((point_pairs.metric == "ap") & point_pairs.record.str.startswith("train"))],
                               ["family", "input", "mask", "access", "record", "metric"], ["terminal_minus_best"])
    normal, pooled = [], []
    for fit in frozen["fits"]:
        folder = Path(fit["fit_dir"])
        info = control.read(checked(folder / "fit.json"))
        history = control.read(checked(folder / "history.json"))
        for choice in ("best", "terminal"):
            update = fit["checkpoints"][choice]["update"]
            row, = [row for row in history if row["update"] == update]
            normal.append(dict(id=fit["id"], family=fit["family"], input=fit["input"], mask=fit["mask"],
                access=fit["access"], seed=fit["seed"], checkpoint_choice=choice, update=update,
                validation_mse_equal_run=row["validation_mse"],
                validation_mse_train1=row["validation_by_record"]["train1"],
                validation_mse_train2=row["validation_by_record"]["train2"], parameters=info["parameters"],
                fit_seconds=info["elapsed_seconds"], training_peak_gpu_bytes=info["peak_gpu_bytes"]))
    supports = {}
    def scores_and_truth(path, neural, candidate, record, metrics):
        with np.load(checked(path), allow_pickle=False) as values:
            index = values["row_index"]
            require(index.ndim == 1 and np.issubdtype(index.dtype, np.integer) and len(index) > 0
                    and index[0] >= 0 and index[-1] < len(labels[record]) and np.all(np.diff(index) > 0),
                    f"Invalid saved-score row indices: {candidate['id']}/{record}")
            if neural:
                energy = values["energy"]
                require(energy.shape == (len(index), 15) and np.isfinite(energy).all(), "Invalid saved target energies")
                score = energy.mean(axis=1, dtype=np.float64)
            else:
                score = np.asarray(values["score"], dtype=np.float64)
            require(score.shape == index.shape and np.isfinite(score).all(), "Invalid saved point scores")
        if record in supports:
            require(np.array_equal(index, supports[record]), f"Paired offline point support differs: {candidate['id']}/{record}")
        else:
            supports[record] = index.copy()
        truth = labels[record][index]
        row, = metrics[(metrics.id == candidate["id"]) & (metrics.record == record)].to_dict("records")
        require(row["points"] == len(index) and row["positive_points"] == int(truth.sum()), "Saved-score population differs from metric table")
        require(np.isclose(row["ap"], average_precision(truth, score), rtol=0, atol=1e-12),
                f"Saved-score AP differs from metric table: {candidate['id']}/{record}")
        return score, truth
    for choice in ("best", "terminal"):
        catalog = catalogs[choice]
        for candidate in catalog["candidates"]:
            scores, truth, identities = [], [], []
            for record in TESTS:
                path = Path(candidate["prediction_dir"]) / f"{record}_evaluation_offline.npz"
                score, y = scores_and_truth(path, True, candidate, record, tables[choice]["point_metrics"])
                scores.append(score); truth.append(y)
                identities.append(dict(record=record, points=len(y), positive_points=int(y.sum())))
            y, score = np.concatenate(truth), np.concatenate(scores)
            pooled.append({key: candidate[key] for key in ("id", "family", "input", "mask", "access", "seed")} |
                          dict(checkpoint_choice=choice, points=len(y), positive_points=int(y.sum()),
                               prevalence=float(y.mean()), pooled_ap=average_precision(y, score), support=json.dumps(identities)))
    for candidate in baseline_fit["candidates"]:
        scores, truth = [], []
        for record in TESTS:
            score, y = scores_and_truth(baseline / candidate["id"] / f"{record}_evaluation_offline.npz",
                                        False, candidate, record, baseline_metrics)
            scores.append(score); truth.append(y)
        y, score = np.concatenate(truth), np.concatenate(scores)
        pooled.append(dict(id=candidate["id"], family="baseline", input=candidate["input"], kind=candidate["kind"],
                           seed=candidate["seed"], checkpoint_choice="native", points=len(y), positive_points=int(y.sum()),
                           prevalence=float(y.mean()), pooled_ap=average_precision(y, score)))
    pooled_frame = pd.DataFrame(pooled)
    pooled_frame["method"] = pooled_frame.apply(lambda r: r.kind if r.family == "baseline" else
                                                f"catch/{r.family}/{r['mask']}/{r.access}", axis=1)
    pooled_frame["record"] = pooled_frame.checkpoint_choice + "/pooled_test_points"
    pooled_frame["ap"] = pooled_frame.pooled_ap
    pooled_summary = seed_summary(pooled_frame, ["method", "input", "record"], ["ap"], deterministic=True)
    out.mkdir(parents=True, exist_ok=False)
    outputs = dict(methods_per_record=methods, methods_ap_per_seed=ap_rows, methods_ap_summary=ap_summary,
                   methods_metrics_summary=method_summary, best_terminal_point_summary=pair_summary,
                   best_terminal_point_pairs=point_pairs, best_terminal_report_pairs=report_pairs,
                   best_terminal_contrast_pairs=contrast_pairs, checkpoint_normal_validation=pd.DataFrame(normal),
                   pooled_point_ap_appendix=pd.DataFrame(pooled), pooled_point_ap_summary=pooled_summary)
    for name, frame in outputs.items():
        frame.to_csv(out / f"{name}.csv", index=False)
    (out / "README.md").write_text(
        "# Supplementary method and checkpoint tables\n\n"
        "Primary AP averages the two attack records within each seed, then reports the three-seed mean and sample SD. "
        "PCA and LOO have one deterministic fit and no fabricated seed SD. Pooled-point AP is an appendix computed "
        "from concatenated authenticated scores and labels; it weights records by their actual point support.\n\n"
        "The complete per-record table retains prevalence, support, threshold, F1 and normal FPR. "
        "Baseline point scores use contemporary observations; CATCH offline points become available at their window end. "
        "Actual CATCH reporting clocks and burdens remain in the primary reporting tables. "
        "Terminal minus selected-best is a predeclared sensitivity, never a replacement chosen from attack results. "
        "Normal MSE is the full fixed eight-draw validation loss, separate from independent calibration and test metrics.\n")
    control.write(out / "receipt.json", dict(status="COMPLETED", package_receipt_sha256=control.sha(receipt_path),
        source_sha256=control.sha(__file__), artifacts=[dict(path=str(p), sha256=control.sha(p)) for p in sorted(out.iterdir())]))


def self_test():
    first_y, first_s = np.array([1, 0]), np.array([.9, .8])
    second_y, second_s = np.array([1, 1, 0, 0]), np.array([.2, .1, .4, .3])
    pooled = average_precision(np.r_[first_y, second_y], np.r_[first_s, second_s])
    equal = (average_precision(first_y, first_s) + average_precision(second_y, second_s)) / 2
    require(np.isclose(pooled, 19/30) and not np.isclose(pooled, equal), "Pooled AP became mean-record AP")
    a = pd.DataFrame([dict(id="a", record="test1", ap=.8), dict(id="a", record="test2", ap=.4)])
    b = a.copy(); b.ap = [.6, .5]
    result = paired(a, b, ["id", "record"], ["ap"])
    require(np.allclose(result.terminal_minus_best, [-.2, .1]), "Paired direction changed")
    try:
        paired(a, b.iloc[:1], ["id", "record"], ["ap"])
    except ValueError:
        pass
    else:
        raise AssertionError("Missing paired record accepted")
    rows = pd.DataFrame([dict(method="pca", input="B", seed=0, record=r, ap=v)
                         for r, v in zip(TESTS, [.8, .4])])
    _, summary = summarize_methods(rows)
    require(summary.ap_sample_sd.isna().all() and summary.replicates.eq(1).all(), "Invented deterministic uncertainty")
    values = [-.1, .1, .2]
    paired_rows = pd.DataFrame([dict(family="main", record="equal_record_mean", metric="ap", seed=s,
                                     terminal_minus_best=x) for s, x in zip(sorted(SEEDS), values)])
    summary = seed_summary(paired_rows, ["family", "record", "metric"], ["terminal_minus_best"])
    require(summary.metric.iloc[0] == "ap" and summary.quantity.iloc[0] == "terminal_minus_best" and
            np.isclose(summary["mean"].iloc[0], np.mean(values)) and
            np.isclose(summary.sample_sd.iloc[0], np.std(values, ddof=1)), "Paired metric identity or sample SD lost")
    try:
        seed_summary(paired_rows.iloc[:2], ["family", "record", "metric"], ["terminal_minus_best"])
    except ValueError:
        pass
    else:
        raise AssertionError("Incomplete replicate summary accepted")
    print(json.dumps(dict(status="PASS", checks=6, actual_data_read=False)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--package-dir", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        self_test()
    else:
        require(args.package_dir is not None and args.out is not None, "--package-dir and --out required")
        run(args)
