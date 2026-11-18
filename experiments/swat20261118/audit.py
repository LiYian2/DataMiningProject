"""Independent CPU arithmetic audit of the frozen SWaT 6+9 saved results.

No producer scoring/aggregation helpers, models, optimization, or task submission.
The vendored affiliation definition is retained as the specified metric.
"""
from __future__ import annotations
import argparse
import csv
import datetime as dt
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import statistics
import subprocess
import sys
import traceback

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

ROOT = Path(__file__).resolve().parents[2]
SEEDS = (2021, 3021, 4021)
LABEL_SHA = "58473d5d67df6f21649a0a9b182d790503bcface9ad265d6d033cd0a5c357e1e"
CACHE_SHA = {"labels.npy": LABEL_SHA,
    "features.npy": "e032d674daa9c15c76a59e1819b5d342ec4c802b7311bf2491ec311e88bd4475",
    "manifest.json": "9231d303f4fe61b965900a79c1d99e8a546ae3209a0cf6b77370ff6e844a3317"}
RAW_SHA = "a8bad2c5f770dbd04e7ad44f58f565caf1c4fe1a68ab62d2d8625adb4d4cdceb"
ATOL = 1e-12
CAL_POINT_METRICS = ("average_precision", "roc_auc", "precision", "recall", "f1", "affiliation_f1",
    "normal_labeled_test_fpr", "calibration_fpr", "predicted_positive_points", "true_positive_points", "false_positive_points")
CAL_EVENT_METRICS = ("label_runs", "detected_label_runs", "fully_scored_label_runs", "unscored_label_runs", "scored_positive_points")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def read(path):
    return json.loads(Path(path).read_text())


def now():
    return dt.datetime.now(dt.timezone.utc).isoformat()


def write(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    temporary.replace(path)


def absolute(path):
    path = Path(path)
    return (path if path.is_absolute() else ROOT / path).resolve()


def same(actual, expected, where="value"):
    """Compare numeric evidence without weakening exact counts/identities."""
    if isinstance(expected, dict):
        require(isinstance(actual, dict), f"{where}: not an object")
        for key, value in expected.items():
            require(key in actual, f"{where}: missing {key}")
            same(actual[key], value, f"{where}.{key}")
    elif isinstance(expected, list):
        require(isinstance(actual, list) and len(actual) == len(expected), f"{where}: list size differs")
        for i, value in enumerate(expected):
            same(actual[i], value, f"{where}[{i}]")
    elif expected is None:
        require(actual is None or actual == "", f"{where}: expected unavailable")
    elif isinstance(expected, bool):
        require(actual is expected or actual == str(expected), f"{where}: boolean differs")
    elif isinstance(expected, int):
        require(not isinstance(actual, bool) and float(actual) == expected, f"{where}: count differs")
    elif isinstance(expected, float):
        require(math.isfinite(float(actual)) and math.isclose(float(actual), expected, rel_tol=0, abs_tol=max(ATOL,8*math.ulp(expected))),
                f"{where}: numeric difference: {actual!r} != {expected!r}")
    else:
        require(actual == expected, f"{where}: identity/value differs: {actual!r} != {expected!r}")


class Evidence:
    def __init__(self):
        self.bound = {}
        self.cache = {}

    def digest(self, path):
        path = absolute(path)
        st = path.stat()
        key = (st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns)
        if path not in self.cache or self.cache[path][0] != key:
            with path.open("rb") as stream:
                value = hashlib.file_digest(stream, "sha256").hexdigest()
            end = path.stat()
            require(key == (end.st_dev, end.st_ino, end.st_size, end.st_mtime_ns, end.st_ctime_ns), "Input mutated during audit")
            self.cache[path] = key, value
        return self.cache[path][1]

    def bind(self, item):
        path = absolute(item["path"])
        require(self.digest(path) == item["sha256"], f"SHA mismatch: {path}")
        if "bytes" in item:
            require(path.stat().st_size == item["bytes"], f"Size mismatch: {path}")
        if str(path) in self.bound:
            require(self.bound[str(path)] == item["sha256"], "Conflicting input SHA")
        self.bound[str(path)] = item["sha256"]
        return path

    def remember(self, path):
        item = dict(path=str(absolute(path)), sha256=self.digest(path))
        self.bind(item)
        return item

    def walk(self, value):
        if isinstance(value, dict):
            if isinstance(value.get("path"), str) and isinstance(value.get("sha256"), str):
                self.bind(value)
            for child in value.values():
                self.walk(child)
        elif isinstance(value, list):
            for child in value:
                self.walk(child)

    def sources(self, mapping):
        require(bool(mapping), "Empty frozen source map")
        for path, digest in mapping.items():
            self.bind(dict(path=path, sha256=digest))

    def outputs(self, receipt, folder):
        value = receipt.get("output_sha256", receipt.get("artifacts"))
        require(bool(value), f"Missing authenticated outputs: {folder}")
        if isinstance(value, dict):
            for name, digest in value.items():
                require(not Path(name).is_absolute() and ".." not in Path(name).parts, "Unsafe output path")
                self.bind(dict(path=str(Path(folder) / name), sha256=digest))
        else:
            for item in value:
                self.bind(item)

    def job(self, item, identity=None):
        path = self.bind(item) if "sha256" in item else absolute(item.get("path", item.get("receipt_path")))
        value = read(path)
        require(value.get("status") == "COMPLETED" and value.get("exit_code") == 0, f"Outer job incomplete: {path}")
        require(value.get("threads") == 2, "Unexpected worker thread contract")
        same(value, item.get("identity", {}), "outer job")
        if identity:
            require(identity in value["command"], "Outer job identity differs")
        self.remember(path)
        return value

    def native(self, path, status="COMPLETED"):
        value = read(path)
        require(value.get("status") == status and not value.get("fixture", False), f"Incomplete/nonformal receipt: {path}")
        self.remember(path)
        self.walk(value)
        return value

    def array(self, path):
        path = absolute(path)
        require(str(path) in self.bound and self.digest(path) == self.bound[str(path)], f"Unbound array read: {path}")
        return np.load(path, allow_pickle=False, mmap_mode="r")

    def csv(self, path):
        path = absolute(path)
        require(str(path) in self.bound, f"Unbound table: {path}")
        with path.open(newline="") as stream:
            return list(csv.DictReader(stream))


def ordered_times(left, right, context):
    require(dt.datetime.fromisoformat(left) <= dt.datetime.fromisoformat(right), f"Stage order violated: {context}")


def indexed(rows, keys):
    result = {}
    for row in rows:
        key = tuple(str(row[k]) for k in keys)
        require(key not in result, f"Duplicate row identity: {key}")
        result[key] = row
    return result


def table_matches(actual, expected, keys, where):
    left, right = indexed(actual, keys), indexed(expected, keys)
    require(left.keys() == right.keys(), f"{where}: missing/extra identities")
    for key, row in right.items():
        same(left[key], row, f"{where}:{key}")


def runs(labels):
    y = np.asarray(labels)
    require(y.ndim == 1 and set(np.unique(y)) <= {0, 1}, "Labels are not binary")
    changes = np.diff(np.pad(y.astype(np.int8), (1, 1)))
    return list(zip(np.flatnonzero(changes == 1).tolist(), np.flatnonzero(changes == -1).tolist()))


def quantile_linear(values, q):
    """Order-statistic formula independent of the producer's np.quantile call."""
    values = np.sort(np.asarray(values, dtype=np.float64))
    require(values.ndim == 1 and len(values) > 0 and np.isfinite(values).all(), "Invalid calibration array")
    rank = (len(values)-1) * q
    lo, hi = math.floor(rank), math.ceil(rank)
    fraction = rank-lo
    # NumPy linear interpolation takes the numerically nearer endpoint.
    threshold = (values[lo] + (values[hi]-values[lo])*fraction if fraction < .5
                 else values[hi] - (values[hi]-values[lo])*(1-fraction))
    return float(threshold)


def affiliation(labels, predictions):
    if not np.any(predictions):
        return None
    if str(ROOT / "CATCH") not in sys.path:
        sys.path.insert(0, str(ROOT / "CATCH"))
    from ts_benchmark.evaluation.metrics.classification_metrics_label import affiliation_f
    result = float(affiliation_f(np.asarray(labels), np.asarray(predictions)))
    return result if math.isfinite(result) else None


def confusion_metrics(labels, predictions):
    y, p = np.asarray(labels, dtype=bool), np.asarray(predictions, dtype=bool)
    require(y.shape == p.shape, "Prediction support mismatch")
    tp, fp, fn = int(np.count_nonzero(y & p)), int(np.count_nonzero(~y & p)), int(np.count_nonzero(y & ~p))
    precision = tp/(tp+fp) if tp+fp else 0.
    recall = tp/(tp+fn) if tp+fn else 0.
    return dict(precision=precision, recall=recall, f1=2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else 0.,
        predicted_positive_points=int(p.sum()), true_positive_points=tp, false_positive_points=fp,
        normal_labeled_test_fpr=fp/int((~y).sum()), affiliation_f1=affiliation(y, p))


def event_rows(labels, scores, threshold, cell, q, global_start=495000):
    predictions = np.asarray(scores, dtype=np.float64) > threshold
    rows = []
    for ordinal, (start, end) in enumerate(runs(labels), 1):
        n = max(0, min(end, len(scores))-start)
        hits = np.flatnonzero(predictions[start:start+n])
        rows.append(dict(**cell, label_run_id=f"run-{ordinal:03d}", verified_attack_id=False,
            quantile=q, primary=q == .99, start_index=global_start+start, end_exclusive=global_start+end,
            duration_points=end-start, scored_points=n, coverage=n/(end-start), detected=bool(len(hits)),
            first_positive_index=global_start+start+int(hits[0]) if len(hits) else None,
            unscored_tail_points=end-start-n, interpretation="offline threshold hit; not report timeliness"))
    return rows


def label_data(evidence, cache):
    for name, digest in CACHE_SHA.items():
        evidence.bind(dict(path=str(cache / name), sha256=digest))
    manifest = read(cache / "manifest.json")
    require(manifest["sha256"] == RAW_SHA and manifest["shape"] == [944919, 51], "Wrong SWaT source identity")
    labels = evidence.array(cache / "labels.npy")
    require(labels.shape == (944919,) and not labels[:495000].any(), "Wrong normal/test label boundary")
    labels = labels[495000:]
    require(int(labels.sum()) == 54621 and len(runs(labels)) == 35, "Wrong full test label population")
    return labels


def audit_calibration(package, evidence):
    frozen = evidence.native(package / "freeze.json", "FROZEN")
    require(frozen["scope"] == "swat_independent_normal_calibration_6", "Wrong calibration block")
    expected = [dict(id=f"calibration-{p}-{s}", profile=p, seed=s) for p in ("score", "label") for s in SEEDS]
    same(frozen["cells"], expected, "calibration identities")
    same(frozen["spec"], dict(fit=[0,297000], validation=[299047,396000], calibration=[398047,495000],
        test=[495000,944919], gap=2047, quantiles=[.99,.97], draws=1, test_common_prefix=448512), "calibration spec")
    evidence.sources(frozen["source"]["sha256"])
    freeze_hash = evidence.digest(package / "freeze.json")
    evidence.job(frozen["job"])
    main = read(evidence.bind(frozen["main_receipt"]))
    require(main.get("status") == "COMPLETED" and main.get("final_main_package") is True, "Final main gate absent")
    models = evidence.native(package / "model_freeze.json", "FROZEN")
    tests = evidence.native(package / "test_freeze.json", "FROZEN")
    for value, stage in ((models,"models"),(tests,"tests")):
        require(value["stage"] == stage and value["freeze_sha256"] == freeze_hash, "Foreign calibration prerequisite")
        require({r["id"] for r in value["cells"]} == {r["id"] for r in expected} and len(value["cells"]) == 6, "Incomplete prerequisite")
        require(value["source_sha256"] == frozen["source"]["sha256"], "Stage source drift")
        evidence.job(value["job"])
    require(tests["allow_test"] is True and tests["thresholds"] == 12, "Incomplete threshold freeze")
    model_job = evidence.job(models["job"])
    test_job = evidence.job(tests["job"])
    summary = evidence.native(package / "summary/receipt.json")
    require(summary["scope"] == "swat_independent_normal_calibration_summary" and summary["producer_freeze_sha256"] == freeze_hash,
            "Foreign calibration summary")
    evidence.outputs(summary, package / "summary")
    evidence.sources(summary["source"]["sha256"])
    evidence.job(summary["job"])
    records = []
    # Complete every native + outer stage and all hashes before reading any scores/labels.
    for cell in expected:
        model = next(x for x in models["cells"] if x["id"] == cell["id"])
        threshold = next(x for x in tests["cells"] if x["id"] == cell["id"])
        dirs = [Path(model["fit_dir"]), package / "calibration" / cell["id"], package / "evaluation" / cell["id"]]
        receipts = []
        for directory, stage in zip(dirs, ("fit","calibrate","evaluate")):
            receipt = evidence.native(directory / "receipt.json")
            same(receipt, dict(stage=stage, cell=cell, freeze_sha256=freeze_hash, source_sha256=frozen["source"]["sha256"]), "native stage")
            evidence.outputs(receipt, directory)
            job = evidence.job(receipt["job"], cell["id"])
            receipts.append((receipt,job))
        ordered_times(receipts[0][1]["ended_utc"], models["created_utc"], "fit -> six-model freeze")
        ordered_times(model_job["ended_utc"], receipts[1][0]["started_utc"], "model freeze outer completion -> calibration")
        ordered_times(receipts[1][1]["ended_utc"], tests["created_utc"], "calibration -> six-threshold freeze")
        ordered_times(test_job["ended_utc"], receipts[2][0]["started_utc"], "threshold freeze outer completion -> test")
        records.append((cell,model,threshold,dirs))
    labels = label_data(evidence, Path(frozen["cache"]))
    point_rows, events, calibration_rows, training, history_rows = [], [], [], [], []
    for cell, model, threshold, dirs in records:
        fit_dir, cal_dir, test_dir = dirs
        fit, history = read(fit_dir / "fit.json"), read(fit_dir / "history.json")
        losses = [x["validation_mse"] for x in history]
        require(losses and all(math.isfinite(x) for x in losses), "Nonfinite/incomplete normal history")
        best_epoch = max(i+1 for i,v in enumerate(losses) if v == min(losses))
        same(fit, dict(cell=cell, best_epoch=best_epoch, best_validation_mse=min(losses), epochs=len(losses), fit_bounds=[0,297000],
            validation_bounds=[299047,396000], config=frozen["configs"][cell["profile"]]), "normal fit")
        same(read(fit_dir / "scaler_parameters.json"), dict(n_samples=297000, fit_bounds=[0,297000]), "fit-only scaler")
        same(fit["checkpoint_sha256"],dict(best=model["best"]["sha256"],terminal=model["terminal"]["sha256"]),"frozen checkpoint hashes")
        require(fit["scaler_sha256"]==model["scaler"]["sha256"],"Frozen scaler hash differs")
        history_rows += [dict(**cell,**row) for row in history]
        length = 2048 if cell["profile"] == "score" else 192
        batch, epochs = (32,3) if cell["profile"] == "score" else (64,5)
        same(fit, dict(train_windows=297000-length+1, train_batches_per_epoch=math.ceil((297000-length+1)/batch),
            updates=len(losses)*math.ceil((297000-length+1)/batch)), "native fit budget")
        require(len(losses) == epochs or history[-1]["early_stop"], "Premature training terminal")
        cal, test = read(cal_dir / "calibration.json"), read(test_dir / "metrics.json")
        same(cal["checkpoint"], model["best"], "calibration checkpoint")
        same(test["checkpoint"], model["best"], "test checkpoint")
        same(threshold["test_rng"], cal["rng_after"], "post-calibration RNG binding")
        scores = evidence.array(cal_dir / "scores.npy")
        values = evidence.array(test_dir / "scores.npy")
        require(scores.shape == (96953//length*length,) and values.shape == (449919//length*length,), "Wrong complete-window support")
        require(np.isfinite(scores).all() and np.isfinite(values).all(), "Nonfinite saved scores")
        for metadata,start,end,n in ((cal,398047,495000,len(scores)),(test,495000,944919,len(values))):
            same(metadata["support"],dict(start=start,end_exclusive=end,length=length,windows=n//length,
                scored_points=n,scored_end_exclusive=start+n,unscored_tail_points=end-start-n,stride=length,padding=False),"native support metadata")
        require([r["quantile"] for r in cal["thresholds"]] == [.99,.97], "Operating point matrix differs")
        same(threshold["thresholds"], cal["thresholds"], "frozen normal thresholds")
        local_points, local_events = [], []
        for op in cal["thresholds"]:
            q = op["quantile"]; tau = quantile_linear(scores,q)
            require(float(op["threshold"]) == tau, "Stored threshold differs from linear order statistics")
            exceed = int(np.count_nonzero(np.asarray(scores,dtype=np.float64)>tau))
            same(op, dict(points=len(scores), exceeded=exceed, observed_fraction=exceed/len(scores),
                method="linear", comparison="strict_greater", primary=q==.99), "normal quantile")
            pred = np.asarray(values,dtype=np.float64)>tau
            require(np.array_equal(evidence.array(test_dir/f"predictions_q{round(q*100)}.npy"),pred), "Saved calibrated decisions differ")
            calibration_rows.append(dict(**cell, quantile=q, threshold=tau, points=len(scores), exceeded=exceed,
                observed_fraction=exceed/len(scores), primary=q==.99,method="linear",comparison="strict_greater",
                scored_points=len(scores),unscored_tail_points=96953-len(scores),score_lambda=0. if cell["profile"]=="score" else .05))
            for support, n in (("native_full_windows",len(values)),("common_prefix",448512)):
                y,s,p = labels[:n],values[:n],pred[:n]
                local_points.append(dict(**cell, support=support, points=n, positive_points=int(y.sum()),
                    normal_points=n-int(y.sum()), quantile=q, primary=q==.99, threshold=tau,
                    average_precision=float(average_precision_score(y,s)), roc_auc=float(roc_auc_score(y,s)),
                    **confusion_metrics(y,p), calibration_fpr=exceed/len(scores), point_adjustment=False,padding=False))
            local_events += event_rows(labels,values,tau,cell,q)
        table_matches(test["rows"],local_points,("id","support","quantile"),"raw point metrics")
        table_matches(read(test_dir/"label_runs.json"),local_events,("id","quantile","label_run_id"),"full-label runs")
        point_rows += local_points; events += local_events
        training.append(dict(**cell, actual_epochs=len(losses), best_epoch=best_epoch, best_validation_mse=min(losses),
            updates=fit["updates"], mode=model["mode"],length=length,batch_size=batch,maximum_epochs=epochs,
            best_checkpoint_sha256=model["best"]["sha256"],terminal_checkpoint_sha256=model["terminal"]["sha256"],
            scaler_sha256=model["scaler"]["sha256"],test_scored_points=len(values),test_unscored_tail_points=449919-len(values)))
    table_matches(evidence.csv(package/"summary/point_metrics.csv"),point_rows,("id","support","quantile"),"summary point rows")
    table_matches(evidence.csv(package/"summary/label_runs.csv"),events,("id","quantile","label_run_id"),"summary label runs")
    table_matches(evidence.csv(package/"summary/calibration.csv"),calibration_rows,("id","quantile"),"normal calibration table")
    table_matches(evidence.csv(package/"summary/training.csv"),history_rows,("id","epoch"),"normal learning history")
    table_matches(evidence.csv(package/"summary/fit_identities.csv"),training,("id",),"fit identity table")
    metric_summary=[]
    for profile in ("score","label"):
        for support in ("native_full_windows","common_prefix"):
            for q in (.99,.97):
                for metric in CAL_POINT_METRICS:
                    selected=[r[metric] for r in point_rows if (r["profile"],r["support"],r["quantile"])==(profile,support,q)]
                    require(len(selected)==3,"Point summary does not have exactly three seeds")
                    valid=[v for v in selected if v is not None]
                    metric_summary.append(dict(profile=profile,support=support,quantile=q,primary=q==.99,metric=metric,seeds=3,
                        mean=statistics.mean(valid) if valid else None,sample_sd=statistics.stdev(valid) if len(valid)>1 else None,
                        available=len(valid),unavailable=3-len(valid)))
    table_matches(evidence.csv(package/"summary/point_summary.csv"),metric_summary,("profile","support","quantile","metric"),"point summary")
    event_counts=[]
    for cell in expected:
        for q in (.99,.97):
            found=[r for r in events if r["id"]==cell["id"] and r["quantile"]==q]
            require(len(found)==35,"Full event population differs")
            event_counts.append(dict(**cell,quantile=q,primary=q==.99,label_runs=35,
                detected_label_runs=sum(r["detected"] for r in found),
                fully_scored_label_runs=sum(r["scored_points"]==r["duration_points"] for r in found),
                unscored_label_runs=sum(r["scored_points"]==0 for r in found),
                scored_positive_points=sum(r["scored_points"] for r in found)))
    event_summary=[]
    for profile in ("score","label"):
        for q in (.99,.97):
            for metric in CAL_EVENT_METRICS:
                values=[r[metric] for r in event_counts if (r["profile"],r["quantile"])==(profile,q)]
                event_summary.append(dict(profile=profile,quantile=q,primary=q==.99,metric=metric,seeds=3,
                    mean=statistics.mean(values),sample_sd=statistics.stdev(values),available=3,unavailable=0))
    table_matches(evidence.csv(package/"summary/label_run_counts.csv"),event_counts,("id","quantile"),"full-population event counts")
    table_matches(evidence.csv(package/"summary/label_run_summary.csv"),event_summary,("profile","quantile","metric"),"event summary")
    return dict(producer_freeze_sha256=freeze_hash, summary_receipt_sha256=evidence.digest(package/"summary/receipt.json"),
        counts=dict(fits=6,point_rows=len(point_rows),event_rows=len(events),full_label_runs=35,normal_operating_points=12),
        results={"point_metrics":point_rows,"point_summary":metric_summary,"label_runs":events,"label_run_counts":event_counts,
                 "label_run_summary":event_summary,"calibration":calibration_rows,"fit_identities":training,"training":history_rows},
        notes=["q99 primary; q97 same-score sensitivity; no point adjustment or padded calibration tails.",
               "All35 label-runs retained; offline hits are not report timeliness.",
               "Compared with official80/20, fit quantity/scaler/validation/threshold source all change."])


def bridge_contrasts(rows):
    index = {(r["attention"],r["update"],r["seed"]):r for r in rows}
    require(len(rows)==12 and set(index)=={(a,u,s) for a in ("released","strict") for u in ("released","current") for s in SEEDS},
            "Bridge matrix must contain all four cells and three seeds exactly once")
    specs = {"strict_minus_released__released_update": [(("strict","released"),1),(("released","released"),-1)],
        "strict_minus_released__current_update": [(("strict","current"),1),(("released","current"),-1)],
        "current_minus_released__released_attention": [(("released","current"),1),(("released","released"),-1)],
        "current_minus_released__strict_attention": [(("strict","current"),1),(("strict","released"),-1)],
        "attention_update_interaction": [(("strict","current"),1),(("released","current"),-1),(("strict","released"),-1),(("released","released"),1)]}
    cell_rows, paired, summaries = [], [], []
    for metric in ("affiliation_f1","f1"):
        for a in ("released","strict"):
            for u in ("released","current"):
                v=[index[a,u,s][metric] for s in SEEDS]
                cell_rows.append(dict(attention=a,update=u,metric=metric,n=3,mean=statistics.mean(v),sample_sd=statistics.stdev(v)))
        for name,terms in specs.items():
            differences=[sum(index[a,u,s][metric]*weight for (a,u),weight in terms) for s in SEEDS]
            paired += [dict(contrast=name,metric=metric,seed=s,difference=v) for s,v in zip(SEEDS,differences)]
            for seeds,scope in ((SEEDS,"all_three_predeclared_primary"),(SEEDS[1:],"fresh_3021_4021_provenance_sensitivity")):
                v=[differences[SEEDS.index(s)] for s in seeds]
                summaries.append(dict(contrast=name,metric=metric,scope=scope,n=len(v),seeds=";".join(map(str,seeds)),
                    mean=statistics.mean(v),sample_sd=statistics.stdev(v),positive=sum(x>0 for x in v),zero=sum(x==0 for x in v),negative=sum(x<0 for x in v)))
    return cell_rows,paired,summaries


def audit_bridge(package, evidence):
    plan = evidence.native(package/"plan.json","FROZEN")
    frozen = evidence.native(package/"checkpoint_freeze.json","FROZEN")
    require(plan["kind"]=="swat_label_implementation_bridge" and frozen["kind"]=="swat_bridge_complete_checkpoint_block",
            "Wrong bridge registry")
    require(evidence.bind(frozen["plan"])==(package/"plan.json").resolve(), "Foreign bridge plan")
    require(frozen["allow_new_test_forward"] is True,"Test barrier absent")
    evidence.sources(frozen["sources"])
    freeze_job=evidence.job(frozen["parent_job"])
    expected={(a,u,s) for a in ("released","strict") for u in ("released","current") for s in SEEDS}
    rows=frozen["rows"]
    require(len(rows)==12 and {(r["attention"],r["update"],r["seed"]) for r in rows}==expected,"Incomplete bridge block")
    for row in rows:
        require(row["id"]==f"label-{row['attention']}-{row['update']}-{row['seed']}" and
                row["reused"]==(row["attention"]==row["update"]=="released"),"Relabeled bridge identity")
    summary=evidence.native(package/"summary/receipt.json")
    require(summary["scope"]=="swat_label_implementation_bridge","Foreign bridge summary")
    evidence.job(summary["parent_job"])
    evidence.outputs(summary,package/"summary")
    require(summary["checkpoint_freeze"]["sha256"]==evidence.digest(package/"checkpoint_freeze.json"),"Summary freeze mismatch")
    checks=[]
    for row in rows:
        folder=Path(row["path"])
        if row["reused"]:
            reference=row["reference"]; original=reference["official"]
            meta=read(evidence.bind(dict(path=original["metrics_path"],sha256=original["metrics_sha256"])))
            same(meta,original["metrics"],"original reference metrics")
            if row["seed"]==2021:
                require(original["archive_status"]=="ADMITTED" and original["original_historical_metrics_used"] is True
                        and original["replay_status"]=="DISCREPANCY","Historical primary/replay was relabeled")
                identity=reference["frozen"]
                admission=evidence.native(evidence.bind(dict(path=identity["admission_path"],sha256=identity["admission_sha256"])),"ADMITTED")
                files=admission["transfer"]["files"]
                for name in ("test_scores.npy","published_predictions.npy"):
                    evidence.bind(dict(path=str(folder/name),**files[name]))
            else:
                receipt=evidence.native(evidence.bind(dict(path=original["evaluation_receipt_path"],sha256=original["evaluation_receipt_sha256"])))
                evidence.outputs(receipt,folder)
            checks.append((row,folder,meta,None))
        else:
            fit=evidence.native(folder/"fit.json"); evidence.outputs(fit,folder)
            job=evidence.job(row["outer_job"],row["id"])
            ordered_times(job["ended_utc"],frozen["created_utc"],"all-nine fit completion -> full12 freeze")
            history=fit["audit"]["epochs"]
            n=len(history); updates=n*6185
            same(fit["config"],plan["config"],"bridge native config")
            losses=[v["validation"] for v in history]
            require(1<=n<=5 and all(math.isfinite(v) for v in losses),"Bridge normal validation incomplete")
            best=float("inf");patience=0
            for i,loss in enumerate(losses):
                if loss>best:patience+=1
                else:best,patience=loss,0
                require(patience<3 or i==n-1,"Bridge training continued beyond native early stop")
            require(n==5 or patience==3,"Bridge stopped before its native budget")
            same(row,dict(best_validation=best,selected_epoch=max(i+1 for i,v in enumerate(losses) if v==best)),"bridge selected checkpoint")
            expected_mask=math.ceil(updates/100) if row["update"]=="current" else 61*n
            same(fit["audit"],dict(model_updates=updates,mask_updates=expected_mask,period=100),"bridge update budget")
            phase="current_mask_step" if row["update"]=="current" else "released_accumulated_mask_step_before_backward"
            actual=[v["model_updates"] for v in fit["audit"]["phase_trace"] if v["event"]==phase]
            expected_starts=(list(range(0,updates,100)) if row["update"]=="current" else
                [epoch*6185+batch-1 for epoch in range(n) for batch in range(100,6186,100)])
            require(actual==expected_starts,"Bridge actual phase timing differs")
            directory=package/"evaluations"/row["id"]
            receipt=evidence.native(directory/"evaluation_receipt.json")
            require(receipt["id"]==row["id"] and receipt["freeze"]["sha256"]==evidence.digest(package/"checkpoint_freeze.json"),"Foreign bridge evaluation")
            evidence.outputs(receipt,directory);evidence.job(receipt["parent_job"],row["id"])
            ordered_times(freeze_job["ended_utc"],receipt["started_utc"],"full12 freeze outer completion -> new test forward")
            checks.append((row,directory,read(directory/"published_metrics.json"),receipt))
    labels=label_data(evidence,ROOT/".cache/swat")
    calculated=[]; thresholds=[]
    for row,folder,meta,receipt in checks:
        scores=evidence.array(folder/"test_scores.npy");pred=evidence.array(folder/"published_predictions.npy")
        require(scores.shape==(449856,) and pred.shape==(449919,) and np.isfinite(scores).all() and set(np.unique(pred))<={0,1}
                and not pred[449856:].any(),"Native bridge support/padding differs")
        if not row["reused"]:
            left=evidence.array(folder/"threshold_train_energy.npy");right=evidence.array(folder/"threshold_test_energy.npy")
            require(left.shape==((396000-192+1)*192,) and right.shape==((449919-192+1)*192,),"Native overlapping threshold support differs")
            require(np.isfinite(left).all() and np.isfinite(right).all(),"Nonfinite native threshold input")
            # Preserve np.percentile scalar dtype and native array comparison semantics.
            # Do not cast through Python float (NumPy2 weak-scalar rounding can change decisions).
            tau=np.percentile(np.concatenate((left,right)),97)
            stored=read(folder/"threshold.json")["thresholds"]["3.0"]
            require(float(tau)==stored["threshold"],"Native pooled threshold mismatch")
            require(stored["threshold_dtype"]==str(np.asarray(tau).dtype),"Native percentile scalar dtype differs")
            require(np.array_equal((scores>tau).astype(int),pred[:len(scores)]),"Native strict decisions mismatch")
            thresholds.append(dict(id=row["id"],threshold=float(tau),threshold_dtype=str(np.asarray(tau).dtype),
                train_points=len(left),first_test_points=len(right),new_test_inputs_used=True,test_labels_used=False))
        metric=confusion_metrics(labels,pred)
        same(meta,dict(affiliation_f1=metric["affiliation_f1"],f1=metric["f1"],zero_padded_tail_points=63,anomaly_ratio_percent=3.),"native bridge metrics")
        calculated.append({k:row[k] for k in ("id","attention","update","seed","sampler","reused")} |
            dict(affiliation_f1=metric["affiliation_f1"],f1=metric["f1"],test_points=449919,positive_points=54621,
                 positive_label_runs=35,zero_padded_tail_points=63))
    cells,paired,contrasts=bridge_contrasts(calculated)
    for name,expected,keys in (("per_seed",calculated,("id",)),("cell_summary",cells,("attention","update","metric")),
            ("paired",paired,("contrast","metric","seed")),("paired_summary",contrasts,("contrast","metric","scope"))):
        table_matches(evidence.csv(package/f"summary/{name}.csv"),expected,keys,f"bridge {name}")
    return dict(producer_freeze_sha256=evidence.digest(package/"checkpoint_freeze.json"),
        summary_receipt_sha256=evidence.digest(package/"summary/receipt.json"),
        counts=dict(identities=12,new_fits=9,reused_originals=3,new_thresholds_verified=9,full_label_runs=35),
        results=dict(per_seed=calculated,cell_summary=cells,paired=paired,paired_summary=contrasts,thresholds=thresholds),
        notes=["Historical2021 original remains primary; replay DISCREPANCY is retained, never substituted.",
            "Three reused originals lack first-two-pass arrays: only their saved-decision metrics are reaudited.",
            "Native transductive97th-percentile protocol; not independent normal calibration.",
            "Paired means/sample SD are descriptive and mix historical/current provenance; no significance claim.",
            "Current extra mask passes consume RNG and have different update counts; no synchronous-Adam equivalence."])


def own_job(name):
    require(all(os.environ.get(k)=="2" for k in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS","NUMEXPR_NUM_THREADS")),"Audit requires the two-thread process environment")
    path=ROOT/"results/redesign20261118/jobs"/name/"receipt.json";value=read(path)
    command=[sys.executable,*sys.orig_argv[1:]]
    require(value.get("status")=="RUNNING" and value.get("pid")==os.getppid() and value.get("name")==name
            and value.get("threads")==2 and value.get("gpu")=="cpu","Audit requires its direct two-thread CPU job wrapper")
    actual=value.get("command",[])
    require(actual and Path(actual[0]).resolve()==Path(command[0]).resolve() and actual[1:]==command[1:],"Audit wrapper argv mismatch")
    return dict(path=str(path),identity={k:value.get(k) for k in ("name","pid","hostname","gpu","threads","command")})


def write_csv(path,rows):
    if rows:
        fields=list(dict.fromkeys(k for row in rows for k in row))
        with Path(path).open("x",newline="") as stream:
            writer=csv.DictWriter(stream,fieldnames=fields);writer.writeheader();writer.writerows(rows)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("module",choices=("calibration","bridge"))
    parser.add_argument("--package-dir",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--job-name",required=True)
    parser.add_argument("--threads",type=int,default=2)
    args=parser.parse_args()
    require(args.threads==2,"Audit is a two-thread CPU consumer")
    job=own_job(args.job_name);out=args.out.resolve();out.mkdir(parents=True,exist_ok=False)
    evidence=Evidence(); source={}
    commit=subprocess.check_output(["git","rev-parse","HEAD"],cwd=ROOT,text=True).strip()
    for name in ("audit.py","audit_checks.py","audit_PROTOCOL.md"):
        path=Path(__file__).parent/name;relative=str(path.relative_to(ROOT));digest=evidence.digest(path)
        committed=subprocess.check_output(["git","show",f"{commit}:{relative}"],cwd=ROOT)
        require(hashlib.sha256(committed).hexdigest()==digest,"Commit the independent auditor before reading formal results")
        source[relative]=digest
    receipt=dict(status="RUNNING",scope="swat_independent_numeric_audit",module=args.module,job=job,
        started_utc=now(),source_commit=commit,source_sha256=source,threads=2,model_forward=False,
        new_training=False,metric_absolute_tolerance=ATOL,derived_float_ulp_allowance=8,threshold_and_decision_comparison="exact",versions={n:importlib.metadata.version(n) for n in ("numpy","scikit-learn","scipy")})
    write(out/"receipt.json",receipt)
    try:
        result=(audit_calibration if args.module=="calibration" else audit_bridge)(args.package_dir.resolve(),evidence)
        for name,rows in result.pop("results").items():write_csv(out/f"{name}.csv",rows)
        (out/"REVIEW.md").write_text("# Independent saved-result arithmetic audit\n\nAll required identities, prerequisite states, bound bytes and checked arithmetic passed.\n\n"+"\n".join("- "+v for v in result["notes"])+"\n\nThis AI-assisted audit is not a human clean-checkout replay.\n")
        receipt.update(result,status="COMPLETED",independent_arithmetic_passed=True)
    except BaseException:
        receipt.update(status="FAILED",traceback=traceback.format_exc())
        raise
    finally:
        receipt.update(ended_utc=now(),inputs=[dict(path=p,sha256=h) for p,h in sorted(evidence.bound.items())],
            output_sha256={p.name:evidence.digest(p) for p in sorted(out.iterdir()) if p.is_file() and p.name!="receipt.json"})
        write(out/"receipt.json",receipt)
    print(json.dumps(dict(status="COMPLETED",receipt=str(out/"receipt.json"),sha256=evidence.digest(out/"receipt.json"),counts=receipt["counts"])))


if __name__=="__main__":
    main()
