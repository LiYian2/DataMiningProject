"""Predeclared E-only Isolation Forest; normal fitting and gated attack stages."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import time
import traceback

import numpy as np

from .data import CONTROLLER_COLUMNS, load_manifest, split_segments
from .evaluate import (calibration_diagnostics, choose_primary_quantile, point_metrics,
                       quantile, report_burden, report_episodes, report_schedule,
                       sha256, write_csv, write_json)


HERE = Path(__file__).resolve().parent
SEEDS = (2021, 3021, 4021)
LENGTH = 256
CADENCES = (128, 256)
NORMAL_RUNS = ("train1", "train2")
EVALUATION_RUNS = ("train3", "train4", "test1", "test2")


def package_gate(path):
    # The common secondary barrier authenticates all artifacts, without reading
    # any main performance values. Call this before opening a test input.
    from .secondary_control import package_barrier
    return package_barrier(path)


def sources():
    return {name:sha256(HERE/name) for name in ("e_only_if.py", "E_ONLY_IF_PROTOCOL.md", "evaluate.py", "data.py")}


def extra_values(array, columns):
    expected = list(CONTROLLER_COLUMNS)
    if array.ndim != 2 or list(columns[29:]) != expected or len(columns) != 32 or array.shape[1] != 32:
        raise ValueError("prepared controller32 must contain exactly the frozen three E columns")
    values = np.asarray(array[:, 29:32], dtype=np.float32)
    if not np.isfinite(values).all():
        raise ValueError("nonfinite E-only input")
    return values


def authenticate(data_dir, manifest, relative):
    expected = manifest["array_sha256"].get(relative)
    path = Path(data_dir)/relative
    if expected is None or sha256(path) != expected:
        raise ValueError(f"prepared artifact does not match manifest: {relative}")
    return path


def load_prepared(data_dir, manifest, record):
    if record not in NORMAL_RUNS + EVALUATION_RUNS:
        raise ValueError("unknown prepared record")
    path = authenticate(data_dir, manifest, f"{record}/controller.npy")
    time_path = authenticate(data_dir, manifest, f"{record}/timestamps.npy")
    values = extra_values(np.load(path, mmap_mode="r", allow_pickle=False), manifest["columns_by_view"]["controller"])
    timestamps = np.load(time_path, mmap_mode="r", allow_pickle=False)
    if len(values) != len(timestamps):
        raise ValueError("E inputs and timestamps differ")
    return values, timestamps


def score_points(model, values, segments, batch_size=16384):
    """Contemporaneous scores restricted to the main model's full offline support."""
    result = np.full(len(values), np.nan, dtype=np.float64)
    for a, b in segments:
        if b-a < LENGTH:
            continue
        for start in range(a, b, batch_size):
            stop = min(start+batch_size, b)
            result[start:stop] = -model.score_samples(values[start:stop])
    return result


def release_scores(points, segments, cadence):
    schedule = report_schedule(segments, LENGTH, cadence)
    if not schedule:
        raise ValueError("no complete history for the imposed common report clock")
    report = {name:np.array([row[name] for row in schedule]) for name in
              ("segment_id", "window_start", "window_end_exclusive", "emit_start", "emit_end_exclusive",
               "complete_report", "partial_kind")}
    report["q"] = np.array([row["available_at"] for row in schedule], dtype=np.int64)
    report["score"] = np.array([np.max(points[row["emit_start"]:row["emit_end_exclusive"]])
                                 for row in schedule], dtype=np.float64)
    if not np.isfinite(report["score"]).all():
        raise ValueError("report includes unavailable E-only point scores")
    return report


def persist_scores(folder, record, split, points, reports, timestamps):
    products = []
    indices = np.flatnonzero(np.isfinite(points))
    path = folder/f"{record}_{split}_offline.npz"
    np.savez(path, row_index=indices, score=points[indices], available_at=indices,
             time_ns=np.asarray(timestamps[indices], dtype="datetime64[ns]").astype(np.int64))
    products.append(dict(path=path.name, sha256=sha256(path)))
    for cadence, report in reports.items():
        path = folder/f"{record}_{split}_R{cadence}.npz"
        np.savez(path, **report)
        products.append(dict(path=path.name, sha256=sha256(path)))
    return products


def point_burden(points, threshold, segments, labels):
    valid = np.isfinite(points); normal = valid & ~labels
    alarm = valid & (points > threshold)
    false = alarm & normal
    starts = false & ~np.r_[False, false[:-1]]
    for a, _ in segments:
        starts[a] = false[a]
    hours = float(normal.sum()/3600)
    return dict(normal_points=int(normal.sum()), normal_hours=hours,
                false_episodes=int(starts.sum()), episodes_per_normal_hour=float(starts.sum()/hours) if hours else None)


def point_events(points, threshold, events):
    alarm = np.isfinite(points) & (points > threshold)
    rows = []
    for event in events:
        a, b = int(event["start_index"]), int(event["end_exclusive"])
        hits = np.flatnonzero(alarm[a:b]); first = a+int(hits[0]) if len(hits) else None
        duration = int(event["label_duration_points"])
        rows.append(dict(record=event["record"], attack_id=event["attack_id"],
            start_index=a, end_exclusive=b, duration=duration, detected=first is not None,
            first_positive=first, native_available_at=first, native_timely=first is not None,
            valid_points=int(np.isfinite(points[a:b]).sum()), event_coverage=float(alarm[a:b].sum()/duration),
            P1_scope=event.get("P1_scope", "unknown")))
    return rows


def report_events(report, threshold, segments, events):
    q = report["q"]; alarm = report["score"] > threshold
    episodes = report_episodes(report, threshold, segments)
    rows = []
    for event in events:
        a, b = int(event["start_index"]), int(event["end_exclusive"])
        opportunities = (q >= a) & (q < b)
        hits = np.flatnonzero(opportunities & alarm); first = int(hits[0]) if len(hits) else None
        rows.append(dict(record=event["record"], attack_id=event["attack_id"], start_index=a,
            end_exclusive=b, clock_possible=bool(opportunities.any()), reports_in_event=int(opportunities.sum()),
            timely=first is not None, first_report=int(q[first]) if first is not None else None,
            first_report_partial=bool(not report["complete_report"][first]) if first is not None else False,
            new_episode_in_event=any(a <= left < b for left, _ in episodes),
            held_alarm_event_fraction=sum(max(0,min(b,right)-max(a,left)) for left,right in episodes)/int(event["label_duration_points"])))
    return rows


def fit_normal(data_dir, output, threads=2):
    import joblib
    from sklearn.ensemble import IsolationForest

    data_dir, output = Path(data_dir), Path(output)
    manifest = load_manifest(data_dir)
    arrays = {record:load_prepared(data_dir, manifest, record) for record in NORMAL_RUNS}
    fit = np.concatenate([arrays[record][0][a:b] for record in NORMAL_RUNS
                          for a,b in split_segments(manifest, record, "fit")])
    if len(fit) < 256:
        raise ValueError("at least256 fit rows are required for the frozen max_samples")
    output.mkdir(parents=True, exist_ok=False)
    write_json(output/"status.json", dict(status="RUNNING", stage="normal_fit"))
    artifacts, candidates, validation_rows = [], [], []
    common_counts = None
    try:
        for seed in SEEDS:
            folder = output/str(seed); folder.mkdir()
            start = time.perf_counter()
            model = IsolationForest(n_estimators=300, max_samples=256, contamination="auto", max_features=1.,
                                    bootstrap=False, random_state=seed, n_jobs=threads).fit(fit)
            fit_seconds = time.perf_counter()-start
            joblib.dump(model, folder/"model.joblib")
            normal, products = {}, []
            for record in NORMAL_RUNS:
                values, timestamps = arrays[record]
                for split in ("validation", "calibration"):
                    segments = split_segments(manifest, record, split)
                    points = score_points(model, values, segments)
                    reports = {cadence:release_scores(points, segments, cadence) for cadence in CADENCES}
                    normal[record,split] = (points, reports)
                    products.extend(persist_scores(folder, record, split, points, reports, timestamps))
            calibration = np.concatenate([normal[record,"calibration"][0][np.isfinite(normal[record,"calibration"][0])]
                                          for record in NORMAL_RUNS])
            report_calibration = {str(cadence):calibration_diagnostics(
                {record:normal[record,"calibration"][1][cadence] for record in NORMAL_RUNS},
                {record:split_segments(manifest,record,"calibration") for record in NORMAL_RUNS}) for cadence in CADENCES}
            if any(item["complete_reports"] == 0 for item in report_calibration.values()):
                raise ValueError("at least one complete calibration release per cadence is required")
            counts = {cadence:item["complete_reports"] for cadence,item in report_calibration.items()}
            if common_counts is not None and common_counts != counts:
                raise ValueError("E-only seed calibration support differs")
            common_counts = counts
            primary = choose_primary_quantile([item["complete_reports"] for item in report_calibration.values()])
            limit = quantile(calibration,.99)
            metadata = dict(seed=seed, input="E_only", columns=list(CONTROLLER_COLUMNS), length=LENGTH,
                fit_rows=len(fit), fit_seconds=fit_seconds, model_sha256=sha256(folder/"model.joblib"),
                parameters={key:model.get_params()[key] for key in ("n_estimators","max_samples","contamination","max_features","bootstrap","random_state")},
                point_threshold=limit, point_quantile=.99, reports=report_calibration, primary=primary,
                normal_products=products, score="negative score_samples; contemporaneous three-field observation",
                no_hyperparameter_selection=True, no_target_localization=True)
            write_json(folder/"fit.json",metadata)
            candidates.append(dict(seed=seed, path=str(seed), fit_sha256=sha256(folder/"fit.json"), model_sha256=metadata["model_sha256"]))
            for record in NORMAL_RUNS:
                for split in ("validation","calibration"):
                    points = normal[record,split][0]; valid = np.isfinite(points)
                    validation_rows.append(dict(seed=seed, record=record, split=split,
                        points=int(valid.sum()), mean_score=float(points[valid].mean()),
                        point_threshold=limit, point_fpr=float((points[valid]>limit).mean()),
                        used_for_model_selection=False, used_for_threshold=split=="calibration"))
            for name in ("model.joblib","fit.json"):
                artifacts.append(dict(path=f"{seed}/{name}",sha256=sha256(folder/name)))
            artifacts.extend(dict(path=f"{seed}/{item['path']}",sha256=item["sha256"]) for item in products)
        write_csv(output/"normal_metrics.csv",validation_rows)
        artifacts.append(dict(path="normal_metrics.csv",sha256=sha256(output/"normal_metrics.csv")))
        result = dict(status="COMPLETED", stage="NORMAL_ONLY_FIT", length=LENGTH, seeds=list(SEEDS),
            columns=list(CONTROLLER_COLUMNS), data_manifest_sha256=sha256(data_dir/"manifest.json"),
            source_sha256=sources(), artifacts=artifacts, candidates=candidates,
            complete_calibration_reports=common_counts,
            training_records=list(NORMAL_RUNS), attack_features_read=False, attack_labels_read=False)
        write_json(output/"normal_fit_manifest.json",result)
        write_json(output/"status.json",dict(status="COMPLETED",stage="normal_fit",manifest_sha256=sha256(output/"normal_fit_manifest.json")))
        return result
    except BaseException:
        write_json(output/"status.json",dict(status="FAILED",stage="normal_fit",traceback=traceback.format_exc()))
        raise


def validate_fit(data_dir, fit_dir):
    fit_dir = Path(fit_dir)
    result = json.loads((fit_dir/"normal_fit_manifest.json").read_text())
    if result.get("status") != "COMPLETED" or result.get("seeds") != list(SEEDS) or result.get("length") != LENGTH:
        raise ValueError("E-only normal fit is incomplete or has another contract")
    if result["data_manifest_sha256"] != sha256(Path(data_dir)/"manifest.json") or result["source_sha256"] != sources():
        raise ValueError("E-only data or sources changed after normal fit")
    for item in result["artifacts"]:
        if sha256(fit_dir/item["path"]) != item["sha256"]:
            raise ValueError("E-only normal artifact changed")
    return result


def attack(data_dir, fit_dir, package_receipt, output):
    import joblib

    # Gate precedes prepared-data loading, model deserialization, or test access.
    gate = package_gate(package_receipt)
    data_dir, fit_dir, output = Path(data_dir), Path(fit_dir), Path(output)
    fitted = validate_fit(data_dir, fit_dir)
    manifest = load_manifest(data_dir)
    output.mkdir(parents=True,exist_ok=False)
    write_json(output/"status.json",dict(status="RUNNING",stage="prediction",main_package=gate))
    try:
        arrays = {record:load_prepared(data_dir,manifest,record) for record in EVALUATION_RUNS}
        predictions, products = {}, []
        for candidate in fitted["candidates"]:
            seed = candidate["seed"]; folder = output/str(seed); folder.mkdir()
            model = joblib.load(fit_dir/candidate["path"]/"model.joblib")
            for record in EVALUATION_RUNS:
                values,timestamps = arrays[record]; segments=split_segments(manifest,record,"evaluation")
                started=time.perf_counter(); points=score_points(model,values,segments)
                elapsed=time.perf_counter()-started
                reports={cadence:release_scores(points,segments,cadence) for cadence in CADENCES}
                predictions[seed,record]=(points,reports,elapsed)
                products.extend(dict(seed=seed,record=record,path=f"{seed}/{item['path']}",sha256=item["sha256"])
                                for item in persist_scores(folder,record,"evaluation",points,reports,timestamps))
        write_json(output/"prediction_manifest.json",dict(status="COMPLETED",products=products,
            all_three_seeds_both_attack_records_saved=True,labels_read=False,main_package=gate,
            normal_fit_manifest_sha256=sha256(fit_dir/"normal_fit_manifest.json")))
        # Every test prediction now exists; evaluation may open labels/events.
        events_path=authenticate(data_dir,manifest,"events.csv")
        with events_path.open() as stream: events=list(csv.DictReader(stream))
        if len(events)!=52 or len({event["attack_id"] for event in events})!=52 or any(
                sum(event["record"]==record for event in events)!=count for record,count in (("test1",14),("test2",38))):
            raise ValueError("frozen all52 event population is required")
        labels={}
        for record in ("test1","test2"):
            truth=np.load(authenticate(data_dir,manifest,f"{record}/labels.npy"),allow_pickle=False)
            if truth.shape!=(len(arrays[record][0]),) or not np.isin(truth,[0,1]).all():
                raise ValueError("E-only labels must be binary and align with prepared timestamps")
            labels[record]=truth.astype(bool)
        cells,point_rows,report_rows,report_cell_rows=[],[],[],[]
        for candidate in fitted["candidates"]:
            seed=candidate["seed"]; meta=json.loads((fit_dir/candidate["path"]/"fit.json").read_text())
            for record in EVALUATION_RUNS:
                points,reports,elapsed=predictions[seed,record]; valid=np.isfinite(points)
                truth=labels.get(record,np.zeros(len(points),bool)); selected=[event for event in events if event["record"]==record]
                segments=split_segments(manifest,record,"evaluation")
                own=point_events(points,meta["point_threshold"],selected)
                point_rows.extend(dict(seed=seed,**row) for row in own)
                cells.append(dict(seed=seed,record=record,input="E_only",**point_metrics(truth[valid],points[valid],meta["point_threshold"]),
                    **point_burden(points,meta["point_threshold"],segments,truth),events=len(selected),
                    detected=sum(row["detected"] for row in own),native_timely=sum(row["native_timely"] for row in own),
                    scoring_seconds=elapsed,score_access="contemporaneous E-only inputs; common offline point support"))
                for cadence,report in reports.items():
                    operating=[("point_q99",None,meta["point_threshold"])] + [("report",row["quantile"],row["threshold"])
                        for row in meta["reports"][str(cadence)]["operating_points"]]
                    for kind,p,threshold in operating:
                        identity=dict(seed=seed,cadence=cadence,threshold_kind=kind,quantile=p,
                            primary=kind=="report" and p==meta["primary"]["primary_quantile"])
                        outcome=report_events(report,threshold,segments,selected)
                        report_rows.extend(dict(**identity,**row) for row in outcome)
                        report_cell_rows.append(dict(**identity,record=record,input="E_only",threshold=threshold,
                            **report_burden(report,threshold,segments,truth),events=len(selected),
                            timely_events=sum(row["timely"] for row in outcome),clock_possible_events=sum(row["clock_possible"] for row in outcome)))
        tables=dict(point_metrics=cells,point_events=point_rows,report_metrics=report_cell_rows,report_events=report_rows)
        for name,rows in tables.items():write_csv(output/f"{name}.csv",rows)
        equal=[dict(seed=seed,ap=float(np.mean([row["ap"] for row in cells if row["seed"]==seed and row["record"].startswith("test")]))) for seed in SEEDS]
        summary=dict(equal_record_ap_by_seed=equal,mean=float(np.mean([row["ap"] for row in equal])),
                     sample_sd=float(np.std([row["ap"] for row in equal],ddof=1)),
                     interpretation="Predictive utility of E alone; not a causal effect or a target-residual localization result")
        write_json(output/"summary.json",summary)
        receipt=dict(status="COMPLETED",main_package=gate,normal_fit_manifest_sha256=sha256(fit_dir/"normal_fit_manifest.json"),
            data_manifest_sha256=sha256(data_dir/"manifest.json"),source_sha256=sources(),expected_events=52,
            all_predictions_precede_label_load=True,prediction_manifest_sha256=sha256(output/"prediction_manifest.json"),
            table_sha256={name:sha256(output/f"{name}.csv") for name in tables},summary_sha256=sha256(output/"summary.json"))
        write_json(output/"evaluation_receipt.json",receipt)
        write_json(output/"status.json",dict(status="COMPLETED",stage="evaluation",receipt_sha256=sha256(output/"evaluation_receipt.json")))
        return receipt
    except BaseException:
        write_json(output/"status.json",dict(status="FAILED",traceback=traceback.format_exc()))
        raise


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    commands=parser.add_subparsers(dest="command",required=True)
    normal=commands.add_parser("fit-normal"); normal.add_argument("--data-dir",type=Path,required=True)
    normal.add_argument("--out",type=Path,required=True); normal.add_argument("--threads",type=int,default=2)
    test=commands.add_parser("attack"); test.add_argument("--data-dir",type=Path,required=True)
    test.add_argument("--fit-dir",type=Path,required=True); test.add_argument("--main-package-receipt",type=Path,required=True)
    test.add_argument("--out",type=Path,required=True)
    args=parser.parse_args()
    if args.command=="fit-normal":fit_normal(args.data_dir,args.out,args.threads)
    else:attack(args.data_dir,args.fit_dir,args.main_package_receipt,args.out)


if __name__=="__main__":main()
