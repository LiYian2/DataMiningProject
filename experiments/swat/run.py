"""SWaT reproduction: unchanged upstream CATCH training, explicit sklearn baselines.

Run on a Slurm compute node. See README.md for the two evaluation protocols.
"""
import argparse
import hashlib
import importlib
import importlib.metadata
import json
import os
from pathlib import Path
import pickle
import resource
import shlex
import subprocess
import sys
import time
import traceback

from provenance import read_provenance

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.metrics import precision_recall_fscore_support
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "CATCH"))
PROTOCOL = json.loads((Path(__file__).parent / "protocol.json").read_text())
CACHE = ROOT / ".cache/swat"


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def runs(binary):
    """Half-open contiguous positive intervals; no label-dependent alarm merging."""
    edges = np.diff(np.r_[False, np.asarray(binary, dtype=bool), False].astype(int))
    return list(zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)))


def metrics(y, scores, predictions):
    y = np.asarray(y, dtype=int)
    scores = np.asarray(scores)
    pred = np.asarray(predictions, dtype=bool)
    assert y.shape == scores.shape == pred.shape and np.isfinite(scores).all()
    precision, recall, f1, _ = precision_recall_fscore_support(
        y, pred, average="binary", zero_division=0)
    events = runs(y)
    hits = sum(bool(pred[start:end].any()) for start, end in events)
    false_episodes = sum(not y[start:end].any() for start, end in runs(pred))
    normal_hours = (y == 0).sum() * PROTOCOL["sample_period_seconds_assumption"] / 3600
    return {
        "average_precision": float(average_precision_score(y, scores)),
        "roc_auc": float(roc_auc_score(y, scores)),
        "precision": float(precision), "recall": float(recall), "f1": float(f1),
        "normal_point_fpr": float(pred[y == 0].mean()),
        "label_runs": len(events), "detected_label_runs": hits,
        "event_recall": hits / len(events) if events else None,
        "false_alarm_episodes": false_episodes,
        "false_alarm_episodes_per_normal_hour": false_episodes / normal_hours,
        "n_evaluated": len(y), "positive_points": int(y.sum()),
    }


def prepare():
    """Audit the long table before using the official block-to-wide conversion."""
    from ts_benchmark.data.utils import process_data_df
    CACHE.mkdir(parents=True, exist_ok=True)
    source = ROOT / "dataset/anomaly_detect/data" / PROTOCOL["dataset"]
    digest = sha256(source)
    raw = pd.read_csv(source)
    assert list(raw.columns) == ["date", "data", "cols"]
    groups = raw["cols"].unique().tolist()
    assert len(groups) == 52 and groups[-1] == "label"
    n = 944919
    for j, name in enumerate(groups):
        block = raw.iloc[j*n:(j+1)*n]
        assert len(block) == n and block["cols"].eq(name).all()
        assert np.array_equal(block["date"].to_numpy(), np.arange(1, n+1))
    assert len(raw) == n * 52 and not raw.isna().any().any()
    frame = process_data_df(raw).reset_index(drop=True)
    del raw
    x = frame.drop(columns="label").to_numpy()
    label_values = frame["label"].to_numpy()
    assert set(np.unique(label_values)) == {0, 1}
    y = label_values.astype(np.uint8)
    assert np.isfinite(x).all() and not y[:PROTOCOL["train_end"]].any()
    np.save(CACHE / "features.npy", x)
    np.save(CACHE / "labels.npy", y)
    fit = x[:PROTOCOL["fit_end"]]
    manifest = {
        "source": str(source), "sha256": digest, "source_bytes": source.stat().st_size,
        "shape": list(x.shape), "columns": list(frame.columns[:-1]),
        "constant_fit_columns": [name for name, std in zip(frame.columns[:-1], fit.std(0)) if std == 0],
        "train_positive_points": int(y[:PROTOCOL["train_end"]].sum()),
        "test_positive_points": int(y[PROTOCOL["train_end"]:].sum()),
        "test_label_runs": len(runs(y[PROTOCOL["train_end"]:])),
        "protocol": PROTOCOL,
        "time_note": "CSV date is an integer index, not original wall-clock timestamps. 1 Hz assumed for hourly rates; label runs are not verified attack IDs.",
    }
    write_json(CACHE / "manifest.json", manifest)
    print(json.dumps(manifest, indent=2), flush=True)


def upstream_config(profile):
    path = ROOT / f"CATCH/scripts/multivariate_detection/detect_{profile}/SWAT_script/CATCH.sh"
    tokens = shlex.split(path.read_text())
    config = json.loads(tokens[tokens.index("--model-hyper-params") + 1])
    return path, config


def baseline_scores(model, x, reconstruction=False):
    outputs = []
    for start in range(0, len(x), 16384):
        batch = x[start:start + 16384]
        if reconstruction:
            residual = batch - model.inverse_transform(model.transform(batch))
            outputs.append(np.mean(residual ** 2, axis=1))
        else:
            outputs.append(-model.score_samples(batch))
    return np.concatenate(outputs)


def run(args):
    import torch
    from ts_benchmark.utils.random_utils import fix_random_seed
    out = ROOT / "results/swat" / ("pilot" if args.pilot else "full") / f"{args.model}-{args.seed}"
    out.mkdir(parents=True, exist_ok=False)  # Never overwrite a completed or failed run.
    write_json(out / "status.json", {"status": "RUNNING", "job_id": os.environ.get("SLURM_JOB_ID")})
    start = time.perf_counter()
    try:
        threads = int(os.environ.get("SLURM_CPUS_PER_TASK", "4"))
        torch.set_num_threads(threads)
        fix_random_seed(args.seed)  # Same function and default seed as upstream.
        manifest = json.loads((CACHE / "manifest.json").read_text())
        data = np.load(CACHE / "features.npy", mmap_mode="r")
        labels = np.load(CACHE / "labels.npy", mmap_mode="r")
        train_end, fit_end = PROTOCOL["train_end"], PROTOCOL["fit_end"]
        if args.pilot:
            train_end, fit_end = 12000, 9600
        train = pd.DataFrame(data[:train_end], columns=manifest["columns"])
        test_start = PROTOCOL["train_end"]
        if args.pilot:
            first_attack = int(np.flatnonzero(labels[test_start:])[0])
            test_start += max(0, first_attack - 2048)
        test = pd.DataFrame(data[test_start:test_start + 8192] if args.pilot else data[test_start:],
                            columns=manifest["columns"])
        calibration = train.iloc[fit_end:]
        common_n = 6144 if args.pilot else PROTOCOL["test_evaluation_length"]
        cal_n = 2048 if args.pilot else PROTOCOL["calibration_end"] - fit_end
        provenance = read_provenance()
        metadata = {
            "model": args.model, "seed": args.seed, "pilot": args.pilot,
            "dataset_sha256": manifest["sha256"], "protocol": PROTOCOL,
            "python": sys.version, "job_id": os.environ.get("SLURM_JOB_ID"),
            "versions": {name: importlib.metadata.version(name) for name in
                         ["torch", "numpy", "pandas", "scikit-learn", "scipy"]},
            "upstream_commit": provenance["commit"],
        }
        (out / "upstream.patch").write_text(provenance["patch"])
        write_json(out / "upstream_source_sha256.json", provenance["source_sha256"])
        (out / "run.py").write_text(Path(__file__).read_text())
        write_json(out / "data_manifest.json", manifest)
        is_catch = args.model.startswith("catch")
        published = None
        fit_start = time.perf_counter()
        if is_catch:
            assert torch.cuda.is_available(), "CATCH requires a Slurm GPU allocation"
            torch.cuda.reset_peak_memory_stats()
            profile = args.model.split("-")[1]
            script, config = upstream_config(profile)
            if args.pilot:
                config["num_epochs"] = 1
            metadata["upstream_script"] = str(script.relative_to(ROOT))
            metadata["upstream_script_sha256"] = sha256(script)
            metadata["gpu"] = torch.cuda.get_device_name(0)
            module = importlib.import_module("ts_benchmark.baselines.catch.CATCH")
            original_stopping = module.EarlyStopping

            class RecordedStopping(original_stopping):
                """Persist the same selected state; do not alter optimization or selection."""
                def __call__(self, val_loss, model):
                    super().__call__(val_loss, model)
                    with (out / "validation.jsonl").open("a") as stream:
                        stream.write(json.dumps({"loss": float(val_loss), "best": float(self.val_loss_min)}) + "\n")

                def save_checkpoint(self, val_loss, model):
                    super().save_checkpoint(val_loss, model)
                    torch.save(self.check_point, out / "checkpoint.pt")

            module.EarlyStopping = RecordedStopping
            model = module.CATCH(**config)
            metadata["hyperparameters"] = vars(model.config).copy()
            write_json(out / "metadata.json", metadata)
            model.detect_fit(train, None)
            fit_seconds = time.perf_counter() - fit_start
            with (out / "scaler.pkl").open("wb") as stream:
                pickle.dump(model.scaler, stream)
            metadata["hyperparameters"] = vars(model.config).copy()
            torch.save({"cpu": torch.get_rng_state(), "cuda": torch.cuda.get_rng_state_all()}, out / "inference_rng.pt")
            inference_start = time.perf_counter()
            if profile == "score":
                scores, _ = model.detect_score(test)
                paper_scores = np.pad(scores, (0, len(test) - len(scores)))
                published = {"roc_auc": float(roc_auc_score(labels[test_start:test_start+len(test)], paper_scores)),
                             "average_precision": float(average_precision_score(labels[test_start:test_start+len(test)], paper_scores))}
            else:
                predictions, scores = model.detect_label(test)
                from ts_benchmark.evaluation.metrics.classification_metrics_label import affiliation_f, f_score
                paper_pred = np.pad(predictions[3.0], (0, len(test) - len(scores)))
                actual = np.array(labels[test_start:test_start+len(test)])
                published = {"affiliation_f1": float(affiliation_f(actual, paper_pred)),
                             "f1": float(f_score(actual, paper_pred)), "anomaly_ratio_percent": 3.0}
                np.save(out / "published_predictions.npy", paper_pred)
            inference_seconds = time.perf_counter() - inference_start
            published["zero_padded_tail_points"] = len(test) - len(scores)
            np.save(out / "test_scores.npy", scores)
            write_json(out / "published_metrics.json", published)
            calibration_start = time.perf_counter()
            cal_scores, _ = model.detect_score(calibration)
            calibration_seconds = time.perf_counter() - calibration_start
            metadata["peak_gpu_allocated_bytes"] = torch.cuda.max_memory_allocated()
        else:
            scaler = StandardScaler().fit(train.iloc[:fit_end])
            xfit = scaler.transform(train.iloc[:fit_end])
            if args.model == "pca":
                model = PCA(**PROTOCOL["pca"]).fit(xfit)
                metadata["retained_components"] = int(model.n_components_)
                metadata["hyperparameters"] = PROTOCOL["pca"]
            else:
                model = IsolationForest(**PROTOCOL["isolation_forest"], random_state=args.seed,
                                        n_jobs=threads).fit(xfit)
                metadata["hyperparameters"] = PROTOCOL["isolation_forest"]
            fit_seconds = time.perf_counter() - fit_start
            with (out / "model.pkl").open("wb") as stream:
                pickle.dump({"scaler": scaler, "model": model}, stream)
            inference_start = time.perf_counter()
            scores = baseline_scores(model, scaler.transform(test), args.model == "pca")
            inference_seconds = time.perf_counter() - inference_start
            calibration_start = time.perf_counter()
            cal_scores = baseline_scores(model, scaler.transform(calibration), args.model == "pca")
            calibration_seconds = time.perf_counter() - calibration_start
            np.save(out / "test_scores.npy", scores)
        assert len(scores) >= common_n and len(cal_scores) >= cal_n
        assert np.isfinite(scores).all() and np.isfinite(cal_scores).all()
        threshold = float(np.quantile(cal_scores[:cal_n], 1-PROTOCOL["validation_false_positive_rate"]))
        y = labels[test_start:test_start+common_n]
        shared_scores = scores[:common_n]
        frozen_pred = shared_scores > threshold
        result = metrics(y, shared_scores, frozen_pred)
        result.update({"threshold": threshold, "validation_fpr": float((cal_scores[:cal_n] > threshold).mean()),
                       "fit_seconds": fit_seconds, "inference_seconds": inference_seconds,
                       "calibration_seconds": calibration_seconds, "published": published})
        np.save(out / "calibration_scores.npy", cal_scores)
        event_rows = []
        for number, (left, right) in enumerate(runs(y), 1):
            event_rows.append({"label_run_id": number, "test_start_index": int(left), "test_end_index_exclusive": int(right),
                               "length": int(right-left), "detected": bool(frozen_pred[left:right].any()),
                               "fraction_flagged": float(frozen_pred[left:right].mean()),
                               "mean_score": float(shared_scores[left:right].mean())})
        pd.DataFrame(event_rows).to_csv(out / "events.csv", index=False)
        metadata["peak_host_rss_kib"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        write_json(out / "metadata.json", metadata)
        write_json(out / "metrics.json", result)
        write_json(out / "status.json", {"status": "COMPLETED", "elapsed_seconds": time.perf_counter()-start})
        print(json.dumps(result, indent=2), flush=True)
    except Exception:
        write_json(out / "status.json", {"status": "FAILED", "traceback": traceback.format_exc()})
        raise


def summarize():
    expected = [f"catch-{profile}-{seed}" for profile in ("score", "label") for seed in PROTOCOL["seeds"]]
    expected += ["pca-2021"] + [f"iforest-{seed}" for seed in PROTOCOL["seeds"]]
    states = {}
    for name in expected:
        status = ROOT / "results/swat/full" / name / "status.json"
        states[name] = json.loads(status.read_text())["status"] if status.exists() else "NOT_STARTED"
    write_json(ROOT / "results/swat/completion.json", {
        "complete": all(value == "COMPLETED" for value in states.values()), "runs": states})
    rows = []
    published_rows = []
    for path in sorted((ROOT / "results/swat/full").glob("*/metrics.json")):
        meta = json.loads((path.parent / "metadata.json").read_text())
        result = json.loads(path.read_text())
        published = result.pop("published")
        if published:
            published_rows.append({"model": meta["model"], "seed": meta["seed"], **published})
        rows.append({"model": meta["model"], "seed": meta["seed"], **result})
    if not rows:
        print("No completed full runs yet.")
        return
    frame = pd.DataFrame(rows)
    frame.to_csv(ROOT / "results/swat/per_seed.csv", index=False)
    measures = ["average_precision", "roc_auc", "f1", "event_recall", "false_alarm_episodes_per_normal_hour", "fit_seconds"]
    summary = frame.groupby("model")[measures].agg(["mean", "std", "count"])
    summary.to_csv(ROOT / "results/swat/summary.csv")
    if published_rows:
        pd.DataFrame(published_rows).to_csv(ROOT / "results/swat/published_protocol.csv", index=False)
    plot_results(frame)
    print(frame.to_string(index=False))


def plot_results(frame):
    """Comparable support and frozen thresholds; show incomplete run counts explicitly."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.metrics import precision_recall_curve

    model_names = {"pca": "PCA reconstruction", "iforest": "Isolation Forest",
                   "catch-score": "CATCH / score config", "catch-label": "CATCH / label config"}
    colors = {"pca": "#626B73", "iforest": "#D17B20", "catch-score": "#1976A3", "catch-label": "#498D56"}
    present = [name for name in model_names if name in set(frame.model)]
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.8), layout="constrained")
    y = np.load(CACHE / "labels.npy", mmap_mode="r")[PROTOCOL["train_end"]:][:PROTOCOL["test_evaluation_length"]]
    for name in present:
        one = frame[frame.model == name]
        count = len(one)
        label = f"{model_names[name]} (n={count})"
        for ax, column in zip(axes[:2], ["average_precision", "normal_point_fpr"]):
            values = one[column].to_numpy()
            ax.bar(label, values.mean(), color=colors[name], alpha=0.85,
                   yerr=values.std(ddof=1) if count > 1 else 0, capsize=4)
        seed = int(one.seed.min())
        scores = np.load(ROOT / f"results/swat/full/{name}-{seed}/test_scores.npy")[:len(y)]
        precision, recall, _ = precision_recall_curve(y, scores)
        stride = max(1, len(recall) // 3000)
        axes[2].plot(recall[::stride], precision[::stride], color=colors[name], label=model_names[name])
    axes[0].set(title="Average precision", ylabel="AP", ylim=(0, 1))
    axes[1].set(title="Test normal-point false-positive rate", ylabel="Fraction of normal points flagged", ylim=(0, 1))
    axes[1].axhline(0.01, color="black", linestyle="--", linewidth=1, label="Validation target: 1%")
    axes[1].legend(fontsize=8)
    for ax in axes[:2]:
        ax.tick_params(axis="x", rotation=25, labelsize=8)
    axes[2].axhline(y.mean(), color="gray", linestyle="--", linewidth=1, label="Prevalence")
    axes[2].set(title="Precision–recall (first available seed)", xlabel="Recall", ylabel="Precision", xlim=(0, 1), ylim=(0, 1))
    axes[2].legend(fontsize=8)
    for ax in axes:
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", alpha=0.18)
        ax.set_axisbelow(True)
    state = "Complete" if len(frame) == 10 else f"Partial: {len(frame)}/10 runs completed"
    fig.suptitle(f"SWaT — {state}; common test prefix: 448,512 points\n"
                 "Normal-validation thresholds; no point adjustment. Bars: mean ± sample SD (where n > 1).", fontsize=11)
    fig.savefig(ROOT / "results/swat/comparison.png", dpi=180)
    fig.savefig(ROOT / "results/swat/comparison.pdf")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["prepare", "run", "summarize"])
    parser.add_argument("--model", choices=["catch-score", "catch-label", "pca", "iforest"])
    parser.add_argument("--seed", type=int, default=2021)
    parser.add_argument("--pilot", action="store_true")
    args = parser.parse_args()
    if args.command == "prepare":
        prepare()
    elif args.command == "run":
        if args.model is None:
            parser.error("run requires --model")
        run(args)
    else:
        summarize()
