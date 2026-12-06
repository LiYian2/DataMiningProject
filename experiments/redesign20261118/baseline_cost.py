"""Normal-only latency of the thirteen already-fitted PCA/IF/LOO baselines.

One cached physical-unit window -> original fit-scaler/view -> native point
scores -> max over the last R points and trailing64 target ranks when available.
The imposed window is a reporting benchmark, not baseline history or availability.
CSV reading, timestamp joins, model loading and all hashing are setup work.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import resource
import socket
import time

import joblib
import numpy as np
import torch
from threadpoolctl import threadpool_info, threadpool_limits

try:
    from . import cost
    from .data import load_manifest, load_view, split_segments, window_starts, sha256
    from .evaluate import _baseline_scores, stable_order
except ImportError:
    import cost
    from data import load_manifest, load_view, split_segments, window_starts, sha256
    from evaluate import _baseline_scores, stable_order

HERE = Path(__file__).resolve().parent
SEEDS = (2021, 3021, 4021)
VIEWS = ("B", "controller", "copy")
EXPECTED = {f"{kind}-{view}-{seed}": (kind, view, seed) for view in VIEWS
            for kind, seed in [("pca", 0), *[("iforest", seed) for seed in SEEDS]]} | {"loo-B-0": ("loo", "B", 0)}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read(path):
    return json.loads(Path(path).read_text())


def digest_array(array):
    value = np.ascontiguousarray(array)
    header = json.dumps({"shape": list(value.shape), "dtype": str(value.dtype)}, sort_keys=True).encode()
    return hashlib.sha256(header + value.tobytes()).hexdigest()


def write_json(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def write_csv(path, rows):
    with Path(path).open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def selected_windows(manifest, length, measurements):
    """Exactly cost.py's fixed nonoverlap-plus-tail validation-list selection."""
    windows = [(record, int(start)) for record in ("train1", "train2")
               for start in window_starts(split_segments(manifest, record, "validation"), length)]
    require(measurements >= 1 and len(windows) >= measurements, "fewer validation windows than requested measurements")
    indices = np.linspace(0, len(windows)-1, measurements, dtype=int)
    return windows, [windows[index] for index in indices]


def load_catalog(folder, data_sha, length, candidates=None):
    folder = Path(folder)
    manifest_path = folder / "baseline_fit_manifest.json"
    manifest = read(manifest_path)
    require(manifest["length"] == length and manifest["data_manifest_sha256"] == data_sha,
            "baseline fit used a different selected length or prepared data identity")
    require(manifest.get("attack_performance_read") is False, "baseline fit is not certified normal-only")
    entries = manifest["candidates"]
    require(len(entries) == 13 and {row["id"] for row in entries} == set(EXPECTED),
            "require all original thirteen PCA3/IF9/LOO1 fitted identities")
    selected = set(EXPECTED if candidates is None else candidates)
    require(bool(selected) and selected <= set(EXPECTED), "unknown or empty requested baseline set")
    verified = []
    for row in entries:
        identifier = row["id"]
        kind, view, seed = EXPECTED[identifier]
        require((row["kind"], row["input"], row["seed"]) == (kind, view, seed), "baseline catalog identity differs")
        model_path, fit_path = folder / identifier / "model.joblib", folder / identifier / "fit.json"
        require(sha256(model_path) == row["model_sha256"] and sha256(fit_path) == row["fit_sha256"],
                "fitted baseline bytes changed since the normal-only fit manifest")
        fit = read(fit_path)
        require((fit["id"], fit["kind"], fit["input"], fit["seed"], fit["length"]) ==
                (identifier, kind, view, seed, length), "baseline fit receipt identity differs")
        require(fit["model_sha256"] == row["model_sha256"], "baseline checkpoint hash differs from fit receipt")
        if identifier in selected:
            verified.append(dict(entry=row, fit=fit, model_path=model_path, fit_path=fit_path))
    verified.sort(key=lambda item: item["entry"]["id"])
    return verified, dict(path=str(manifest_path.resolve()), sha256=sha256(manifest_path))


def training_cost(fit):
    seconds = fit.get("fit_seconds")
    if seconds is None:
        return dict(seconds=None, available=False, source="original fit receipt",
            note=("Original LOO fit/normal-alpha-selection timing was not recorded; unavailable, not estimated"
                  if fit.get("kind", "loo") == "loo" else
                  "Original estimator fitting timing was not recorded; unavailable, not estimated"))
    require(isinstance(seconds, (float, int)) and np.isfinite(seconds) and seconds >= 0,
            "invalid original baseline fit timing")
    return dict(seconds=float(seconds), available=True, source="original fit receipt",
        note="Original estimator construction/fit duration only; excludes fit-data assembly, normal scoring and calibration; not re-timed")


def readout(kind, model, scores, energy, cadence):
    scores = np.asarray(scores)
    require(scores.ndim == 1 and 1 <= cadence <= len(scores) and np.isfinite(scores).all(), "invalid baseline point scores")
    result = dict(report_score=float(scores[-cadence:].max()), rank_energy=None, rank_order=None,
                  fit_rms_rank_energy=None, fit_rms_rank_order=None, fit_rms_additional_readout_ms=None)
    if kind == "iforest":
        require(energy is None, "Isolation Forest must not acquire a target-residual ranking")
    else:
        require(energy is not None and energy.shape == (len(scores), 15) and np.isfinite(energy).all(),
                "invalid baseline per-target residual energies")
        rank = np.asarray(energy[-min(64, len(scores)):], dtype=np.float64).mean(0)
        result.update(rank_energy=rank, rank_order=stable_order(rank))
        if kind == "loo":
            extra_begin = time.perf_counter()
            scale2 = np.asarray(model["fit_rms2"], dtype=np.float64)
            require(scale2.shape == (15,) and np.isfinite(scale2).all() and np.all(scale2 > 0),
                    "LOO fit-RMS scale missing or invalid")
            normalized = rank / np.maximum(scale2, 1e-12)
            result.update(fit_rms_rank_energy=normalized, fit_rms_rank_order=stable_order(normalized))
            result["fit_rms_additional_readout_ms"] = (time.perf_counter()-extra_begin)*1000
    return result


def request(kind, model, raw, start, length, view, scaler, cadence):
    # Same four wall-clock boundaries as the neural unhooked cost measurement.
    # Hashing and serializing the resulting arrays happen after the timed return.
    begin = time.perf_counter()
    values = cost.preprocess(raw, start, length, view, scaler)[0]
    after_preprocessing = time.perf_counter()
    scores, energy = _baseline_scores(kind, model, values)
    after_scoring = time.perf_counter()
    result = readout(kind, model, scores, energy, cadence)
    finished = time.perf_counter()
    timing = dict(preprocessing_ms=(after_preprocessing-begin)*1000,
        inference_including_transfer_and_scoring_ms=(after_scoring-after_preprocessing)*1000,
        report_readout_ms=(finished-after_scoring)*1000, total_ms=(finished-begin)*1000,
        loo_fit_rms_additional_readout_ms=result["fit_rms_additional_readout_ms"])
    return timing, scores, energy, result


def profile_candidate(item, model, arrays, timestamps, scaler, selected, length, cadence, warmups):
    entry = item["entry"]
    kind, view = entry["kind"], entry["input"]
    def invoke(window):
        record, start = window
        return request(kind, model, arrays[record], start, length, view, scaler, cadence)
    for i in range(warmups):
        invoke(selected[i % len(selected)])
    rows = []
    for measurement, (record, start) in enumerate(selected):
        timing, scores, energy, result = invoke((record, start))
        row = dict(measurement=measurement, record=record, start=start,
            start_timestamp_ns=int(np.asarray(timestamps[record][start], dtype="datetime64[ns]").astype(np.int64)),
            **timing, report_score=result["report_score"], score_sha256=digest_array(scores),
            target_energy_sha256=None if energy is None else digest_array(energy),
            rank_order=json.dumps(None if result["rank_order"] is None else result["rank_order"].tolist()),
            fit_rms_rank_order=json.dumps(None if result["fit_rms_rank_order"] is None else result["fit_rms_rank_order"].tolist()))
        rows.append(row)
    return rows


def hardware():
    cpu = platform.processor()
    try:
        names = [line.split(":", 1)[1].strip() for line in Path("/proc/cpuinfo").read_text().splitlines()
                 if line.startswith("model name")]
        if names:
            cpu = names[0]
    except OSError:
        pass
    return dict(hostname=socket.gethostname(), cpu=cpu, device="cpu", os=platform.platform(),
        logical_cpus=os.cpu_count(), cpu_affinity=sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else None,
        slurm={name: os.environ.get(name) for name in ("SLURM_JOB_ID", "SLURM_JOB_NODELIST", "SLURM_CPUS_PER_TASK")},
        cuda_visible_devices=os.environ.get("CUDA_VISIBLE_DEVICES"))


def prepare_inputs(root, manifest, selected, views, length, raw_root):
    # One common physical controller32 cache supports all views; avoid rereading CSVs thirteen times.
    arrays, timestamps, scaler, identities = cost.load_inputs(root, manifest, "B", "raw", raw_root)
    require(scaler is not None and scaler["mean"].shape == (32,) and scaler["scale"].shape == (32,),
            "raw physical-unit preprocessing requires the original controller32 fit scaler")
    require(np.isfinite(scaler["mean"]).all() and np.isfinite(scaler["scale"]).all()
            and (scaler["scale"] > 0).all(), "invalid original fit scaler")
    for record in ("train1", "train2"):
        for view in views:
            name = f"{record}/{view}.npy"
            actual = sha256(root / name)
            require(actual == manifest["array_sha256"][name], f"prepared normal array changed: {name}")
            identities[name] = actual
        name = f"{record}/timestamps.npy"
        require(identities[name] == manifest["array_sha256"][name], "normal timestamp identity changed")
    selected_identity = []
    for record, start in selected:
        raw = np.asarray(arrays[record][start:start+length])
        require(raw.shape == (length, 32) and np.isfinite(raw).all(), "invalid cached physical-unit window")
        prepared_hashes = {}
        for view in views:
            # Audit before timing: the reused scaler/view path must reproduce the exact inputs used for fitting/scoring.
            transformed = cost.preprocess(arrays[record], start, length, view, scaler)[0]
            existing = load_view(root, record, view)[start:start+length]
            require(np.array_equal(transformed, existing), "raw preprocessing differs from the original prepared inputs")
            prepared_hashes[view] = digest_array(transformed)
        selected_identity.append(dict(record=record, start=start,
            start_timestamp_ns=int(np.asarray(timestamps[record][start], dtype="datetime64[ns]").astype(np.int64)),
            physical_window_sha256=digest_array(raw), prepared_window_sha256=prepared_hashes))
    return arrays, timestamps, scaler, identities, selected_identity


def run(args):
    require(args.length == 256, "this method-cost benchmark uses the selected common L=256")
    require(args.threads == 2, "formal baseline and neural cost comparison uses two CPU threads")
    require(args.warmups >= 1 and args.measurements >= 1, "positive warmup/measurement counts required")
    cadence = args.length if args.cadence is None else args.cadence
    require(1 <= cadence <= args.length, "cadence must lie within one physical window")
    root, baseline_dir, out = Path(args.data_dir), Path(args.baseline_dir), Path(args.out)
    require(not out.exists(), "cost outputs are immutable; use a new directory")
    out.mkdir(parents=True)
    torch.set_num_threads(args.threads)
    setup_start = time.perf_counter()
    try:
        manifest = load_manifest(root)
        data_sha = sha256(root / "manifest.json")
        verified, fit_manifest = load_catalog(baseline_dir, data_sha, args.length, args.candidate)
        windows, selected = selected_windows(manifest, args.length, args.measurements)
        views = sorted({item["entry"]["input"] for item in verified})
        authentication_end = time.perf_counter()
        arrays, timestamps, scaler, input_hashes, window_identities = prepare_inputs(root, manifest, selected,
            views, args.length, args.raw_root)
        input_end = time.perf_counter()
        model_load_times = {}
        models = {}
        for item in verified:
            start = time.perf_counter()
            models[item["entry"]["id"]] = joblib.load(item["model_path"])
            model_load_times[item["entry"]["id"]] = time.perf_counter()-start
        setup_end = time.perf_counter()
        setup = dict(total_seconds=setup_end-setup_start,
            receipt_and_model_hash_authentication_seconds=authentication_end-setup_start,
            raw_csv_cache_join_scaler_load_and_input_equivalence_seconds=input_end-authentication_end,
            fitted_model_deserialization_seconds=setup_end-input_end,
            model_load_seconds=model_load_times,
            scope="run-entry after Python module imports through authenticated raw-input cache and loaded fitted models",
            training_performed=False)
        source_hashes = {name:sha256(HERE / name) for name in ("baseline_cost.py", "BASELINE_COST_PROTOCOL.md", "cost.py", "evaluate.py", "data.py")}
        start_status = dict(status="RUNNING", normal_only=True, training_performed=False,
            data_manifest_sha256=data_sha, baseline_fit_manifest=fit_manifest, setup=setup)
        write_json(out / "status.json", start_status)
        load_before = list(os.getloadavg()) if hasattr(os, "getloadavg") else None
        candidates, table = [], []
        with threadpool_limits(limits=args.threads):
            pools = threadpool_info()
            # Preserve evaluate._baseline_scores' joblib behavior. In current sklearn,
            # IF score_samples deliberately uses default sequential scoring for a small batch.
            backend, configured_jobs = joblib.parallel.get_active_backend()
            backend_info = dict(name=type(backend).__name__, configured_n_jobs=configured_jobs,
                effective_default_n_jobs=joblib.effective_n_jobs(None), override_applied=False)
            for item in verified:
                entry, fit = item["entry"], item["fit"]
                identifier = entry["id"]
                model = models[identifier]
                rows = profile_candidate(item, model, arrays, timestamps, scaler, selected,
                    args.length, cadence, args.warmups)
                require(sha256(item["model_path"]) == entry["model_sha256"], "model artifact changed during benchmark")
                destination = out / identifier
                destination.mkdir()
                write_csv(destination / "measurements.csv", rows)
                ranks = (["target squared residual", "target fit-RMS normalized residual"] if entry["kind"] == "loo" else
                         ["target squared residual"] if entry["kind"] == "pca" else [])
                description = dict(id=identifier, **{key:entry[key] for key in ("kind", "input", "seed")},
                    normal_only=True, training_performed=False, historical_training_cost=training_cost(fit),
                    model_path=str(item["model_path"].resolve()), model_sha256=entry["model_sha256"],
                    fit_receipt_sha256=entry["fit_sha256"], model_bytes=item["model_path"].stat().st_size,
                    model_load_seconds=model_load_times[identifier],
                    fitted_model_n_jobs=getattr(model, "n_jobs", None),
                    retained_rank=fit.get("retained_rank"), ridge_alpha=fit.get("alpha"),
                    point_score_semantics="negative whole-input score_samples" if entry["kind"] == "iforest" else
                                          "mean squared reconstruction/prediction residual over the fixed fifteen targets",
                    target_ranking_available=entry["kind"] != "iforest", target_readouts=ranks,
                    target_rank_orders_per_request=len(ranks), extra_loo_fit_rms_readout_in_total=entry["kind"] == "loo",
                    main_uninstrumented=cost.summarize(rows), measurements_sha256=sha256(destination / "measurements.csv"))
                write_json(destination / "receipt.json", description)
                candidates.append(description | {"receipt_sha256":sha256(destination / "receipt.json")})
                summary = description["main_uninstrumented"]
                table.append(dict(id=identifier, kind=entry["kind"], input=entry["input"], seed=entry["seed"],
                    device="cpu", cpu_threads=args.threads, length=args.length, cadence=cadence,
                    measured_windows=args.measurements, warmups=args.warmups,
                    median_ms=summary["total_ms"]["median"], p95_ms=summary["total_ms"]["p95"], maximum_ms=summary["total_ms"]["maximum"],
                    preprocessing_median_ms=summary["preprocessing_ms"]["median"],
                    scoring_median_ms=summary["inference_including_transfer_and_scoring_ms"]["median"],
                    readout_median_ms=summary["report_readout_ms"]["median"],
                    loo_fit_rms_additional_readout_median_ms=summary.get("loo_fit_rms_additional_readout_ms", {}).get("median"),
                    target_ranking_available=description["target_ranking_available"],
                    historical_fit_seconds=description["historical_training_cost"]["seconds"],
                    fit_timing_available=description["historical_training_cost"]["available"]))
                print(json.dumps(dict(id=identifier, measured_windows=len(rows), latency_ms=summary["total_ms"])), flush=True)
        write_csv(out / "method_cost.csv", table)
        result = dict(status="COMPLETED", data_origin=manifest.get("data_origin", "official_hai"),
            normal_only=True, label_arrays_read=False, training_performed=False,
            length=args.length, cadence=cadence, physical_window_batch_size=1, point_rows_scored_per_request=args.length,
            targets=manifest["targets"], target_rank_trailing_points=64, input_stage="raw", device="cpu",
            measured_windows=args.measurements, warmups=args.warmups, full_validation_window_count=len(windows),
            window_selection=f"{args.measurements} equally spaced indices of cost.py's fixed full validation list",
            selected_windows=window_identities, records=["train1", "train2"], split="validation",
            scope="cached physical-unit window -> original fitted scaling/view -> native point scores -> max(lastR) and available trailing64 target ranks",
            baseline_native_score_availability="contemporaneous: a score at t uses only the input row at t",
            window_batch_is_model_history_requirement=False,
            window_batch_note="L-point batching is imposed only for the method-cost reporting comparison; it adds no baseline history need or delay to native evaluation",
            isolation_forest_target_ranking="unavailable; no target-residual attribution invented",
            return_to_host_ms=None, return_to_host_note="not applicable: preprocessing, inference and outputs already reside on CPU",
            comparison_to_neural="same fixed raw validation window, scaler/view boundary, lastR max, trailing64 target energy and stable raw ordering; formal neural scope additionally includes sampled draws/access views, device transfer and reconstruction",
            readout_scope_difference="LOO total also includes fit-RMS normalization and a second stable ordering; this additional stage is timed separately; IF has neither target ordering",
            excluded_setup=["CSV disk read", "timestamp join", "model loading", "source/data hashing", "artifact writes", "network/operator delay", "Python module imports"],
            setup=setup, baseline_fit_manifest=fit_manifest, data_manifest_sha256=data_sha,
            input_sha256=input_hashes, scaler_sha256=input_hashes["scaler_state.npz"], source_sha256=source_hashes,
            cpu_threads=args.threads, torch_cpu_threads=torch.get_num_threads(), numerical_threadpools=pools,
            joblib_scoring_backend=backend_info, hardware=hardware(),
            software={name:importlib.metadata.version(name) for name in ("numpy", "pandas", "scipy", "scikit-learn", "joblib", "threadpoolctl", "torch")} |
                     {"python":platform.python_version()},
            cpu_load_average_before=load_before, cpu_load_average_after=list(os.getloadavg()) if hasattr(os, "getloadavg") else None,
            process_peak_rss_kib_including_raw_setup=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            candidates=candidates, method_cost_table_sha256=sha256(out / "method_cost.csv"), wall_clock_end_ns=time.time_ns())
        write_json(out / "receipt.json", result)
        write_json(out / "status.json", dict(status="COMPLETED", receipt_sha256=sha256(out / "receipt.json"),
                                             candidates=len(candidates), normal_only=True, training_performed=False))
        return result
    except Exception:
        import traceback
        write_json(out / "status.json", dict(status="FAILED", normal_only=True, training_performed=False,
                                             traceback=traceback.format_exc()))
        raise


def self_test():
    import tempfile
    from types import SimpleNamespace
    from sklearn.decomposition import PCA
    from sklearn.ensemble import IsolationForest
    try:
        from .data import COLUMNS_BY_VIEW, TARGETS, COPY_INDICES
    except ImportError:
        from data import COLUMNS_BY_VIEW, TARGETS, COPY_INDICES
    rng = np.random.default_rng(20261118)
    raw = rng.normal(size=(768, 32))
    scaler = dict(mean=np.linspace(-1, 1, 32), scale=np.linspace(.5, 2, 32))
    controller = ((raw-scaler["mean"])/scaler["scale"]).astype(np.float32)
    base = controller[:, :29]
    copied = np.column_stack((base, base[:, COPY_INDICES]))
    for view, expected in (("B", base), ("controller", controller), ("copy", copied)):
        assert np.array_equal(cost.preprocess(raw, 3, 256, view, scaler)[0], expected[3:259])
    checks = 3
    scores = np.arange(256, dtype=np.float64)
    energy = np.tile(np.arange(15, dtype=np.float64), (256, 1))
    fit_rms2 = np.arange(1, 16, dtype=np.float64)
    reduced = readout("loo", {"fit_rms2":fit_rms2}, scores, energy, 128)
    assert reduced["report_score"] == 255 and np.array_equal(reduced["rank_order"], np.arange(14, -1, -1))
    assert np.allclose(reduced["fit_rms_rank_energy"], np.arange(15)/fit_rms2)
    assert np.array_equal(stable_order(np.ones(15)), np.arange(15))
    checks += 3
    assert readout("iforest", None, scores, None, 128)["rank_order"] is None
    assert training_cost({})["seconds"] is None and not training_cost({})["available"]
    checks += 2
    with tempfile.TemporaryDirectory(prefix="baseline-cost-fixture-") as temporary:
        root = Path(temporary)
        data_dir, baseline_dir = root / "prepared", root / "baselines"
        data_dir.mkdir(); baseline_dir.mkdir()
        physical, timestamps, identities = {}, {}, {}
        manifest = dict(data_origin="synthetic_fixture", targets=list(TARGETS),
            columns_by_view=COLUMNS_BY_VIEW, array_sha256={}, records={})
        np.savez(data_dir / "scaler_state.npz", **scaler)
        identities["scaler_state.npz"] = sha256(data_dir / "scaler_state.npz")
        manifest["array_sha256"]["scaler_state.npz"] = identities["scaler_state.npz"]
        for record, offset in (("train1", 0.), ("train2", .25)):
            folder = data_dir / record
            folder.mkdir()
            physical[record] = raw + offset
            timestamps[record] = np.arange(len(raw), dtype=np.int64).astype("datetime64[s]").astype("datetime64[ns]")
            np.save(folder / "timestamps.npy", timestamps[record])
            for view in VIEWS:
                values = cost.preprocess(physical[record], 0, len(raw), view, scaler)[0]
                np.save(folder / f"{view}.npy", values)
                manifest["array_sha256"][f"{record}/{view}.npy"] = sha256(folder / f"{view}.npy")
            identities[f"{record}/B.npy"] = manifest["array_sha256"][f"{record}/B.npy"]
            identities[f"{record}/timestamps.npy"] = sha256(folder / "timestamps.npy")
            manifest["array_sha256"][f"{record}/timestamps.npy"] = identities[f"{record}/timestamps.npy"]
            manifest["records"][record] = dict(splits={"validation":{"segments":[[0, len(raw)]]}})
        write_json(data_dir / "manifest.json", manifest)
        data_sha = sha256(data_dir / "manifest.json")
        windows, selected = selected_windows(manifest, 256, 2)
        assert windows == [(r, s) for r in ("train1", "train2") for s in (0, 256, 512)]
        assert selected == [("train1", 0), ("train2", 512)]
        checks += 1
        entries = []
        for identifier, (kind, view, seed) in sorted(EXPECTED.items()):
            x = np.asarray(load_view(data_dir, "train1", view)[:80])
            # Tiny synthetic estimators only; production run() has no fitting path.
            if kind == "pca":
                model = PCA(n_components=3, svd_solver="full").fit(x.astype(np.float64))
            elif kind == "iforest":
                model = IsolationForest(n_estimators=3, max_samples=16, random_state=seed, n_jobs=1).fit(x)
            else:
                coefficient = rng.normal(scale=.01, size=(29, 15))
                coefficient[np.arange(15), np.arange(15)] = 0
                model = dict(coefficient=coefficient, intercept=np.zeros(15), fit_rms2=fit_rms2)
            scored, energies = _baseline_scores(kind, model, x)
            if kind == "pca":
                values = x.astype(np.float64)
                reconstruction = (values-model.mean_) @ model.components_.T @ model.components_ + model.mean_
                assert np.allclose(energies, (values[:, :15]-reconstruction[:, :15])**2, rtol=1e-12, atol=1e-12)
            elif kind == "loo":
                assert np.allclose(energies, (x[:, :15]-(x@model["coefficient"]+model["intercept"]))**2)
            else:
                assert energies is None and np.array_equal(scored, -model.score_samples(x.astype(np.float64)))
            alone, _ = _baseline_scores(kind, model, x[:1])
            assert np.allclose(alone[0], scored[0], rtol=1e-12, atol=1e-12)
            checks += 1
            folder = baseline_dir / identifier
            folder.mkdir()
            joblib.dump(model, folder / "model.joblib")
            fit = dict(id=identifier, kind=kind, input=view, seed=seed, length=256,
                model_sha256=sha256(folder / "model.joblib"), retained_rank=3 if kind == "pca" else None)
            if kind != "loo":
                fit["fit_seconds"] = .01  # Fixture metadata only; never report as real historical cost.
            write_json(folder / "fit.json", fit)
            entries.append({key:fit[key] for key in ("id", "kind", "input", "seed", "model_sha256")} |
                           {"fit_sha256":sha256(folder / "fit.json")})
        write_json(baseline_dir / "baseline_fit_manifest.json", dict(length=256,
            data_manifest_sha256=data_sha, attack_performance_read=False, candidates=entries))
        loaded, _ = load_catalog(baseline_dir, data_sha, 256)
        assert len(loaded) == 13
        checks += 1
        original_loader = cost.load_inputs
        def fixture_loader(*args, **kwargs):
            return physical, timestamps, scaler, dict(identities)
        try:
            cost.load_inputs = fixture_loader
            result = run(SimpleNamespace(data_dir=data_dir, baseline_dir=baseline_dir, out=root / "cost",
                length=256, cadence=128, threads=2, warmups=1, measurements=2, candidate=None, raw_root=None))
        finally:
            cost.load_inputs = original_loader
        assert result["status"] == "COMPLETED" and result["data_origin"] == "synthetic_fixture"
        assert len(result["candidates"]) == 13 and result["training_performed"] is False
        assert all(row["target_ranking_available"] == (row["kind"] != "iforest") for row in result["candidates"])
        loo = next(row for row in result["candidates"] if row["kind"] == "loo")
        assert loo["historical_training_cost"]["seconds"] is None and len(loo["target_readouts"]) == 2
        assert all(pool["num_threads"] <= 2 for pool in result["numerical_threadpools"])
        checks += 5
        corrupted = baseline_dir / entries[0]["id"] / "model.joblib"
        with corrupted.open("ab") as stream:
            stream.write(b"fixture corruption")
        try:
            load_catalog(baseline_dir, data_sha, 256)
        except ValueError:
            checks += 1
        else:
            raise AssertionError("changed fitted model accepted")
    print(json.dumps(dict(status="PASS", checks=checks, fixture_candidates=13,
        fixture_warmups=1, fixture_measurements=2, real_model_fits=0, submissions=0)), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path)
    parser.add_argument("--baseline-dir", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--length", type=int, choices=(256,), default=256)
    parser.add_argument("--cadence", type=int)
    parser.add_argument("--threads", type=int, choices=(2,), default=2)
    parser.add_argument("--warmups", type=int, default=5)
    parser.add_argument("--measurements", type=int, default=50)
    parser.add_argument("--candidate", choices=sorted(EXPECTED), action="append",
                        help="Optional scheduling subset; original full13 fit manifest is still verified")
    parser.add_argument("--raw-root", type=Path)
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        self_test()
    else:
        if args.data_dir is None or args.baseline_dir is None or args.out is None:
            parser.error("--data-dir, --baseline-dir and --out are required")
        run(args)


if __name__ == "__main__":
    main()
