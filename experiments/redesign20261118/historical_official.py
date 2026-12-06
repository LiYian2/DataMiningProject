"""Admit audited historical SWaT 2021 fits; freeze six origins before new inference.

Archive admission reads saved historical test outputs but never forwards test data.
Replay and fresh evaluation require the same immutable six-checkpoint registry.
Original archives and official.fit receipts are never rewritten or impersonated.
"""
from __future__ import annotations

import argparse
import ast
import csv
import hashlib
import importlib
import importlib.metadata
import json
from pathlib import Path
import pickle
import platform
import shlex
import socket
import subprocess
import sys
import time
import traceback
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1] if len(HERE.parents) > 1 else HERE
RELEASE = "3647c69be5eb56649b072596cf89098e689e20c3"
RUNNER_SHA = "387835f88fca427f884d039203adfbb57b0f50461846ec0168e437cca64d636d"
PATCH_SHA = "4d78503724b9208a07dcf26fba2abbac3fdad38ba05c06bec7ff45af59b55515"
RAW_SHA = "a8bad2c5f770dbd04e7ad44f58f565caf1c4fe1a68ab62d2d8625adb4d4cdceb"
COMMON_AUDIT = {"run.py": RUNNER_SHA, "upstream.patch": PATCH_SHA,
    "data_manifest.json": "bdc14c8f8a2de4761cfa348b3888aa273a895c4034ca3129c3a464cb60ac3b1a",
    "scaler.pkl": "b370869068acbd7bf3ca3370a36b5349f47246fca371bce4d125d5c0603ea576"}
AUDITED = {
    "score": {
        "metadata.json": "85f399df48e169464004e3c82224517945e7a1d775ee2634a1053fc29ef19567",
        "inference_rng.pt": "56b4cbab0bbdd8cd8c79d0d43f2b7545cd546ff240f9f42f9ed8806698524544",
        "test_scores.npy": "4352ba788cb197243f9d71c7123f7f5277794b940a9dd0df154cf9beb45269e3",
        "published_metrics.json": "745e5a7e5d07ada80f4d0ecca5243dc1ef036d335d183c62a27612427fdf5487",
        "validation.jsonl": "3200b8adb5b7a43312fb40160ea0f9ceeb11ed8784462c18edb2dd5ea1908a67"},
    "label": {
        "metadata.json": "d9ae44ab84f1f8ee7d5809791ec9e3d5212269b807eddead55a388147f5bc05d",
        "inference_rng.pt": "3314e7e8eb23fda26ff2586bbdeb986b3b58e678d4c4facdb3499af7db365fcf",
        "test_scores.npy": "18cfc89447cc1e0e1cb5268dd30acaf5cf7fd85531a38a32d5010d87694dc9ce",
        "published_metrics.json": "ca4ba7a324058f5873786c654c58d448be4ac6e25527ce6d9e47cc9ab2f5ad8c",
        "validation.jsonl": "356b14e4ccda8a133e91f074423fbbebb65ade7a2213d40152a88f829465491a"}}
EXPECTED = {(profile, seed) for profile in ("score", "label") for seed in (2021, 3021, 4021)}
REPLAY_TOLERANCE = {"score_rtol": 1e-4, "score_atol": 1e-6,
    "metric_atol": 1e-6, "label_decision_mismatches_allowed": 0,
    "bitwise_equality_required": False, "saved_metric_arithmetic_atol": 1e-12}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def write_once(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x") as stream:
        stream.write(json.dumps(value, indent=2, allow_nan=False) + "\n")


def write_status(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def official():
    try:
        from . import official as module
    except ImportError:
        import official as module
    return module


def control():
    try:
        from . import official_control as module
    except ImportError:
        import official_control as module
    return module


def all_files(folder):
    folder = Path(folder).resolve()
    paths = sorted(folder.rglob("*"))
    require(all(not path.is_symlink() for path in paths), "archive must not contain symlinks")
    return {str(path.relative_to(folder)): {"bytes": path.stat().st_size, "sha256": sha(path)}
            for path in paths if path.is_file()}


def source_manifest(args):
    folder, out = Path(args.archive).resolve(), Path(args.out).resolve()
    require(folder.is_dir(), "source archive does not exist")
    require(not out.is_relative_to(folder), "source manifest must be outside the archived folder")
    require(read(folder / "status.json").get("status") == "COMPLETED", "source run is incomplete")
    files = all_files(folder)
    require(bool(files), "empty archive")
    write_once(out, dict(schema_version=1, kind="historical_swat_source_manifest",
        source_host=socket.gethostname(), source_directory=str(folder), files=files,
        historical_outputs_already_observed=True,
        data_cache={"source_directory": str(Path(args.data_cache).resolve()),
                    "manifest": read(Path(args.data_cache) / "manifest.json"),
                    "files": {name: {"bytes": (Path(args.data_cache) / name).stat().st_size,
                                     "sha256": sha(Path(args.data_cache) / name)}
                              for name in ("manifest.json", "features.npy", "labels.npy")}}))
    print(json.dumps(dict(path=str(out), sha256=sha(out), files=len(files),
                          bytes=sum(row["bytes"] for row in files.values()))), flush=True)


def verify_transfer(folder, manifest_path):
    folder, manifest_path = Path(folder).resolve(), Path(manifest_path).resolve()
    require(not manifest_path.is_relative_to(folder), "keep transfer manifest outside immutable archive")
    manifest = read(manifest_path)
    require(manifest.get("schema_version") == 1 and
            manifest.get("kind") == "historical_swat_source_manifest", "unknown source-manifest schema")
    require(manifest.get("historical_outputs_already_observed") is True, "historical origin not declared")
    expected = manifest.get("files", {})
    require(isinstance(expected, dict) and bool(expected), "empty source-manifest file set")
    for name in expected:
        require(not Path(name).is_absolute() and ".." not in Path(name).parts, "unsafe archive-relative path")
    actual = all_files(folder)
    require(actual == expected, "transferred archive differs from source-side per-file SHA manifest")
    return dict(path=str(manifest_path), sha256=sha(manifest_path),
                source_host=manifest["source_host"], source_directory=manifest["source_directory"], files=actual,
                data_cache=manifest["data_cache"])


def runtime_identity():
    module = official()
    patch = subprocess.check_output(["git", "-C", str(ROOT / "CATCH"), "diff", RELEASE])
    require(hashlib.sha256(patch).hexdigest() == PATCH_SHA,
            "current CATCH is not the exact audited released source plus runtime patch")
    names = [Path(__file__), HERE / "official_control.py", ROOT / "experiments/swat/run.py",
             ROOT / "experiments/swat/protocol.json", HERE / "HISTORICAL_OFFICIAL_PROTOCOL.md"]
    return dict(official_sources=module.sources(),
                adapter_sources={str(path.relative_to(ROOT)): sha(path) for path in names},
                released_commit=RELEASE, released_runtime_patch_sha256=PATCH_SHA)


def resolved_config(profile):
    path = ROOT / "CATCH/ts_benchmark/baselines/catch/CATCH.py"
    tree = ast.parse(path.read_text())
    defaults = next(ast.literal_eval(node.value) for node in tree.body if isinstance(node, ast.Assign)
                    and any(isinstance(target, ast.Name) and target.id == "DEFAULT_TRANSFORMER_BASED_HYPER_PARAMS"
                            for target in node.targets))
    script = ROOT / f"CATCH/scripts/multivariate_detection/detect_{profile}/SWAT_script/CATCH.sh"
    tokens = shlex.split(script.read_text())
    overrides = json.loads(tokens[tokens.index("--model-hyper-params") + 1])
    return defaults | overrides | dict(freq="s", enc_in=51, dec_in=51, c_out=51,
        label_len=48, task_name="anomaly_detection", c_in=51), script


def semantic_dataset(manifest):
    # Absolute file locations are allowed to change in an authenticated cross-host copy.
    return {key: value for key, value in manifest.items() if key != "source"}


def archive_identity(folder, transfer, current_manifest):
    meta = read(folder / "metadata.json")
    require(meta.get("model") in ("catch-score", "catch-label") and meta.get("seed") == 2021
            and meta.get("pilot") is False, "only original full 2021 fits are eligible for reuse")
    profile = meta["model"].split("-")[1]
    for name, expected in (COMMON_AUDIT | AUDITED[profile]).items():
        require(transfer["files"].get(name, {}).get("sha256") == expected,
                f"archived identity differs from the read-only provenance audit: {name}")
    require(read(folder / "status.json").get("status") == "COMPLETED", "archive run incomplete")
    require(meta["upstream_commit"] == RELEASE, "archive upstream commit differs")
    require(meta["dataset_sha256"] == current_manifest["sha256"] == RAW_SHA, "SWaT raw data identity differs")
    require(semantic_dataset(read(folder / "data_manifest.json")) == semantic_dataset(current_manifest),
            "historical and current SWaT preparation semantics differ")
    config, script = resolved_config(profile)
    require(meta["hyperparameters"] == config, "fully resolved historical hyperparameters differ")
    require(meta["upstream_script"] == str(script.relative_to(ROOT)) and
            meta["upstream_script_sha256"] == sha(script), "published profile script differs")
    rows = [json.loads(line) for line in (folder / "validation.jsonl").read_text().splitlines() if line]
    require(len(rows) == config["num_epochs"], "archive epoch count differs from published profile")
    best = float("inf")
    for row in rows:
        import math
        require(math.isfinite(row["loss"]) and math.isfinite(row["best"]), "nonfinite archived validation loss")
        best = min(best, row["loss"])
        require(row["best"] == best, "archived checkpoint selection is not minimum normal validation loss")
    return profile, meta, dict(selected_normal_validation_loss=best, epochs=len(rows),
        source_family="released", training_mask_optimizer="released accumulated-gradient update every100",
        stable_mask_patch=False, current_gradient_synchronous_mask_update=False,
        historical_outputs_already_observed=True)


def environment(device):
    import torch
    result = dict(python=sys.version, platform=platform.platform(), host=socket.gethostname(),
        versions={name: importlib.metadata.version(name) for name in
                  ("torch", "numpy", "pandas", "scikit-learn", "scipy")}, device=str(device),
        cuda_runtime=torch.version.cuda, cudnn_deterministic=torch.backends.cudnn.deterministic,
        cudnn_benchmark=torch.backends.cudnn.benchmark)
    if str(device).startswith("cuda"):
        result["gpu"] = torch.cuda.get_device_name(torch.device(device))
    return result


def native_metrics(profile, scores, labels, predictions=None):
    import numpy as np
    require(scores.ndim == 1 and np.isfinite(scores).all() and len(scores) <= len(labels), "invalid native score array")
    expected = (len(labels) // (2048 if profile == "score" else 192)) * (2048 if profile == "score" else 192)
    require(len(scores) == expected, "native output coverage differs from published window/tail protocol")
    if profile == "score":
        from sklearn.metrics import average_precision_score, roc_auc_score
        padded = np.pad(scores, (0, len(labels)-len(scores)))
        result = dict(roc_auc=float(roc_auc_score(labels, padded)),
                      average_precision=float(average_precision_score(labels, padded)))
    else:
        official()  # Install only the upstream package import paths; no model is constructed.
        from ts_benchmark.evaluation.metrics.classification_metrics_label import affiliation_f, f_score
        require(predictions is not None and predictions.shape == labels.shape
                and set(np.unique(predictions)) <= {0, 1}, "invalid published padded label decisions")
        require(not predictions[len(scores):].any(), "published label tail must be zero-padded")
        result = dict(affiliation_f1=float(affiliation_f(labels, predictions)),
                      f1=float(f_score(labels, predictions)), anomaly_ratio_percent=3.0)
    return result | {"zero_padded_tail_points": len(labels)-len(scores)}


def saved_metric_check(folder, profile):
    import numpy as np
    module = official()
    labels = np.load(module.CACHE / "labels.npy", mmap_mode="r")[495000:]
    require(labels.shape == (449919,) and int(labels.sum()) == 54621, "published label population differs")
    scores = np.load(folder / "test_scores.npy", allow_pickle=False)
    predictions = np.load(folder / "published_predictions.npy", allow_pickle=False) if profile == "label" else None
    actual = native_metrics(profile, scores, labels, predictions)
    stored = read(folder / "published_metrics.json")
    require(actual.keys() == stored.keys(), "archived published metric schema differs")
    differences = {key: abs(actual[key]-stored[key]) for key in actual}
    require(all(value <= REPLAY_TOLERANCE["saved_metric_arithmetic_atol"] for value in differences.values()),
            "saved historical outputs do not reproduce their published metric arithmetic")
    require(read(folder / "metrics.json")["published"] == stored,
            "shared-protocol summary does not preserve the native published result")
    return dict(metrics=actual, absolute_differences=differences, new_model_test_inference=False,
        input_kind="already-observed historical scores and decisions", test_points=len(labels),
        native_score_points=len(scores), saved_scores_sha256=sha(folder / "test_scores.npy"))


def load_archived_model(folder, meta, device):
    import torch
    official()
    from ts_benchmark.utils.random_utils import fix_random_seed
    fix_random_seed(meta["seed"])
    module = importlib.import_module("ts_benchmark.baselines.catch.CATCH")
    model = module.CATCH(**meta["hyperparameters"])
    model.device = torch.device(device)
    model.model = module.CATCHModel(model.config)
    state = torch.load(folder / "checkpoint.pt", map_location="cpu", weights_only=True, mmap=True)
    require(isinstance(state, dict) and bool(state), "checkpoint is not a model state dictionary")
    require(all(torch.is_tensor(value) and bool(torch.isfinite(value).all()) for value in state.values()),
            "archived state contains nonfinite or non-tensor values")
    model.model.load_state_dict(state, strict=True)
    model.model.to(device)
    model.model.eval()
    model.early_stopping = SimpleNamespace(check_point=state)
    # Pickle is accepted only after every archive byte matches the authenticated audited source manifest.
    with (folder / "scaler.pkl").open("rb") as stream:
        model.scaler = pickle.load(stream)
    rng = torch.load(folder / "inference_rng.pt", map_location="cpu", weights_only=True)
    require(isinstance(rng, dict) and set(rng) == {"cpu", "cuda"}, "saved RNG schema differs")
    require(isinstance(rng["cuda"], list) and len(rng["cuda"]) == 1, "one original CUDA RNG state is required")
    for value in [rng["cpu"], *rng["cuda"]]:
        require(torch.is_tensor(value) and value.dtype == torch.uint8 and value.ndim == 1 and value.numel() > 0,
                "invalid saved RNG state")
    return model, rng


def restore_rng(rng, device):
    import torch
    torch.set_rng_state(rng["cpu"])
    if str(device).startswith("cuda"):
        torch.cuda.set_rng_state(rng["cuda"][0], device=torch.device(device))


def normal_model_check(folder, meta, device):
    import numpy as np
    import torch
    from sklearn.preprocessing import StandardScaler
    model, rng = load_archived_model(folder, meta, device)
    module = official()
    data = np.load(module.CACHE / "features.npy", mmap_mode="r")
    expected = StandardScaler().fit(data[:396000])
    require(type(model.scaler) is StandardScaler, "archived scaler type differs")
    checks = {}
    for name in ("mean_", "var_", "scale_", "n_samples_seen_", "n_features_in_"):
        actual, wanted = np.asarray(getattr(model.scaler, name)), np.asarray(getattr(expected, name))
        checks[name] = bool(np.array_equal(actual, wanted))
    require(all(checks.values()), "archived scaler does not equal the current normal-fit scaler")
    length = meta["hyperparameters"]["seq_len"]
    start = 396000  # First normal-validation window, fixed before any replay.
    values = model.scaler.transform(data[start:start+length]).astype(np.float32)
    x = torch.as_tensor(values[None], device=device)
    outputs = []
    for _ in range(2):
        restore_rng(rng, device)
        with torch.inference_mode():
            output = model.model(x)
        require(all(bool(torch.isfinite(value).all()) for value in output), "nonfinite normal-window forward")
        outputs.append(tuple(value.detach().cpu() for value in output))
    require(all(torch.equal(a, b) for a, b in zip(*outputs)), "restored pretest RNG does not replay normal forward")
    return dict(strict_state_dict_load=True, finite_checkpoint=True, scaler_exact=checks,
        normal_window=[start, start+length], selected_saved_pretest_rng=True,
        repeated_normal_forward_bitwise_equal=True, cross_device_parity_claimed=False,
        output_tensor_sha256=[hashlib.sha256(value.numpy().tobytes()).hexdigest() for value in outputs[0]],
        output_shapes=[list(value.shape) for value in outputs[0]],
        input_sha256=hashlib.sha256(values.tobytes()).hexdigest(), environment=environment(device),
        new_model_test_inference=False)


def verify_cache_transfer(transfer, cache, manifest):
    for name in ("features.npy", "labels.npy"):
        require(transfer["data_cache"]["files"][name]["sha256"] == cache["sha256"][name],
                f"historical and current cached arrays differ: {name}")
    require(semantic_dataset(transfer["data_cache"]["manifest"]) == semantic_dataset(manifest),
            "historical source cache preparation semantics differ")


def admit(args):
    import torch
    folder, out = Path(args.archive).resolve(), Path(args.out).resolve()
    require(not out.exists() and not out.is_relative_to(folder), "admission must be a new receipt outside archive")
    torch.set_num_threads(args.threads)
    transfer = verify_transfer(folder, args.source_manifest)
    runtime = runtime_identity()
    cache, manifest = control().cache_identity()
    verify_cache_transfer(transfer, cache, manifest)
    profile, meta, identity = archive_identity(folder, transfer, manifest)
    arithmetic = saved_metric_check(folder, profile)
    normal = normal_model_check(folder, meta, args.device)
    # Recheck the relevant bytes after deserialization and the normal-only forward.
    require(all_files(folder) == transfer["files"], "archive changed during admission")
    write_once(out, dict(schema_version=1, status="ADMITTED", origin="historical_already_observed",
        profile=profile, seed=2021, mode="released", archive=str(folder), transfer=transfer,
        runtime=runtime, cache=cache, dataset_semantics=semantic_dataset(manifest),
        original_metadata=meta, identity=identity, saved_metric_check=arithmetic, normal_check=normal,
        replay_tolerance=REPLAY_TOLERANCE, new_model_test_inference=False,
        requires_six_checkpoint_freeze_before_replay=True,
        adoption_scope="eligible original 2021 identity; historical outcomes remain explicitly already observed"))
    print(json.dumps(dict(status="ADMITTED", profile=profile, seed=2021, receipt=str(out),
                          sha256=sha(out), new_model_test_inference=False)), flush=True)


def validate_admission(path, runtime, cache, manifest):
    path = Path(path).resolve()
    value = read(path)
    require(value.get("status") == "ADMITTED" and value.get("origin") == "historical_already_observed",
            "historical checkpoint lacks an admission receipt")
    require(value["seed"] == 2021 and value["mode"] == "released", "historical seed/mode was relabeled")
    require(value["runtime"] == runtime and value["cache"] == cache, "admission runtime/data identity changed")
    require(value["replay_tolerance"] == REPLAY_TOLERANCE, "replay acceptance tolerance changed")
    require(value.get("new_model_test_inference") is False and
            value.get("requires_six_checkpoint_freeze_before_replay") is True, "admission violated test barrier")
    require(value["normal_check"].get("repeated_normal_forward_bitwise_equal") is True and
            value["normal_check"].get("strict_state_dict_load") is True, "normal checkpoint admission incomplete")
    folder = Path(value["archive"])
    transfer = verify_transfer(folder, value["transfer"]["path"])
    require(transfer == value["transfer"], "source transfer manifest changed after admission")
    verify_cache_transfer(transfer, cache, manifest)
    profile, meta, _ = archive_identity(folder, transfer, manifest)
    require(value["profile"] == profile and value["original_metadata"] == meta, "admission identity differs")
    return dict(path=str(folder), origin=value["origin"], profile=profile, seed=2021, mode="released",
        checkpoint_sha256=transfer["files"]["checkpoint.pt"]["sha256"],
        scaler_sha256=transfer["files"]["scaler.pkl"]["sha256"],
        rng_sha256=transfer["files"]["inference_rng.pt"]["sha256"],
        admission_path=str(path), admission_sha256=sha(path),
        historical_metrics_sha256=transfer["files"]["published_metrics.json"]["sha256"])


def fresh_identity(path, runtime, manifest):
    folder = control().completed_attempt(path)
    meta = read(folder / "fit.json")
    require(meta["sources"] == runtime["official_sources"], "fresh official implementation changed since fit")
    require(meta["dataset"] == manifest, "fresh official data manifest changed since fit")
    require((meta["profile"], meta["seed"]) in EXPECTED and meta["mode"] in ("released", "stable"),
            "unrecognized fresh official identity")
    config, script = resolved_config(meta["profile"])
    require(meta["config"] == config and meta["script"] == str(script.relative_to(ROOT)) and
            meta["script_sha256"] == sha(script), "fresh published configuration differs")
    checkpoint, scaler = sha(folder / "checkpoint.pt"), sha(folder / "scaler.pkl")
    require(checkpoint == meta["checkpoint_sha256"] and scaler == meta["scaler_sha256"],
            "fresh checkpoint/scaler differs from completed fit receipt")
    return dict(path=str(folder), origin="fresh_current_campaign", profile=meta["profile"], seed=meta["seed"],
        mode=meta["mode"], checkpoint_sha256=checkpoint, scaler_sha256=scaler,
        rng_sha256=sha(folder / "inference_rng.pt"), fit_sha256=sha(folder / "fit.json"),
        status_sha256=sha(folder / "status.json"), parent_commit=meta["parent_commit"],
        catch_commit=meta["catch_commit"], script=meta["script"], script_sha256=meta["script_sha256"])


def require_complete_rows(rows):
    require(len(rows) == 6 and {(row["profile"], row["seed"]) for row in rows} == EXPECTED,
            "new test inference requires exactly score/label x seeds2021/3021/4021")
    require(len({str(Path(row["path"]).resolve()) for row in rows}) == 6, "six distinct checkpoint folders required")
    historical = [row for row in rows if row["origin"] == "historical_already_observed"]
    require({(row["profile"], row["seed"]) for row in historical} == {("score", 2021), ("label", 2021)},
            "this mixed registry requires precisely the two audited original 2021 fits")
    require(all(row["origin"] == "fresh_current_campaign" for row in rows if row["seed"] != 2021),
            "3021/4021 must be fresh independent fits, never relabeled archives")


def freeze(args):
    require(not Path(args.out).exists(), "mixed suite freeze is immutable")
    runtime = runtime_identity()
    cache, manifest = control().cache_identity()
    rows = [validate_admission(path, runtime, cache, manifest) for path in args.admission]
    rows += [fresh_identity(path, runtime, manifest) for path in args.fit]
    require_complete_rows(rows)
    rows.sort(key=lambda row: (row["profile"], row["seed"]))
    write_once(args.out, dict(schema_version=1, kind="mixed_origin_official_swat_freeze",
        allow_attack_evaluation=True, fits=rows, runtime=runtime, cache=cache,
        replay_tolerance=REPLAY_TOLERANCE, independent_normal_calibration=False,
        historical_outputs_already_observed=True,
        protocol="Native published profiles; all six selected checkpoint/scaler/pretest-RNG identities frozen before any new test inference"))
    print(json.dumps(dict(status="FROZEN", path=str(Path(args.out).resolve()), sha256=sha(args.out), fits=6)), flush=True)


def validate_registry(path):
    frozen = read(path)
    require(frozen.get("kind") == "mixed_origin_official_swat_freeze" and
            frozen.get("allow_attack_evaluation") is True, "missing six-checkpoint mixed-origin authorization")
    rows = frozen.get("fits", [])
    require_complete_rows(rows)  # Reject an incomplete block before importing/constructing any model.
    runtime = runtime_identity()
    cache, manifest = control().cache_identity()
    require(frozen["runtime"] == runtime and frozen["cache"] == cache, "frozen runtime/data changed")
    require(frozen["replay_tolerance"] == REPLAY_TOLERANCE, "frozen replay tolerance changed")
    for row in rows:
        if row["origin"] == "historical_already_observed":
            actual = validate_admission(row["admission_path"], runtime, cache, manifest)
        else:
            actual = fresh_identity(row["path"], runtime, manifest)
        require(actual == row, "a selected official checkpoint/provenance artifact changed after freeze")
    return frozen


def compare_replay(scores, original_scores, metrics, original_metrics, predictions=None, original_predictions=None):
    import numpy as np
    require(scores.shape == original_scores.shape and np.isfinite(scores).all()
            and np.isfinite(original_scores).all(), "replay array shape/nonfinite failure")
    delta = scores.astype(np.float64)-original_scores.astype(np.float64)
    bitwise = scores.dtype == original_scores.dtype and scores.tobytes() == original_scores.tobytes()
    close = bool(np.allclose(scores, original_scores, rtol=REPLAY_TOLERANCE["score_rtol"],
                             atol=REPLAY_TOLERANCE["score_atol"]))
    tolerance = REPLAY_TOLERANCE["score_atol"] + REPLAY_TOLERANCE["score_rtol"]*np.abs(original_scores.astype(np.float64))
    differences = {key: abs(metrics[key]-original_metrics[key]) for key in original_metrics}
    metrics_close = all(value <= REPLAY_TOLERANCE["metric_atol"] for value in differences.values())
    result = dict(score_bitwise_equal=bool(bitwise), score_within_tolerance=close,
        score_dtype=str(scores.dtype), original_score_dtype=str(original_scores.dtype),
        score_max_abs_difference=float(np.max(np.abs(delta))),
        score_rms_difference=float(np.sqrt(np.mean(delta**2))),
        score_points_outside_tolerance=int(np.sum(np.abs(delta) > tolerance)),
        metric_absolute_differences=differences, metrics_within_tolerance=metrics_close,
        label_decision_mismatches=None, label_decisions_bitwise_equal=None)
    labels_close = True
    if predictions is not None:
        require(original_predictions is not None and predictions.shape == original_predictions.shape,
                "replay label array shape differs")
        mismatch = int(np.count_nonzero(predictions != original_predictions))
        labels_close = mismatch <= REPLAY_TOLERANCE["label_decision_mismatches_allowed"]
        result.update(label_decision_mismatches=mismatch,
            label_decisions_bitwise_equal=predictions.dtype == original_predictions.dtype and
                                          predictions.tobytes() == original_predictions.tobytes())
    result["verified"] = close and metrics_close and labels_close
    return result


def replay(args):
    import numpy as np
    import pandas as pd
    import torch
    frozen = validate_registry(args.freeze)
    selected = [row for row in frozen["fits"] if row["origin"] == "historical_already_observed"
                and row["profile"] == args.profile]
    require(len(selected) == 1, "historical profile not uniquely frozen")
    row = selected[0]
    folder, out = Path(row["path"]), Path(args.out).resolve()
    require(not out.exists() and not out.is_relative_to(folder), "replay preserves originals and prior attempts")
    require(torch.cuda.is_available(), "full historical replay requires an authorized GPU allocation")
    torch.set_num_threads(args.threads)
    out.mkdir(parents=True)
    status = dict(status="RUNNING", origin="historical_replay", profile=args.profile, seed=2021,
        archive=str(folder), freeze_path=str(Path(args.freeze).resolve()), freeze_sha256=sha(args.freeze),
        replay_tolerance=REPLAY_TOLERANCE, all_six_checkpoints_verified_before_test_forward=True,
        original_historical_outputs_already_observed=True, environment=environment("cuda:0"))
    write_status(out / "replay_receipt.json", status)
    started = time.perf_counter()
    try:
        meta = read(folder / "metadata.json")
        model, rng = load_archived_model(folder, meta, "cuda:0")
        module = official()
        from ts_benchmark.baselines.utils import anomaly_detection_data_provider
        train, manifest = module.normal_frame()
        xfit = pd.DataFrame(model.scaler.transform(train.iloc[:396000].values), columns=train.columns)
        model.train_data_loader = anomaly_detection_data_provider(xfit, batch_size=model.config.batch_size,
            win_size=model.config.seq_len, step=1, mode="train")
        data = np.load(module.CACHE / "features.npy", mmap_mode="r")
        test = pd.DataFrame(data[495000:], columns=manifest["columns"])
        labels = np.load(module.CACHE / "labels.npy", mmap_mode="r")[495000:]
        restore_rng(rng, "cuda:0")
        predictions = None
        if args.profile == "score":
            scores, _ = model.detect_score(test)
        else:
            decisions, scores = model.detect_label(test)
            predictions = np.pad(decisions[3.0], (0, len(labels)-len(scores)))
            np.save(out / "published_predictions.npy", predictions)
        metrics = native_metrics(args.profile, scores, labels, predictions)
        np.save(out / "test_scores.npy", scores)
        write_once(out / "published_metrics.json", metrics)
        original_predictions = np.load(folder / "published_predictions.npy", allow_pickle=False) if predictions is not None else None
        comparison = compare_replay(scores, np.load(folder / "test_scores.npy", allow_pickle=False), metrics,
            read(folder / "published_metrics.json"), predictions, original_predictions)
        artifacts = {name: sha(out / name) for name in ("test_scores.npy", "published_metrics.json")}
        if predictions is not None:
            artifacts["published_predictions.npy"] = sha(out / "published_predictions.npy")
        status.update(status="VERIFIED" if comparison["verified"] else "DISCREPANCY", comparison=comparison,
            artifacts=artifacts, seconds=time.perf_counter()-started, completed_full_replay=True,
            primary_result_remains_original_historical_metrics=True,
            no_tolerance_adjustment_or_model_reselection=True)
        write_status(out / "replay_receipt.json", status)
        print(json.dumps(status), flush=True)
    except Exception:
        status.update(status="FAILED", seconds=time.perf_counter()-started, traceback=traceback.format_exc())
        write_status(out / "replay_receipt.json", status)
        raise


def evaluate_fresh(args):
    frozen = validate_registry(args.freeze)
    folder = control().completed_attempt(args.fit)
    rows = [row for row in frozen["fits"] if row["origin"] == "fresh_current_campaign"
            and Path(row["path"]).resolve() == folder]
    require(len(rows) == 1, "fresh fit not present in complete mixed registry")
    require(not (folder / "published_metrics.json").exists() and
            not (folder / "mixed_evaluation_receipt.json").exists(), "preserve original fresh evaluation attempt")
    receipt = dict(status="RUNNING", origin="fresh_current_campaign", freeze_sha256=sha(args.freeze),
        all_six_checkpoint_scaler_rng_data_source_identities_verified=True,
        profile=rows[0]["profile"], seed=rows[0]["seed"], adapter_sha256=sha(__file__))
    write_status(folder / "mixed_evaluation_receipt.json", receipt)
    try:
        # Original evaluator retains its own source/checkpoint checks; no fake fit.json is created.
        official().evaluate(SimpleNamespace(out=folder, freeze=Path(args.freeze), threads=args.threads))
        artifacts = {name: sha(folder / name) for name in ("published_metrics.json", "test_scores.npy")}
        if rows[0]["profile"] == "label":
            artifacts["published_predictions.npy"] = sha(folder / "published_predictions.npy")
        receipt.update(status="COMPLETED", artifacts=artifacts)
    except Exception:
        receipt.update(status="FAILED", traceback=traceback.format_exc())
        raise
    finally:
        write_status(folder / "mixed_evaluation_receipt.json", receipt)


def suite(args):
    frozen = validate_registry(args.freeze)
    freeze_sha = sha(args.freeze)
    require(not Path(args.out).exists(), "completed suite receipt is immutable")
    replays = {}
    for path in args.replay:
        path = Path(path).resolve()
        receipt_path = path / "replay_receipt.json"
        receipt = read(receipt_path)
        require(receipt.get("status") in ("VERIFIED", "DISCREPANCY") and receipt["freeze_sha256"] == freeze_sha
                and receipt.get("completed_full_replay") is True, "historical full-array replay is incomplete")
        require(receipt["replay_tolerance"] == REPLAY_TOLERANCE and
                (receipt["status"] == "VERIFIED") == receipt["comparison"]["verified"],
                "historical replay tolerance/acceptance differs")
        require(receipt["profile"] not in replays, "duplicate historical replay profile")
        for name, expected in receipt["artifacts"].items():
            require(sha(path / name) == expected, "historical replay output changed")
        replays[receipt["profile"]] = (path, receipt_path, receipt)
    require(set(replays) == {"score", "label"}, "both historical profiles require full-array replay")
    rows, artifacts = [], [{"path": str(Path(args.freeze).resolve()), "sha256": freeze_sha}]
    for row in frozen["fits"]:
        folder = Path(row["path"])
        if row["origin"] == "historical_already_observed":
            _, receipt_path, receipt = replays[row["profile"]]
            require(Path(receipt["archive"]).resolve() == folder.resolve(), "replayed archive is not frozen checkpoint")
        else:
            receipt_path = folder / "mixed_evaluation_receipt.json"
            receipt = read(receipt_path)
            require(receipt.get("status") == "COMPLETED" and receipt["freeze_sha256"] == freeze_sha,
                    "fresh evaluation incomplete or from a different freeze")
            for name, expected in receipt["artifacts"].items():
                require(sha(folder / name) == expected, "fresh official evaluation output changed")
        metrics_path = folder / "published_metrics.json"
        metrics = read(metrics_path)
        if row["origin"] == "historical_already_observed":
            admission = read(row["admission_path"])
            comparison = receipt["comparison"]
            original_env = admission["original_metadata"]
            details = dict(archive_status="ADMITTED", replay_status=receipt["status"],
                training_gpu=original_env["gpu"], training_torch=original_env["versions"]["torch"],
                training_python=original_env["python"], replay_gpu=receipt["environment"].get("gpu"),
                replay_comparison=comparison, original_historical_metrics_used=True)
        else:
            meta = read(folder / "fit.json")
            details = dict(archive_status="not_applicable", replay_status="not_applicable",
                training_gpu=meta["gpu"], training_torch=meta["torch"], training_python=meta["python"],
                replay_gpu=None, replay_comparison=None, original_historical_metrics_used=False)
        rows.append({key: row[key] for key in ("profile", "seed", "mode", "origin", "checkpoint_sha256")} |
            dict(metrics=metrics, metrics_path=str(metrics_path), metrics_sha256=sha(metrics_path),
                 evaluation_receipt_path=str(receipt_path), evaluation_receipt_sha256=sha(receipt_path),
                 replay_tolerance=REPLAY_TOLERANCE) | details)
        artifacts.extend([dict(path=str(metrics_path), sha256=sha(metrics_path)),
                          dict(path=str(receipt_path), sha256=sha(receipt_path))])
    table_path = Path(args.out).with_name(Path(args.out).stem + "_table2.csv")
    require(not table_path.exists(), "preserve the original Table2 suite export")
    table_path.parent.mkdir(parents=True, exist_ok=True)
    table = []
    for row in rows:
        comparison = row["replay_comparison"] or {}
        table.append({key: row[key] for key in ("profile", "seed", "mode", "origin", "archive_status",
            "replay_status", "training_gpu", "training_torch", "training_python", "replay_gpu")} |
            {key: row["metrics"].get(key) for key in ("roc_auc", "average_precision", "affiliation_f1", "f1",
                "zero_padded_tail_points")} |
            {key: comparison.get(key) for key in ("score_bitwise_equal", "score_within_tolerance",
                "score_max_abs_difference", "score_rms_difference", "score_points_outside_tolerance",
                "label_decision_mismatches", "label_decisions_bitwise_equal")} |
            dict(metric_absolute_differences=json.dumps(comparison.get("metric_absolute_differences"), sort_keys=True),
                score_rtol=REPLAY_TOLERANCE["score_rtol"], score_atol=REPLAY_TOLERANCE["score_atol"],
                metric_atol=REPLAY_TOLERANCE["metric_atol"], allowed_label_decision_mismatches=0,
                primary_metric_origin=row["origin"]))
    with table_path.open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(table[0]))
        writer.writeheader()
        writer.writerows(table)
    artifacts.append(dict(path=str(table_path.resolve()), sha256=sha(table_path)))
    write_once(args.out, dict(schema_version=1, status="COMPLETED", scope="six_official_published_metrics",
        fits=rows, artifacts=artifacts, historical2021_already_observed=True,
        fresh_seeds=[3021, 4021], historical_replay_is_validation_not_new_selection=True,
        historical_replays_all_verified=all(row["replay_status"] != "DISCREPANCY" for row in rows),
        replay_discrepancy_does_not_invalidate_authenticated_original_metrics=True,
        independent_normal_calibration=False))


def self_test():
    import tempfile
    import numpy as np
    from types import SimpleNamespace
    completed = 0
    with tempfile.TemporaryDirectory(prefix="historical-official-checks-") as temporary:
        root = Path(temporary)
        folder = root / "original"
        folder.mkdir()
        (folder / "status.json").write_text('{"status":"COMPLETED"}')
        (folder / "checkpoint.pt").write_bytes(b"fixture-only")
        cache = root / "cache"
        cache.mkdir()
        for name in ("features.npy", "labels.npy", "manifest.json"):
            (cache / name).write_bytes(b'{}' if name == "manifest.json" else b"fixture-"+name.encode())
        manifest_path = root / "source.json"
        source_manifest(SimpleNamespace(archive=folder, out=manifest_path, data_cache=cache))
        verified = verify_transfer(folder, manifest_path)
        assert verified["files"]["checkpoint.pt"]["sha256"] == sha(folder / "checkpoint.pt")
        completed += 1
        (folder / "checkpoint.pt").write_bytes(b"tampered")
        try:
            verify_transfer(folder, manifest_path)
        except ValueError:
            completed += 1
        else:
            raise AssertionError("corrupt copied artifact was accepted")
    valid = [dict(profile=profile, seed=seed, path=f"/{profile}-{seed}",
        origin="historical_already_observed" if seed == 2021 else "fresh_current_campaign")
        for profile, seed in sorted(EXPECTED)]
    require_complete_rows(valid)
    completed += 1
    for invalid in (valid[:-1], valid+[valid[0]], [dict(row, seed=2022) if row["seed"] == 3021 else row for row in valid],
                    [dict(row, path="/same") for row in valid],
                    [dict(row, origin="historical_already_observed") for row in valid]):
        try:
            require_complete_rows(invalid)
        except ValueError:
            completed += 1
        else:
            raise AssertionError("incomplete/relabelled six-fit barrier was accepted")
    scores = np.array([1., 2., 3.], dtype=np.float32)
    metrics = {"x": .5}
    exact = compare_replay(scores, scores.copy(), metrics, metrics)
    assert exact["verified"] and exact["score_bitwise_equal"]
    completed += 1
    near = compare_replay(scores+np.float32(1e-6), scores, metrics, metrics)
    assert near["verified"] and not near["score_bitwise_equal"]
    completed += 1
    far = compare_replay(scores+.1, scores, metrics, metrics)
    assert not far["verified"] and far["score_points_outside_tolerance"] == 3
    completed += 1
    decisions = np.array([0, 1, 0], dtype=np.int64)
    mismatch = compare_replay(scores, scores, metrics, metrics, decisions, np.zeros(3, dtype=np.int64))
    assert not mismatch["verified"] and mismatch["label_decision_mismatches"] == 1
    completed += 1
    assert semantic_dataset({"source":"host-a", "sha256":"fixed"}) == semantic_dataset({"source":"host-b", "sha256":"fixed"})
    completed += 1
    with tempfile.TemporaryDirectory(prefix="historical-suite-checks-") as temporary:
        root = Path(temporary)
        freeze_path = root / "freeze.json"
        freeze_path.write_text("{}")
        freeze_hash = sha(freeze_path)
        replay_dirs, suite_rows = [], []
        for profile, seed in sorted(EXPECTED):
            folder = root / f"{profile}-{seed}"
            folder.mkdir()
            historical = seed == 2021
            row = dict(profile=profile, seed=seed, mode="released", path=str(folder),
                checkpoint_sha256="fixture", origin="historical_already_observed" if historical else "fresh_current_campaign")
            write_once(folder / "published_metrics.json", {"roc_auc": .25} if profile == "score" else {"f1": .75})
            if historical:
                admission_path = root / f"{profile}-admission.json"
                write_once(admission_path, dict(original_metadata=dict(gpu="historical-A800", python="original",
                    versions={"torch":"original"})))
                row["admission_path"] = str(admission_path)
                replay_dir = root / f"{profile}-replay"
                replay_dir.mkdir()
                replay_dirs.append(replay_dir)
                comparison = exact if profile == "score" else mismatch
                write_once(replay_dir / "replay_receipt.json", dict(
                    status="VERIFIED" if comparison["verified"] else "DISCREPANCY", freeze_sha256=freeze_hash,
                    completed_full_replay=True, replay_tolerance=REPLAY_TOLERANCE, comparison=comparison,
                    profile=profile, archive=str(folder), artifacts={}, environment={"gpu":"new-A40"}))
            else:
                write_once(folder / "fit.json", dict(gpu="new-A40", torch="fresh", python="fresh"))
                write_once(folder / "mixed_evaluation_receipt.json", dict(status="COMPLETED", freeze_sha256=freeze_hash,
                    artifacts={"published_metrics.json":sha(folder / "published_metrics.json")}))
            suite_rows.append(row)
        original_validate = globals()["validate_registry"]
        try:
            globals()["validate_registry"] = lambda path: {"fits":suite_rows}
            suite(SimpleNamespace(freeze=freeze_path, replay=replay_dirs, out=root / "suite.json"))
        finally:
            globals()["validate_registry"] = original_validate
        result = read(root / "suite.json")
        assert result["status"] == "COMPLETED" and result["historical_replays_all_verified"] is False
        assert len(result["fits"]) == 6 and (root / "suite_table2.csv").is_file()
        historical_label = next(row for row in result["fits"] if row["profile"] == "label" and row["seed"] == 2021)
        assert historical_label["metrics"] == {"f1":.75} and historical_label["replay_status"] == "DISCREPANCY"
        assert historical_label["replay_comparison"]["label_decision_mismatches"] == 1
        completed += 1
        invalid_freeze = root / "incomplete-freeze.json"
        write_once(invalid_freeze, dict(kind="mixed_origin_official_swat_freeze", allow_attack_evaluation=True,
            fits=suite_rows[:5]))
        try:
            validate_registry(invalid_freeze)
        except ValueError:
            completed += 1
        else:
            raise AssertionError("new model/test runtime became reachable before six-checkpoint barrier")
    if (ROOT / "experiments/swat/evidence/full").is_dir():
        for profile in ("score", "label"):
            metadata = read(ROOT / f"experiments/swat/evidence/full/catch-{profile}-2021/metadata.json")
            assert resolved_config(profile)[0] == metadata["hyperparameters"]
            completed += 1
    print(json.dumps(dict(status="PASS", checks=completed, model_test_forwards=0, submissions=0)), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    source = commands.add_parser("source-manifest")
    source.add_argument("--archive", type=Path, required=True)
    source.add_argument("--data-cache", type=Path, required=True)
    source.add_argument("--out", type=Path, required=True)
    admission = commands.add_parser("admit")
    admission.add_argument("--archive", type=Path, required=True)
    admission.add_argument("--source-manifest", type=Path, required=True)
    admission.add_argument("--out", type=Path, required=True)
    admission.add_argument("--device", default="cpu")
    admission.add_argument("--threads", type=int, default=2)
    freezing = commands.add_parser("freeze")
    freezing.add_argument("--admission", type=Path, action="append", required=True)
    freezing.add_argument("--fit", type=Path, action="append", required=True)
    freezing.add_argument("--out", type=Path, required=True)
    replaying = commands.add_parser("replay")
    replaying.add_argument("--profile", choices=("score", "label"), required=True)
    replaying.add_argument("--freeze", type=Path, required=True)
    replaying.add_argument("--out", type=Path, required=True)
    replaying.add_argument("--threads", type=int, default=2)
    evaluating = commands.add_parser("evaluate-fresh")
    evaluating.add_argument("--fit", type=Path, required=True)
    evaluating.add_argument("--freeze", type=Path, required=True)
    evaluating.add_argument("--threads", type=int, default=2)
    completing = commands.add_parser("suite")
    completing.add_argument("--freeze", type=Path, required=True)
    completing.add_argument("--replay", type=Path, action="append", required=True)
    completing.add_argument("--out", type=Path, required=True)
    commands.add_parser("self-test")
    args = parser.parse_args()
    if args.command == "self-test":
        self_test()
    else:
        {"source-manifest":source_manifest, "admit":admit, "freeze":freeze, "replay":replay,
         "evaluate-fresh":evaluate_fresh, "suite":suite}[args.command](args)


if __name__ == "__main__":
    main()
