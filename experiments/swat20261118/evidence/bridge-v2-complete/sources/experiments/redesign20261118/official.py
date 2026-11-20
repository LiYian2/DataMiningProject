"""Published SWaT profiles, separate fit and post-freeze evaluation commands."""
import argparse
import hashlib
import importlib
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
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "CATCH"))
sys.path.insert(0, str(ROOT / "experiments/swat"))
CACHE = ROOT / ".cache/swat"


def save(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def sources():
    names = [Path(__file__), ROOT / "experiments/swat/stable_mask.py"]
    names += sorted((ROOT / "CATCH/ts_benchmark/baselines/catch").rglob("*.py"))
    return {str(p.relative_to(ROOT)): sha(p) for p in names}


def configuration(profile):
    script = ROOT / f"CATCH/scripts/multivariate_detection/detect_{profile}/SWAT_script/CATCH.sh"
    tokens = shlex.split(script.read_text())
    return json.loads(tokens[tokens.index("--model-hyper-params") + 1]), script


def module_for(mode):
    module = importlib.import_module("ts_benchmark.baselines.catch.CATCH")
    original_model = module.CATCHModel
    class CheckedModel(original_model):
        def __init__(self, config):
            super().__init__(config)
            if mode == "stable":
                from stable_mask import install_stable_mask
                install_stable_mask(self.mask_generator)
        def forward(self, values):
            result = super().forward(values)
            if not all(torch.isfinite(value).all() for value in result):
                raise FloatingPointError("Nonfinite published forward; preserve failed attempt")
            return result
    module.CATCHModel = CheckedModel
    return module


def normal_frame():
    manifest = json.loads((CACHE / "manifest.json").read_text())
    values = np.load(CACHE / "features.npy", mmap_mode="r")
    return pd.DataFrame(values[:495000], columns=manifest["columns"]), manifest


def fit(args):
    from ts_benchmark.utils.random_utils import fix_random_seed
    torch.set_num_threads(args.threads)
    assert torch.cuda.is_available()
    args.out.mkdir(parents=True, exist_ok=False)
    started = time.perf_counter()
    receipt = dict(profile=args.profile, seed=args.seed, mode=args.mode,
                   parent_commit=subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True).strip(),
                   catch_commit=subprocess.check_output(["git", "-C", str(ROOT / "CATCH"), "rev-parse", "HEAD"], text=True).strip(),
                   sources=sources(), torch=torch.__version__, python=sys.version,
                   cuda_visible_devices=os.environ.get("CUDA_VISIBLE_DEVICES"),
                   gpu=torch.cuda.get_device_name(0), independent_calibration=False)
    save(args.out / "status.json", dict(status="RUNNING", **receipt))
    try:
        fix_random_seed(args.seed)
        config, script = configuration(args.profile)
        train, manifest = normal_frame()
        receipt.update(dataset=manifest, script=str(script.relative_to(ROOT)), script_sha256=sha(script))
        module = module_for(args.mode)
        original_stopping = module.EarlyStopping
        class RecordedStopping(original_stopping):
            def __call__(self, val_loss, model):
                if not np.isfinite(val_loss):
                    raise FloatingPointError("Nonfinite published validation loss")
                super().__call__(val_loss, model)
                with (args.out / "validation.jsonl").open("a") as stream:
                    stream.write(json.dumps(dict(loss=float(val_loss), best=float(self.val_loss_min))) + "\n")
            def save_checkpoint(self, val_loss, model):
                super().save_checkpoint(val_loss, model)
                torch.save(self.check_point, args.out / "checkpoint.pt")
        module.EarlyStopping = RecordedStopping
        model = module.CATCH(**config)
        torch.cuda.reset_peak_memory_stats()
        model.detect_fit(train, None)
        with (args.out / "scaler.pkl").open("wb") as stream:
            pickle.dump(model.scaler, stream)
        torch.save(dict(cpu=torch.get_rng_state(), cuda=torch.cuda.get_rng_state_all()), args.out / "inference_rng.pt")
        receipt.update(config=vars(model.config), checkpoint_sha256=sha(args.out / "checkpoint.pt"),
                       scaler_sha256=sha(args.out / "scaler.pkl"),
                       seconds=time.perf_counter()-started,
                       peak_gpu_bytes=torch.cuda.max_memory_allocated(),
                       peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
        save(args.out / "fit.json", receipt)
        save(args.out / "status.json", dict(status="COMPLETED", **receipt))
    except BaseException:
        save(args.out / "status.json", dict(status="FAILED", seconds=time.perf_counter()-started,
                                            traceback=traceback.format_exc(), **receipt))
        raise


def evaluate(args):
    from sklearn.metrics import average_precision_score, roc_auc_score
    from ts_benchmark.baselines.utils import anomaly_detection_data_provider
    from ts_benchmark.evaluation.metrics.classification_metrics_label import affiliation_f, f_score
    torch.set_num_threads(args.threads)
    freeze = json.loads(args.freeze.read_text())
    assert len(freeze["fits"]) == 6
    for row in freeze["fits"]:
        folder = ROOT / row["path"]
        assert sha(folder / "checkpoint.pt") == row["checkpoint_sha256"]
    meta = json.loads((args.out / "fit.json").read_text())
    assert sources() == meta["sources"], "Official implementation changed after fit"
    assert any((ROOT / r["path"]).resolve() == args.out.resolve() for r in freeze["fits"])
    module = module_for(meta["mode"])
    model = module.CATCH(**meta["config"])
    model.model = module.CATCHModel(model.config).cuda()
    checkpoint = torch.load(args.out / "checkpoint.pt", weights_only=True, map_location="cpu")
    model.early_stopping = SimpleNamespace(check_point=checkpoint)
    with (args.out / "scaler.pkl").open("rb") as stream:
        model.scaler = pickle.load(stream)
    train, manifest = normal_frame()
    xfit = pd.DataFrame(model.scaler.transform(train.iloc[:396000]), columns=train.columns)
    model.train_data_loader = anomaly_detection_data_provider(xfit, batch_size=model.config.batch_size,
                                                              win_size=model.config.seq_len, step=1, mode="train")
    data = np.load(CACHE / "features.npy", mmap_mode="r")
    test = pd.DataFrame(data[495000:], columns=manifest["columns"])
    y = np.load(CACHE / "labels.npy", mmap_mode="r")[495000:]
    rng = torch.load(args.out / "inference_rng.pt", weights_only=True)
    torch.set_rng_state(rng["cpu"])
    torch.cuda.set_rng_state_all(rng["cuda"])
    started = time.perf_counter()
    if meta["profile"] == "score":
        scores, _ = model.detect_score(test)
        padded = np.pad(scores, (0, len(y)-len(scores)))
        result = dict(roc_auc=float(roc_auc_score(y, padded)), average_precision=float(average_precision_score(y, padded)))
    else:
        predictions, scores = model.detect_label(test)
        padded = np.pad(predictions[3.0], (0, len(y)-len(scores)))
        result = dict(affiliation_f1=float(affiliation_f(y, padded)), f1=float(f_score(y, padded)), anomaly_ratio_percent=3.0)
        np.save(args.out / "published_predictions.npy", padded)
    assert np.isfinite(scores).all()
    np.save(args.out / "test_scores.npy", scores)
    result.update(profile=meta["profile"], seed=meta["seed"], mode=meta["mode"],
                  zero_padded_tail_points=len(y)-len(scores), seconds=time.perf_counter()-started,
                  freeze_sha256=sha(args.freeze), score_sha256=sha(args.out / "test_scores.npy"),
                  protocol="Published profile, native tail padding and native evaluator; no independent normal calibration")
    save(args.out / "published_metrics.json", result)
    print(json.dumps(result), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("prepare", "fit", "fit-auto", "evaluate"))
    parser.add_argument("--profile", choices=("score", "label"))
    parser.add_argument("--mode", choices=("released", "stable"), default="released")
    parser.add_argument("--seed", type=int, choices=(2021, 3021, 4021))
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--freeze", type=Path)
    args = parser.parse_args()
    if args.command == "prepare":
        from run import prepare
        prepare()
    elif args.command == "fit-auto":
        parent = args.out
        args.mode, args.out = "released", parent / "released"
        try:
            fit(args)
        except FloatingPointError:
            # Predeclared algebraic repair only; preserve the original failure.
            args.mode, args.out = "stable", parent / "stable"
            fit(args)
    elif args.command == "fit":
        fit(args)
    else:
        evaluate(args)


if __name__ == "__main__":
    main()
