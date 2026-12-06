#!/usr/bin/env python3
"""A small real-data training/inference check; this is not a paper reproduction."""
import argparse
import importlib.metadata
import json
import os
import subprocess
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "CATCH"))
parser = argparse.ArgumentParser()
parser.add_argument("--require-cuda", action="store_true")
args = parser.parse_args()

import numpy as np
import pandas as pd
import torch
from ts_benchmark.baselines.catch import CATCH
from ts_benchmark.data.utils import read_data
from ts_benchmark.evaluation.metrics import classification_metrics_label
from ts_benchmark.evaluation.evaluator import Evaluator
from ts_benchmark.pipeline import pipeline
from ts_benchmark.report import report
from ts_benchmark.utils.random_utils import fix_random_seed
from ts_benchmark.utils.parallel.sequential_backend import SequentialBackend

# Exercise scheduler GPU remapping before CUDA is initialized.
original_env = {key: os.environ.get(key) for key in ("SLURM_JOB_ID", "CUDA_VISIBLE_DEVICES")}
try:
    os.environ["SLURM_JOB_ID"] = "smoke-check"
    os.environ["CUDA_VISIBLE_DEVICES"] = "3,7"
    SequentialBackend(gpu_devices=[1]).init()
    assert os.environ["CUDA_VISIBLE_DEVICES"] == "7"
    os.environ["CUDA_VISIBLE_DEVICES"] = "3"
    try:
        SequentialBackend(gpu_devices=[1]).init()
    except ValueError:
        pass
    else:
        raise AssertionError("GPU outside the Slurm allocation must be rejected")
finally:
    for key, value in original_env.items():
        if value is None:
            os.environ.pop(key, None)
        else:
            os.environ[key] = value
if os.environ.get("SLURM_JOB_ID") and os.environ.get("CUDA_VISIBLE_DEVICES"):
    allocated_gpu = os.environ["CUDA_VISIBLE_DEVICES"].split(",")[0]
    SequentialBackend(gpu_devices=[0]).init()
    assert os.environ["CUDA_VISIBLE_DEVICES"] == allocated_gpu
if args.require_cuda and not torch.cuda.is_available():
    raise RuntimeError("GPU validation requires CUDA, but no GPU is visible")
torch.set_num_threads(4)
fix_random_seed(2021)
versions = {name: importlib.metadata.version(name) for name in ("torch", "numpy", "pandas", "scipy", "scikit-learn", "ray", "dash", "einops")}
print(json.dumps({"python": sys.version, "versions": versions, "cuda": torch.version.cuda, "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None}, indent=2), flush=True)
subprocess.run([sys.executable, str(ROOT / "CATCH/scripts/run_benchmark.py"), "--help"], check=True, stdout=subprocess.DEVNULL)
actual = np.zeros(256)
actual[32:64] = actual[128:160] = 1
evaluator = Evaluator([{"name": name} for name in classification_metrics_label.__all__])
metrics, metric_log = evaluator.evaluate_with_log(actual, actual.copy())
assert not metric_log and np.isfinite(metrics).all(), (metrics, metric_log)

data = read_data(str(ROOT / "dataset/anomaly_detect/data/MSL.csv"))
assert "label" in data.columns and np.isfinite(data.to_numpy()).all()
features = data.drop(columns="label").reset_index(drop=True)
# Enough windows for the upstream mask update interval (at least ten batches).
train = features.iloc[:1280].copy()
test = features.iloc[1280:1536].copy()
model = CATCH(seq_len=64, patch_size=16, patch_stride=8,
              d_model=32, d_ff=64, cf_dim=16, head_dim=16,
              n_heads=1, e_layers=1, batch_size=32, num_epochs=1,
              anomaly_ratio=5.0)
model.detect_fit(train, None)
scores, _ = model.detect_score(test)
labels, label_scores = model.detect_label(test)
assert scores.shape == (len(test),) and np.isfinite(scores).all()
assert label_scores.shape == (len(test),) and np.isfinite(label_scores).all()
assert labels[5.0].shape == scores.shape and set(np.unique(labels[5.0])) <= {0, 1}
result = {"status": "PASS", "dataset": "MSL.csv", "full_data_shape": list(data.shape), "train_rows": len(train), "test_rows": len(test), "versions": versions, "cuda": torch.version.cuda, "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None, "finite_scores": True, "label_metrics_tested": evaluator.metric_names, "benchmark_cli": "PASS"}
print(json.dumps(result, indent=2), flush=True)
(ROOT / "logs").mkdir(exist_ok=True)
(ROOT / "logs/smoke-result.json").write_text(json.dumps(result, indent=2) + "\n")
