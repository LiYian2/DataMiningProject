"""Normal-only comparison of disjoint eight-draw estimates and their sixteen-draw union."""
import argparse
import json
from pathlib import Path
import time

import numpy as np
import torch

from . import inference
from .data import sha256
from .train import normal_data, validation_windows, batch_windows, write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()
    assert not args.out.exists()
    torch.set_num_threads(args.threads)
    model, payload = inference.load_model(args.checkpoint, args.device)
    for name, expected in payload["contract"]["source_sha256"].items():
        assert sha256(Path(__file__).parent / name) == expected, name
    manifest, arrays, timestamps, _ = normal_data(args.data_dir, payload["input"])
    windows = validation_windows(manifest, model.config.seq_len)
    original_sampler = inference.paired_gumbels
    rows, elapsed, score_a, score_b, variance = [], [0., 0.], [], [], []
    for start in range(0, len(windows), args.batch_size):
        subset = windows[start:start+args.batch_size]
        values, identities = batch_windows(arrays, timestamps, subset, model.config.seq_len)
        estimates = []
        for group in (0, 1):
            def sampler(training_seed, sample_ids, targets, draw, **kwargs):
                return original_sampler(training_seed, sample_ids, targets, draw + 8 * group, **kwargs)
            inference.paired_gumbels = sampler
            if args.device.startswith("cuda"):
                torch.cuda.synchronize()
            tick = time.perf_counter()
            result = inference.predict_windows(model, values, identities, payload["seed"],
                                               draws=8, batch_size=args.batch_size)
            if args.device.startswith("cuda"):
                torch.cuda.synchronize()
            elapsed[group] += time.perf_counter()-tick
            estimates.append(result)
        a, b = estimates
        score_a.extend(a["energy"].mean(-1, dtype=np.float64).ravel())
        score_b.extend(b["energy"].mean(-1, dtype=np.float64).ravel())
        mean_difference = a["mean_prediction"].astype(np.float64) - b["mean_prediction"].astype(np.float64)
        union_variance = (a["prediction_variance"].astype(np.float64) +
                          b["prediction_variance"].astype(np.float64)) / 2 + mean_difference ** 2 / 4
        variance.extend(union_variance.mean(-1).ravel())
    inference.paired_gumbels = original_sampler
    a, b, var = map(np.asarray, (score_a, score_b, variance))
    union = (a+b)/2
    # This is a diagnostic validation percentile, never an independent calibration threshold.
    threshold = float(np.quantile(union, .99, method="linear"))
    flips_ab = float(np.mean((a > threshold) != (b > threshold)))
    flips_union = max(float(np.mean((value > threshold) != (union > threshold))) for value in (a, b))
    relative_rms = float(np.sqrt(np.mean((a-b)**2)) / max(np.sqrt(np.mean(union**2)), 1e-12))
    recommend16 = flips_ab > .005 or relative_rms > .05
    output = dict(status="COMPLETED", normal_only=True, split="validation", checkpoint=str(args.checkpoint),
                  checkpoint_sha256=sha256(args.checkpoint), data_manifest_sha256=sha256(args.data_dir / "manifest.json"),
                  windows=len(windows), scored_target_mean_points=len(a),
                  draw_groups=[[0, 7], [8, 15]], union_draws=16,
                  eight_draw_seconds=elapsed, sixteen_draw_union_seconds=sum(elapsed),
                  validation_diagnostic_threshold_q99=threshold,
                  independent_eight_draw_flip_fraction=flips_ab,
                  max_eight_vs_sixteen_flip_fraction=flips_union,
                  independent_eight_relative_rms_difference=relative_rms,
                  mean_prediction_variance_component=float(var.mean()), mean_time_score=float(union.mean()),
                  recommend_draws=16 if recommend16 else 8,
                  decision_rule="All project cells use16 if any ten-cell pilot has disjoint8-draw q99 flips>.005 or score relative RMS difference>.05; otherwise8",
                  threshold_is_independent_calibration=False,
                  source_sha256=sha256(Path(__file__)))
    write_json(args.out, output)
    print(json.dumps(output), flush=True)


if __name__ == "__main__":
    main()
