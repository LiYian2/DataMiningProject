"""Small source/semantic checks for the experiment redesign; no model training.

Usage: python docs/collaboration/official_contract_probe.py /path/to/official/CATCH
Requires PyTorch only for the isolated, upstream RevIN forward check.
"""

import ast
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import shlex
import subprocess
import sys


def main():
    root = Path(sys.argv[1]).resolve()
    paths = [
        "ts_benchmark/baselines/catch/CATCH.py",
        "ts_benchmark/baselines/catch/models/CATCH_model.py",
        "ts_benchmark/baselines/catch/layers/RevIN.py",
        "ts_benchmark/baselines/catch/layers/channel_mask.py",
        "ts_benchmark/baselines/catch/layers/cross_channel_Transformer.py",
        "ts_benchmark/baselines/catch/utils/ch_discover_loss.py",
        "ts_benchmark/baselines/catch/utils/fre_rec_loss.py",
        "ts_benchmark/baselines/utils.py",
        "ts_benchmark/evaluation/strategy/anomaly_detect.py",
        "config/unfixed_detect_score_multi_config.json",
        "config/unfixed_detect_label_multi_config.json",
        "scripts/multivariate_detection/detect_score/SWAT_script/CATCH.sh",
        "scripts/multivariate_detection/detect_label/SWAT_script/CATCH.sh",
    ]
    source = {p: (root / p).read_text() for p in paths}
    tree = ast.parse(source[paths[0]])
    defaults = next(
        ast.literal_eval(n.value)
        for n in tree.body
        if isinstance(n, ast.Assign)
        and any(isinstance(t, ast.Name) and t.id == "DEFAULT_TRANSFORMER_BASED_HYPER_PARAMS"
                for t in n.targets)
    )
    configs = {}
    for mode in ("score", "label"):
        script = f"scripts/multivariate_detection/detect_{mode}/SWAT_script/CATCH.sh"
        argv = shlex.split(source[script])
        overrides = json.loads(argv[argv.index("--model-hyper-params") + 1])
        configs[mode] = {**defaults, **overrides}
    model_tree = ast.parse(source[paths[1]])
    revin_flag_read = any(
        isinstance(n, ast.Attribute) and n.attr == "revin"
        for n in ast.walk(model_tree)
    )
    p = 0.8
    blocked_weight = math.exp(-math.log(1e10) / math.sqrt(64))

    # Execute only the official RevIN module, with synthetic CPU tensors.
    import torch
    torch.set_num_threads(1)
    spec = importlib.util.spec_from_file_location("official_revin_probe", root / paths[2])
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    x = torch.arange(48, dtype=torch.float64).reshape(2, 8, 3) / 7
    shift = torch.tensor([13.0, -4.0, 2.0], dtype=torch.float64).reshape(1, 1, 3)
    a = module.RevIN(3, affine=False, subtract_last=False)
    b = module.RevIN(3, affine=False, subtract_last=False)
    za, zb = a(x, "norm"), b(x + shift, "norm")
    # A fixed arbitrary normalized-space map witnesses the algebra, not CATCH accuracy.
    ra = x - a(torch.tanh(za), "denorm")
    rb = x + shift - b(torch.tanh(zb), "denorm")
    normalization_error = (za - zb).abs().max().item()
    residual_error = (ra - rb).abs().max().item()
    assert normalization_error < 1e-12 and residual_error < 1e-12
    assert not revin_flag_read

    result = {
        "scope": "Source inventory, analytical counterexamples, isolated official RevIN CPU check; no CATCH fit or full-model forward.",
        "official_root": str(root),
        "official_commit": subprocess.check_output(
            ["git", "-C", str(root), "rev-parse", "HEAD"], text=True).strip(),
        "official_worktree_status": subprocess.check_output(
            ["git", "-C", str(root), "status", "--porcelain"], text=True).strip(),
        "sha256": {p: hashlib.sha256((root / p).read_bytes()).hexdigest() for p in paths},
        "resolved_model_defaults_plus_script_overrides": configs,
        "model_reads_config_revin_flag": revin_flag_read,
        "revin_translation_check": {
            "dtype": "float64", "shape": list(x.shape),
            "normalized_input_max_abs_difference": normalization_error,
            "residual_max_abs_difference_for_fixed_normalized_map": residual_error,
        },
        "analytical_witnesses_not_measured_learned_behavior": {
            "sigmoid_output_p": p,
            "released_hard_keep_probability": p * p / (p * p + (1 - p) ** 2),
            "masked_attention_head_dim": 64,
            "blocked_attention_total_C50_one_allowed_zero_logit": 49 * blocked_weight / (1 + 49 * blocked_weight),
            "complex_residual_1_plus_i_released_abs": abs(complex(1, 1)),
            "complex_residual_1_plus_i_separate_real_imag_L1": 2,
            "regularizer_C3_two_off_diagonal_edges_released": 2 / (3 * 2),
            "regularizer_C3_two_off_diagonal_edges_formula_Frobenius": math.sqrt(2) / 3,
        },
    }
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
