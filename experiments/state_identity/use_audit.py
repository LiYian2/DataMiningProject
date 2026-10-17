"""Fixed-checkpoint normal-only interface use; no candidate or threshold change."""
import gc
import json
from pathlib import Path
import shutil
import time
import traceback

import numpy as np
import pandas as pd
import torch

from pilot import HERE, ROOT, OUT, ARMS, build, freeze, load_arrays, inputs, WIDTH, state_digest, sha, write_json
from path_pilot import infer_targets


def main():
    out = OUT / 'use-audit-v1'
    out.mkdir(exist_ok=False)
    write_json(out / 'status.json', dict(status='RUNNING'))
    started = time.perf_counter()
    try:
        freeze(out)
        for name in ('use_audit.py', 'USE_AUDIT.md'):
            shutil.copyfile(HERE / name, out / name)
        torch.set_num_threads(4)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        real, noise = load_arrays()
        columns = json.loads((ROOT / 'results/relations/normal-data-2021/columns.json').read_text())
        specs = json.loads((ROOT / 'results/observability/hai-cpu-v1/case_specs.json').read_text())
        starts = sorted({s['absolute_start'] for s in specs})
        assert len(starts) == 4
        changes, amplitudes, weights, checks = [], [], [], []
        for arm in ARMS:
            folder = OUT / f'{arm}-2021-v1'
            assert json.loads((folder / 'status.json').read_text())['status'] == 'COMPLETED'
            model, handles, _ = build(arm)
            model.load_state_dict(torch.load(folder / 'checkpoint.pt', map_location='cpu', weights_only=True))
            before = state_digest(model)
            flags = (model.state_identity.identity, model.state_identity.state)
            gradient_flags = [p.requires_grad for p in model.parameters()]
            raw = {}
            handles.append(model.mask_generator.register_forward_pre_hook(
                lambda _module, args: raw.update(tokens=args[0].detach()), prepend=True))
            saved = np.load(folder / 'train3_residuals.npy', mmap_mode='r')
            adapter = model.state_identity
            weights.append(dict(arm=arm, mask_token_rms=float(adapter.mask_token.detach().square().mean().sqrt()),
                identity_embedding_rms=float(adapter.target_residual.weight.detach().square().mean().sqrt()),
                state_projection_rms=float(adapter.state_projection.weight.detach().square().mean().sqrt())))
            for start in starts:
                x = inputs(real, noise, 'existing', 3, slice(start, start+WIDTH))
                rng = 2021+300000+start//WIDTH
                baseline = infer_targets(model, x, rng)
                assert np.array_equal(baseline, saved[start//WIDTH])
                with torch.inference_mode():
                    raw_rms = raw['tokens'].square().mean((0, 2)).sqrt().cpu().numpy()
                    projected = float(adapter.state) * adapter.state_projection(adapter.last_features)
                    state_rms = projected.square().mean((0, 2)).sqrt().cpu().numpy()
                for j, channel in enumerate(columns['base']):
                    amplitudes.append(dict(arm=arm, window=start//WIDTH, channel=channel,
                        raw_fft_token_rms=float(raw_rms[j]), state_offset_rms=float(state_rms[j])))
                for factor in ('identity', 'state'):
                    if not getattr(adapter, factor):
                        continue
                    setattr(adapter, factor, False)
                    altered = infer_targets(model, x, rng)
                    setattr(adapter, factor, True)
                    delta = baseline.astype(np.float64)-altered.astype(np.float64)
                    for j, target in enumerate(columns['targets']):
                        change = delta[:, j]
                        changes.append(dict(arm=arm, disabled_factor=factor, window=start//WIDTH, target=target,
                            prediction_change_rmse=float(np.sqrt(np.square(change).mean())),
                            prediction_mean_change=float(change.mean()),
                            centered_change_rmse=float(change.std()),
                            baseline_residual_rmse=float(np.sqrt(np.square(baseline[:, j].astype(np.float64)).mean()))))
            assert state_digest(model) == before
            assert (adapter.identity, adapter.state) == flags
            assert [p.requires_grad for p in model.parameters()] == gradient_flags
            checks.append(dict(arm=arm, clean_windows=4, exact_saved_replay=True, weights_and_flags_unchanged=True,
                checkpoint_sha256=json.loads((folder / 'manifest.json').read_text())['checkpoint_sha256']))
            for handle in handles:
                handle.remove()
            del model, adapter, saved, raw, projected
            gc.collect()
            torch.cuda.empty_cache()
        pd.DataFrame(changes).to_csv(out / 'prediction_changes.csv', index=False)
        pd.DataFrame(amplitudes).to_csv(out / 'token_amplitudes.csv', index=False)
        pd.DataFrame(weights).to_csv(out / 'adapter_norms.csv', index=False)
        write_json(out / 'checks.json', checks)
        write_json(out / 'manifest.json', dict(source_sha256={n: sha(HERE / n) for n in ('use_audit.py', 'USE_AUDIT.md')},
            main_freeze_sha256=sha(HERE / 'FREEZE.json'), windows=starts, input_window_equivalents_per_forward=15,
            forward_calls=32, new_fits=0, candidate_gate_changed=False, recalibration=False,
            attack_data_used=False, train4_used=False, elapsed_seconds=time.perf_counter()-started))
        write_json(out / 'status.json', dict(status='COMPLETED'))
    except Exception:
        write_json(out / 'status.json', dict(status='FAILED', traceback=traceback.format_exc()))
        raise


if __name__ == '__main__':
    main()
