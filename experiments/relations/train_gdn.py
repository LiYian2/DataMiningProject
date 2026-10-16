"""Normal-only GDN adaptation and persistence, with frozen calibration."""
import json
import os
from pathlib import Path
import pickle
import time
import traceback

import numpy as np
import pandas as pd
import torch

from common import ROOT, DATA, SPLITS, WIDTH, load_arrays, period_segments, sha, write_json
from gdn_model import GDN, check_port

HERE = Path(__file__).parent
OUT = ROOT / 'results/relations/gdn-2021'
CONFIG = {'nodes': 50, 'width': 5, 'dim': 64, 'topk': 5, 'seed': 2021,
          'batch_size': 256, 'maximum_epochs': 30, 'patience': 5, 'lr': .001}


def histories(values, indices):
    """Every row t contains [t-5,t); no current or future observation."""
    return values[indices[:, None] + torch.arange(-5, 0, device=values.device)].transpose(1, 2).contiguous()


def residuals(model, values, start, end):
    assert start >= 5 and end <= len(values)
    if model is not None:
        model.eval()
    chunks = []
    with torch.inference_mode():
        for offset in range(start, end, 1024):
            indices = torch.arange(offset, min(offset + 1024, end), device=values.device)
            prediction = values[indices - 1, :15] if model is None else model(histories(values, indices))[:, :15]
            error = values[indices, :15] - prediction
            assert torch.isfinite(error).all()
            chunks.append(error.cpu().numpy())
    return np.ascontiguousarray(np.concatenate(chunks), dtype=np.float32)


def robust_channels(error, median, iqr):
    transformed = (np.abs(error.astype(np.float64)) - median) / (iqr + .01)
    result = np.full_like(transformed, np.nan)
    # Fixed four-point causal average. No artificial zero warm-up scores.
    result[3:] = (transformed[:-3] + transformed[1:-2] + transformed[2:-1] + transformed[3:]) / 4
    return result


def score_forms(error, median, iqr):
    return {'time': np.square(error.astype(np.float64)).mean(1),
            'robust': robust_channels(error, median, iqr).max(1)}


def summarize_normal(errors, folder, name):
    validation = np.abs(np.concatenate([errors['validation1'], errors['validation2']]).astype(np.float64))
    median = np.median(validation, axis=0)
    iqr = np.quantile(validation, .75, axis=0) - np.quantile(validation, .25, axis=0)
    np.savez(folder / 'robust_statistics.npz', median=median, iqr=iqr)
    scores = {role: score_forms(error, median, iqr) for role, error in errors.items()}
    limits = {form: float(np.nanquantile(np.r_[scores['calibration1'][form], scores['calibration2'][form]], .99))
              for form in ('time', 'robust')}
    rows = []
    for role, forms in scores.items():
        for form, score in forms.items():
            np.save(folder / f'{role}_{form}_scores.npy', score)
            valid = np.isfinite(score)
            alarm = score[valid] > limits[form]
            rows.append({'model': name, 'period': role, 'scoring': form,
                         'points': int(valid.sum()), 'score_warmup_excluded': int((~valid).sum()),
                         'threshold': limits[form], 'normal_fpr': float(alarm.mean()),
                         'mean_score': float(score[valid].mean()),
                         'alarm_episodes_per_hour': float(np.diff(np.r_[False, alarm].astype(int)).clip(0).sum()
                                                          / (len(alarm) / 3600))})
    pd.DataFrame(rows).to_csv(folder / 'normal_scores.csv', index=False)
    write_json(folder / 'thresholds.json', limits)
    targets = json.loads((DATA / 'columns.json').read_text())['targets']
    pd.DataFrame([{'period': role, 'target': target,
                   'mse': float(np.square(error.astype(np.float64)).mean(0)[channel])}
                  for role, error in errors.items() for channel, target in enumerate(targets)]
                 ).to_csv(folder / 'channel_mse.csv', index=False)
    return rows, limits


def partial_shifts(model, real, threshold, folder, name, device):
    targets = json.loads((DATA / 'columns.json').read_text())['targets']
    with (DATA / 'scaler.pkl').open('rb') as stream:
        scaler = pickle.load(stream)
    selected = np.linspace(0, len(real[3]) // WIDTH - 1, 8, dtype=int)
    cases = []
    for window in selected:
        a = int(window * WIDTH)
        prefix = max(0, a - 5)
        clean = np.array(real[3][prefix:a+WIDTH], order='C')
        lo = a - prefix + (WIDTH - 128) // 2
        # Forecast history includes the altered past, rather than only altering labels.
        baseline = residuals(model, torch.from_numpy(clean).to(device), 5, len(clean))[lo-5:lo-5+128]
        clean_alarm = np.square(baseline.astype(np.float64)).mean(1) > threshold
        for channel, target in enumerate(targets):
            for sign in (-1, 1):
                changed = clean.copy()
                changed[lo:lo+128, channel] += sign * 3
                error = residuals(model, torch.from_numpy(changed).to(device), 5, len(changed))[lo-5:lo-5+128]
                energy = np.square(error.astype(np.float64))
                alarm = energy.mean(1) > threshold
                rank = np.argsort(-energy.mean(0), kind='stable')
                raw = changed[lo:lo+128, channel] * scaler.scale_[channel] + scaler.mean_[channel]
                cases.append({'model': name, 'window': int(window), 'target': target, 'sign': sign,
                              'coverage': float(alarm.mean()),
                              'preexisting_alarm_coverage': float(clean_alarm.mean()),
                              'new_alarm_coverage': float((alarm & ~clean_alarm).mean()),
                              'hit': bool(alarm.any()), 'target_hit1': bool(rank[0] == channel),
                              'target_hit3': bool(channel in rank[:3]),
                              'joint_hit1': bool(alarm.any() and rank[0] == channel),
                              'joint_hit3': bool(alarm.any() and channel in rank[:3]),
                              'out_of_valve_bounds_fraction': float(((raw < 0) | (raw > 100)).mean())
                              if target.endswith('Z') and 'CV' in target else None})
    pd.DataFrame(cases).to_csv(folder / 'partial_shift_cases.csv', index=False)


def main():
    OUT.mkdir(parents=True, exist_ok=False)
    for name in ('train_gdn.py', 'gdn_model.py', 'GDN_LICENSE', 'GDN_SOURCE_MANIFEST.json',
                 'GDN_PROTOCOL.md', 'PROTOCOL.md', 'common.py'):
        (OUT / name).write_bytes((HERE / name).read_bytes())
    write_json(OUT / 'status.json', {'status': 'RUNNING', 'job_id': os.environ.get('SLURM_JOB_ID')})
    model = optimizer = batch = before_rng = None
    try:
        torch.set_num_threads(4)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        assert torch.cuda.is_available()
        check = check_port()
        fixture = torch.arange(60 * 50).reshape(60, 50).float()
        expected = fixture[5:10].T
        assert torch.equal(histories(fixture, torch.tensor([10]))[0], expected)
        changed = fixture.clone()
        changed[10:] += 100000
        assert torch.equal(histories(fixture, torch.tensor([10])), histories(changed, torch.tensor([10])))
        check['causal_history_check'] = 'target and all future rows changed; input history exactly unchanged'
        write_json(OUT / 'port_checks.json', check)
        write_json(OUT / 'config.json', CONFIG)
        real, _ = load_arrays()
        device = torch.device('cuda')
        arrays = {r: torch.from_numpy(np.array(real[r], order='C')).to(device) for r in (1, 2, 3)}
        fit_end = SPLITS['fit'][1]
        fit = torch.cat([arrays[1][:fit_end], arrays[2][:fit_end]])
        eligible = torch.cat([torch.arange(5, fit_end), torch.arange(fit_end + 5, 2 * fit_end)])
        assert len(eligible) == 393206
        torch.manual_seed(2021)
        torch.cuda.manual_seed_all(2021)
        model = GDN().to(device)
        optimizer = torch.optim.Adam(model.parameters(), lr=.001, weight_decay=0)
        best, stale, best_epoch, updates = float('inf'), 0, None, 0
        history = []
        begin = time.perf_counter()
        for epoch in range(30):
            torch.manual_seed(2021 + epoch)
            torch.cuda.manual_seed_all(2021 + epoch)
            order = eligible[torch.randperm(len(eligible), generator=torch.Generator().manual_seed(2021 + epoch))].to(device)
            model.train()
            loss_sum, seen, max_gradient = 0., 0, 0.
            for offset in range(0, len(order), 256):
                indices = order[offset:offset+256]
                batch = histories(fit, indices)
                before_rng = {'cpu': torch.get_rng_state(), 'cuda': torch.cuda.get_rng_state_all()}
                optimizer.zero_grad(set_to_none=True)
                output = model(batch)
                assert torch.isfinite(output).all()
                loss = torch.square(output[:, :15] - fit[indices, :15]).mean()
                assert torch.isfinite(loss)
                loss.backward()
                gradient = torch.nn.utils.clip_grad_norm_(model.parameters(), float('inf'), error_if_nonfinite=True)
                optimizer.step()
                loss_sum += float(loss.detach()) * len(indices)
                seen += len(indices)
                max_gradient = max(max_gradient, float(gradient))
                updates += 1
            validation = [float(np.square(residuals(model, arrays[r], *SPLITS['validation']).astype(np.float64)).mean())
                          for r in (1, 2)]
            value = float(np.mean(validation))
            history.append({'epoch': epoch+1, 'updates': updates, 'training_mse': loss_sum/seen,
                            'validation1_mse': validation[0], 'validation2_mse': validation[1],
                            'validation_mse': value, 'maximum_gradient_norm': max_gradient})
            if value < best:
                best, best_epoch, stale = value, epoch+1, 0
                torch.save(model.state_dict(), OUT / 'checkpoint.pt')
            else:
                stale += 1
            write_json(OUT / 'training.json', history)
            print(history[-1], flush=True)
            if stale >= 5:
                break
        fit_seconds = time.perf_counter() - begin
        model.load_state_dict(torch.load(OUT / 'checkpoint.pt', map_location=device, weights_only=True))
        model.eval()
        neighbors, valid = model.graph()
        columns = json.loads((DATA / 'columns.json').read_text())['all']
        pd.DataFrame([{'target': columns[i], 'source': columns[int(j)]}
                      for i in range(50) for j in neighbors[i][valid[i]].tolist()]
                     ).to_csv(OUT / 'learned_edges.csv', index=False)
        all_rows, ranges = [], {}
        for name, predictor in [('gdn', model), ('persistence', None)]:
            folder = OUT / name
            folder.mkdir()
            errors = {}
            for role, record, a, b in period_segments(real):
                start = max(a, 5)
                errors[role] = residuals(predictor, arrays[record], start, b)
                ranges[role] = {'record': record, 'start': start, 'end': b,
                                'forecast_warmup_excluded': start-a}
                np.save(folder / f'{role}_residuals.npy', errors[role])
            rows, limits = summarize_normal(errors, folder, name)
            all_rows.extend(rows)
            partial_shifts(predictor, real, limits['time'], folder, name, device)
        pd.DataFrame(all_rows).to_csv(OUT / 'normal_scores.csv', index=False)
        write_json(OUT / 'ranges.json', ranges)
        write_json(OUT / 'manifest.json', {
            'parameters': sum(p.numel() for p in model.parameters()), 'fit_examples_per_epoch': len(eligible),
            'epochs': len(history), 'best_epoch': best_epoch, 'updates': updates, 'fit_seconds': fit_seconds,
            'best_validation_mse': best, 'normal_only': True, 'train4_used': False,
            'total_seconds': time.perf_counter()-begin, 'gpu': torch.cuda.get_device_name(0),
            'peak_gpu_allocated_bytes': torch.cuda.max_memory_allocated(),
            'checkpoint_sha256': sha(OUT / 'checkpoint.pt'), 'data_manifest_sha256': sha(DATA / 'manifest.json'),
            'protocol_sha256': sha(HERE / 'GDN_PROTOCOL.md'),
            'source_sha256': {name: sha(HERE / name) for name in ('train_gdn.py', 'gdn_model.py')}})
        write_json(OUT / 'status.json', {'status': 'COMPLETED', 'job_id': os.environ.get('SLURM_JOB_ID')})
    except Exception:
        write_json(OUT / 'status.json', {'status': 'FAILED', 'traceback': traceback.format_exc()})
        if model is not None:
            torch.save({'model': model.state_dict(), 'optimizer': optimizer.state_dict() if optimizer else None,
                        'batch': batch, 'pre_forward_rng': before_rng}, OUT / 'failure_state.pt')
        raise


if __name__ == '__main__':
    main()
