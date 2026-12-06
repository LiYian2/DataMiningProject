"""A bounded, target-preserving trained CATCH mask screen; normal data only.

This deliberately uses a fixed, subsampled optimization budget. It is a mechanism
screen, not a replacement for the saved official reproduction or full convergence.
"""
import argparse
import gc
import hashlib
import json
import os
from pathlib import Path
import pickle
import sys
import time
import traceback
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import StandardScaler

from audit_normal import write_json
from tracking_common import ROOT, SOURCE, COMMANDS, POSITIONS, normal_record, sha
from trained_mask_model import MODES, install_control, target_loss

sys.path.insert(0, str(ROOT / 'CATCH'))
sys.path.insert(0, str(ROOT / 'experiments/swat'))
from provenance import read_provenance
from ts_benchmark.baselines.catch.models.CATCH_model import CATCHModel

HERE = Path(__file__).parent
WIDTH = 2048
CHECKPOINT_SOURCE = ROOT / 'results/hai/expanded-2021/catch-score'


def seed(value):
    torch.manual_seed(value)
    torch.cuda.manual_seed_all(value)


def initial_model(config, mode):
    seed(2021)
    model = CATCHModel(config)
    digest = hashlib.sha256()
    for key, value in model.state_dict().items():
        digest.update(key.encode())
        digest.update(memoryview(value.numpy()).cast('B'))
    install_control(model, mode)
    return model.cuda(), digest.hexdigest()


def infer(model, window, rng_seed):
    model.eval()
    seed(rng_seed)
    with torch.inference_mode():
        x = torch.from_numpy(window[None]).cuda()
        output, frequency, dc = model(x)
        assert torch.isfinite(output).all() and torch.isfinite(frequency).all() and torch.isfinite(dc)
        residual = (x-output)[0, :, :15].cpu().numpy().astype(np.float64)
        mask = model.mask_generator.last_mask
        c = mask.shape[-1]
        off = ~torch.eye(c, device=mask.device, dtype=torch.bool)
        density = float(mask[:, off].mean())
        variation = float(mask[:, off].std(dim=0, correction=0).mean())
    return residual, density, variation


def preflight(out, config, x):
    begin = time.perf_counter()
    model, initial_digest = initial_model(config, MODES[0])
    tensor = torch.from_numpy(np.stack([x[:WIDTH], x[64:64+WIDTH]])).cuda()
    rows, rng_after = [], None
    for mode in MODES:
        install_control(model, mode)
        model.train()
        model.zero_grad(set_to_none=True)
        seed(2021)
        output, frequency, dc = model(tensor)
        assert torch.isfinite(output).all() and torch.isfinite(frequency).all() and torch.isfinite(dc)
        changed = output.detach().clone(); changed[:, :, 15:] += 100
        assert torch.equal(target_loss(output.detach(), tensor), target_loss(changed, tensor))
        mask = model.mask_generator.last_mask.reshape(2, model.mask_generator.patch_count, 21, 21)
        assert torch.all(mask.diagonal(dim1=-2, dim2=-1) == 1)
        if mode == 'shared':
            assert torch.equal(mask, mask[:, :1].expand_as(mask))
        elif mode == 'independent':
            assert torch.equal(mask, torch.eye(21, device='cuda').expand_as(mask))
        elif mode == 'dependent':
            assert torch.all(mask == 1)
        after = torch.cuda.get_rng_state().cpu()
        if rng_after is None:
            rng_after = after
        else:
            assert torch.equal(after, rng_after), 'All modes must consume matching RNG before later dropout'
        loss = target_loss(output, tensor)+config.dc_lambda*dc
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), float('inf'), error_if_nonfinite=True)
        rows.append({'mode': mode, 'loss': float(loss.detach()), 'gradient_norm': float(norm),
            'parameters': sum(p.numel() for p in model.parameters()),
            'parameters_with_gradient': sum(p.numel() for p in model.parameters() if p.grad is not None)})
    assert len({r['parameters'] for r in rows}) == 1
    pd.DataFrame(rows).to_csv(out / 'checks.csv', index=False)
    write_json(out / 'manifest.json', {'checks': rows, 'initial_state_sha256': initial_digest,
        'gpu': torch.cuda.get_device_name(0), 'elapsed_seconds': time.perf_counter()-begin,
        'peak_gpu_allocated_bytes': torch.cuda.max_memory_allocated(),
        'protocol_sha256': sha(HERE / 'TRAINED_MASK_PROTOCOL.md')})
    print(pd.DataFrame(rows).to_string(index=False), flush=True)


def evaluate(model, mode, folder, data, cfg, scaler):
    thresholds, residuals, rows, masks = {}, {}, [], []
    parts = {'threshold': (data[1][cfg['threshold_start']:cfg['threshold_end']], 0),
             'train2': (data[2], 2), 'train3': (data[3], 3)}
    for period, (values, record) in parts.items():
        blocks = []
        for w in range(len(values)//WIDTH):
            error, density, variation = infer(model, values[w*WIDTH:(w+1)*WIDTH], 2021+record*100000+w)
            blocks.append(error)
            masks.append({'model': mode, 'period': period, 'window': w,
                          'off_diagonal_density': density, 'across_patch_mask_std': variation})
        residuals[period] = np.stack(blocks)
        score = np.square(residuals[period]).mean(2).ravel()
        if period == 'threshold':
            thresholds[mode] = float(np.quantile(score, .99))
        alarm = score > thresholds[mode]
        episodes = np.diff(np.r_[False, alarm].astype(int)).clip(0).sum()
        np.save(folder / f'{period}_scores.npy', score)
        np.save(folder / f'{period}_residuals.npy', residuals[period].astype(np.float32))
        rows.append({'model': mode, 'period': period, 'points': len(score),
            'excluded_tail': len(values)-len(score), 'normal_fpr': float(alarm.mean()),
            'false_alarm_episodes_per_hour': float(episodes/(len(score)/3600)),
            'threshold': thresholds[mode]})
    pd.DataFrame(rows).to_csv(folder / 'normal_transfer.csv', index=False)
    pd.DataFrame(masks).to_csv(folder / 'mask_statistics.csv', index=False)
    cases, invariance = [], []
    for record in (2, 3):
        base = residuals[f'train{record}']
        windows = np.linspace(0, len(base)-1, cfg['counterfactual_windows'], dtype=int)
        for k, w in enumerate(windows):
            a = int(w*WIDTH)
            clean = base[w]
            clean_alarm = np.square(clean).mean(1) > thresholds[mode]
            left = (WIDTH-128)//2
            for j, target in enumerate(cfg['targets']):
                for sign in (-1, 1):
                    changed = data[record][a:a+WIDTH].copy()
                    changed[left:left+128, j] += sign*3
                    error, _, _ = infer(model, changed, 2021+record*100000+int(w))
                    energy = np.square(error[left:left+128])
                    alarm = energy.mean(1) > thresholds[mode]
                    rank = np.argsort(-energy.mean(0), kind='stable')
                    raw = changed[left:left+128, j]*scaler.scale_[j]+scaler.mean_[j]
                    outside = float(((raw < 0) | (raw > 100)).mean()) if target in POSITIONS else 0.
                    cases.append({'model': mode, 'record': record, 'window': int(w), 'target': target,
                        'target_group': 'valve' if target in POSITIONS else 'other', 'sign': sign, 'length': 128,
                        'coverage': float(alarm.mean()),
                        'new_alarm_coverage': float((alarm & ~clean_alarm[left:left+128]).mean()),
                        'hit': bool(alarm.any()), 'target_hit1': bool(rank[0] == j),
                        'target_hit3': bool(j in rank[:3]), 'joint_hit1': bool(alarm.any() and rank[0] == j),
                        'joint_hit3': bool(alarm.any() and j in rank[:3]), 'outside_valve_range_fraction': outside})
                    if k in (0, len(windows)-1) and j in (0, 9):
                        shifted = data[record][a:a+WIDTH].copy(); shifted[:, j] += sign*3
                        full, _, _ = infer(model, shifted, 2021+record*100000+int(w))
                        difference = float(np.max(np.abs(full-clean)))
                        invariance.append({'record': record, 'window': int(w), 'target': target, 'sign': sign,
                            'max_residual_difference': difference, 'tolerance': 5e-4})
                        assert difference < 5e-4, 'Actual full-shift check exceeds declared numerical tolerance'
        print(f'{mode}: perturbations complete for train{record}', flush=True)
    cases = pd.DataFrame(cases)
    cases.to_csv(folder / 'partial_shift_cases.csv', index=False)
    cases.groupby(['model','record']).agg(cases=('hit','size'), coverage=('coverage','mean'),
        new_alarm_coverage=('new_alarm_coverage','mean'), hit=('hit','mean'), target_hit1=('target_hit1','mean'),
        target_hit3=('target_hit3','mean'), joint_hit1=('joint_hit1','mean'), joint_hit3=('joint_hit3','mean'),
        outside_valve_range_fraction=('outside_valve_range_fraction','mean')).to_csv(folder / 'partial_shift_summary.csv')
    pd.DataFrame(invariance).to_csv(folder / 'full_shift_invariance.csv', index=False)
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--preflight', action='store_true')
    args = parser.parse_args()
    out = ROOT / ('results/context/trained-mask-preflight-2021' if args.preflight else 'results/context/trained-mask-screen-2021')
    out.mkdir(parents=True, exist_ok=False)
    for name in ['trained_mask.py', 'trained_mask_model.py', 'tracking_common.py', 'pilot_config.json', 'TRAINED_MASK_PROTOCOL.md']:
        (out / name).write_bytes((HERE / name).read_bytes())
    write_json(out / 'status.json', {'status': 'RUNNING', 'job_id': os.environ.get('SLURM_JOB_ID')})
    model, optimizer, batch, batch_rng = None, None, None, None
    try:
        assert torch.cuda.is_available()
        torch.set_num_threads(4)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        provenance = read_provenance()
        write_json(out / 'source_provenance.json', provenance)
        cfg = json.loads((HERE / 'pilot_config.json').read_text())
        config = json.loads((CHECKPOINT_SOURCE / 'metadata.json').read_text())['hyperparameters']
        config.update(c_in=21, enc_in=21, dec_in=21, c_out=21)
        config = SimpleNamespace(**config)
        assert config.seq_len == WIDTH and config.auxi_lambda == config.score_lambda == 0 and not config.affine
        write_json(out / 'backbone_config.json', vars(config))
        columns = cfg['targets']+COMMANDS
        one = normal_record(1)
        scaler = StandardScaler().fit(one[columns].iloc[:cfg['fit_end']])
        data = {1: scaler.transform(one[columns]).astype(np.float32)}
        if args.preflight:
            preflight(out, config, data[1])
            write_json(out / 'status.json', {'status': 'COMPLETED', 'job_id': os.environ.get('SLURM_JOB_ID')})
            return
        checks = ROOT / 'results/context/trained-mask-preflight-2021'
        assert json.loads((checks / 'status.json').read_text())['status'] == 'COMPLETED'
        for name in ['trained_mask.py', 'trained_mask_model.py', 'TRAINED_MASK_PROTOCOL.md']:
            assert sha(checks / name) == sha(HERE / name)
        for i in (2, 3):
            data[i] = scaler.transform(normal_record(i)[columns]).astype(np.float32)
        with (out / 'scaler.pkl').open('xb') as stream:
            pickle.dump(scaler, stream)
        starts = np.arange(0, cfg['fit_end']-WIDTH+1, 64)
        assert len(starts) == 2631
        np.save(out / 'training_window_starts.npy', starts)
        validation = data[1][cfg['fit_end']:cfg['validation_end']]
        summaries, digests = [], []
        for mode in MODES:
            folder = out / mode; folder.mkdir()
            start_time = time.perf_counter()
            torch.cuda.reset_peak_memory_stats()
            model, digest = initial_model(config, mode)
            digests.append(digest)
            assert len(set(digests)) == 1
            main_params = [p for name, p in model.named_parameters() if 'mask_generator' not in name]
            optimizer = torch.optim.Adam([{'params': main_params, 'lr': 1e-4},
                                          {'params': model.mask_generator.parameters(), 'lr': 1e-5}])
            best, history, updates = float('inf'), [], 0
            for epoch in range(3):
                generator = np.random.default_rng(2021+epoch)
                order = generator.permutation(starts)
                np.save(folder / f'epoch{epoch+1}_window_order.npy', order)
                losses = []
                for step, first in enumerate(range(0, len(order), 32)):
                    model.train()
                    idx = order[first:first+32, None]+np.arange(WIDTH)[None, :]
                    batch = torch.from_numpy(data[1][idx]).cuda()
                    seed(2021+epoch*100000+step)
                    batch_rng = {'cpu': torch.get_rng_state(), 'cuda': torch.cuda.get_rng_state_all()}
                    optimizer.zero_grad(set_to_none=True)
                    output, frequency, dc = model(batch)
                    assert torch.isfinite(output).all() and torch.isfinite(frequency).all() and torch.isfinite(dc)
                    rec = target_loss(output, batch)
                    loss = rec+config.dc_lambda*dc
                    assert torch.isfinite(loss)
                    loss.backward()
                    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), float('inf'), error_if_nonfinite=True)
                    active = sum(p.numel() for p in model.parameters() if p.grad is not None)
                    optimizer.step()
                    losses.append([float(loss.detach()), float(rec.detach()), float(dc.detach()), float(norm)])
                    updates += 1
                    del output, frequency, dc, rec, loss, norm
                validation_losses = []
                for w in range(len(validation)//WIDTH):
                    error, _, _ = infer(model, validation[w*WIDTH:(w+1)*WIDTH], 902021+w)
                    validation_losses.append(float(np.square(error).mean()))
                value = float(np.mean(validation_losses))
                assert np.isfinite(value)
                row = {'epoch': epoch+1, 'updates': updates, 'mean_loss': float(np.mean(losses, axis=0)[0]),
                       'mean_target_loss': float(np.mean(losses, axis=0)[1]),
                       'mean_contrastive_loss': float(np.mean(losses, axis=0)[2]),
                       'maximum_gradient_norm': float(np.max(losses, axis=0)[3]), 'validation_mse': value}
                history.append(row)
                if value < best:
                    best = value
                    torch.save(model.state_dict(), folder / 'checkpoint.pt')
                write_json(folder / 'training.json', history)
                print(mode, row, flush=True)
            assert updates == 249
            fit_seconds = time.perf_counter()-start_time
            del optimizer; optimizer = None
            model.zero_grad(set_to_none=True)
            state = torch.load(folder / 'checkpoint.pt', map_location='cpu', weights_only=True)
            model.load_state_dict(state); del state
            evaluation_start = time.perf_counter()
            summaries.extend(evaluate(model, mode, folder, data, cfg, scaler))
            write_json(folder / 'manifest.json', {'mode': mode, 'initial_state_sha256': digest,
                'parameters': sum(p.numel() for p in model.parameters()), 'parameters_with_gradient': active,
                'updates': updates, 'fit_seconds': fit_seconds, 'evaluation_seconds': time.perf_counter()-evaluation_start,
                'peak_gpu_allocated_bytes': torch.cuda.max_memory_allocated(), 'gpu': torch.cuda.get_device_name(0),
                'best_validation_mse': best, 'checkpoint_sha256': sha(folder / 'checkpoint.pt')})
            write_json(folder / 'status.json', {'status': 'COMPLETED'})
            pd.DataFrame(summaries).to_csv(out / 'normal_transfer.csv', index=False)
            del model, batch; model, batch = None, None
            gc.collect(); torch.cuda.empty_cache()
        write_json(out / 'manifest.json', {'normal_only': True, 'train4_used': False, 'modes': MODES,
            'protocol_sha256': sha(HERE / 'TRAINED_MASK_PROTOCOL.md'), 'columns': columns,
            'source_commit': provenance['commit'], 'screening_updates_per_model': 249,
            'validation_role': 'train2/train3 development; no real attack evaluation'})
        write_json(out / 'status.json', {'status': 'COMPLETED', 'job_id': os.environ.get('SLURM_JOB_ID')})
    except Exception:
        write_json(out / 'status.json', {'status': 'FAILED', 'job_id': os.environ.get('SLURM_JOB_ID'), 'traceback': traceback.format_exc()})
        if model is not None:
            torch.save({'model': model.state_dict(), 'optimizer': optimizer.state_dict() if optimizer is not None else None,
                        'batch': batch, 'pre_forward_rng': batch_rng}, out / 'failure_state.pt')
        raise


if __name__ == '__main__':
    main()
