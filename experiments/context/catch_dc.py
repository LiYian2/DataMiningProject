"""Conditional mean replacement on one saved CATCH checkpoint; normal data only."""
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

from audit_normal import pair, write_json

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'CATCH'))
sys.path.insert(0, str(ROOT / 'experiments/swat'))
from provenance import read_provenance
from stable_mask import install_stable_mask
from ts_benchmark.baselines.catch.models.CATCH_model import CATCHModel
from ts_benchmark.utils.random_utils import fix_random_seed

SOURCE = ROOT / 'results/context/conditional-pilot-2021'
CHECKPOINT = ROOT / 'results/hai/expanded-2021/catch-score'
OUT = ROOT / 'results/context/catch-dc-2021'


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def main():
    OUT.mkdir(parents=True, exist_ok=False)
    for filename in ['catch_dc.py', 'DC_PROTOCOL.md']:
        (OUT / filename).write_text(Path(__file__).with_name(filename).read_text())
    write_json(OUT / 'status.json', {'status': 'RUNNING', 'job_id': os.environ.get('SLURM_JOB_ID')})
    try:
        begin = time.perf_counter()
        assert torch.cuda.is_available()
        torch.set_num_threads(int(os.environ.get('SLURM_CPUS_PER_TASK', 4)))
        fix_random_seed(2021)
        provenance = read_provenance()
        cfg = json.loads((SOURCE / 'pilot_config.json').read_text())
        with (SOURCE / 'models.pkl').open('rb') as stream:
            saved = pickle.load(stream)
        with (CHECKPOINT / 'scaler.pkl').open('rb') as stream:
            scaler = pickle.load(stream)
        hai1, end1, alignment1 = pair(1)
        hai2, end2, alignment2 = pair(2)
        original_columns = json.loads((CHECKPOINT.parent / 'data_manifest.json').read_text())['features']
        assert list(hai1.columns) == list(hai2.columns) == original_columns
        indices = [hai1.columns.get_loc(col) for col in cfg['targets']]
        assert np.allclose(scaler.scale_[indices], saved['target_scaler'].scale_, rtol=1e-12, atol=1e-12)
        assert np.allclose(scaler.mean_[indices], saved['target_scaler'].mean_, rtol=1e-12, atol=1e-12)
        config = SimpleNamespace(**json.loads((CHECKPOINT / 'metadata.json').read_text())['hyperparameters'])
        assert config.seq_len == cfg['window'] == 2048 and config.score_lambda == 0 and not config.affine
        model = CATCHModel(config).cuda().eval()
        install_stable_mask(model.mask_generator)
        model.load_state_dict(torch.load(CHECKPOINT / 'checkpoint.pt', map_location='cpu', weights_only=True))
        x1 = scaler.transform(hai1).astype(np.float32)
        x2 = scaler.transform(hai2).astype(np.float32)
        c1 = hai1[cfg['existing_context']].to_numpy()
        c2 = hai2[cfg['existing_context']].to_numpy()
        e1 = saved['end_pca'].transform(saved['end_scaler'].transform(end1[cfg['extra_context']]))
        e2 = saved['end_pca'].transform(saved['end_scaler'].transform(end2[cfg['extra_context']]))
        rng = np.random.default_rng(cfg['seed'])
        noise1 = rng.normal(size=(len(hai1), 15)); noise2 = rng.normal(size=(len(hai2), 15))
        inputs = {'scada': (c1, c2), 'internal': (np.c_[c1, e1], np.c_[c2, e2]),
                  'noise': (np.c_[c1, noise1], np.c_[c2, noise2]),
                  'duplicate': (np.c_[c1, saved['target_scaler'].transform(hai1[cfg['targets']])],
                                np.c_[c2, saved['target_scaler'].transform(hai2[cfg['targets']])])}
        expected = {}
        for name, (u1, u2) in inputs.items():
            fit = saved['ridge']['ridge-' + name]
            expected[name] = (fit['model'].predict(fit['input_scaler'].transform(u1)),
                              fit['model'].predict(fit['input_scaler'].transform(u2)))
        duplicate = saved['ridge']['ridge-duplicate']
        copy_jacobian = duplicate['model'].coef_[:, -15:].T / duplicate['input_scaler'].scale_[-15:, None]
        width = cfg['window']

        def infer(window, stream_seed):
            torch.manual_seed(stream_seed); torch.cuda.manual_seed_all(stream_seed)
            with torch.inference_mode():
                tensor = torch.from_numpy(window[None]).cuda()
                output, _, loss = model(tensor)
                assert torch.isfinite(output).all() and torch.isfinite(loss)
                residual = (tensor - output)[0, :, indices].cpu().numpy().astype(np.float64)
                assert residual.shape == (width, 15)
                return residual

        def variants(residual, target, means):
            ac = residual - residual.mean(0)
            mu = target.mean(0, dtype=np.float64)
            result = {'catch-original': residual, 'catch-ac': ac, 'catch-global': ac + mu}
            for key, mean in means.items():
                result['catch-' + key] = ac + mu - mean
            return result

        clean_residuals = []
        score_parts = {'calibration': {}, 'train2': {}}
        for part, data, which, origin, stream_base in [
            ('calibration', x1[cfg['threshold_start']:cfg['threshold_end']], 0, cfg['threshold_start'], 100000),
            ('train2', x2[:len(x2)//width*width], 1, 0, 200000)]:
            for i in range(len(data) // width):
                a = i * width; b = a + width
                residual = infer(data[a:b], cfg['seed'] + stream_base + i)
                if part == 'train2':
                    clean_residuals.append(residual)
                means = {name: values[which][origin+a:origin+b].mean(0) for name, values in expected.items()}
                for name, error in variants(residual, data[a:b, indices], means).items():
                    score = np.square(error).mean(1)
                    assert np.isfinite(score).all()
                    score_parts[part].setdefault(name, []).append(score)
            for name, values in score_parts[part].items():
                score_parts[part][name] = np.concatenate(values)
                np.save(OUT / f'{name}_{part}_scores.npy', score_parts[part][name])
        thresholds = {name: float(np.quantile(score, .99)) for name, score in score_parts['calibration'].items()}
        normal = []
        for name, score in score_parts['train2'].items():
            normal.append({'model': name, 'points': len(score), 'threshold': thresholds[name],
                           'normal_fpr': float((score > thresholds[name]).mean()),
                           'calibration_fpr': float((score_parts['calibration'][name] > thresholds[name]).mean())})
        normal = pd.DataFrame(normal)
        normal.to_csv(OUT / 'normal_transfer.csv', index=False)
        print(normal.to_string(index=False), flush=True)

        n = len(x2) // width * width
        cpu = pd.read_csv(SOURCE / 'normal_transfer.csv')
        cpu['matched_normal_fpr'] = [float((np.load(SOURCE / f'{name}_train2_scores.npy')[:n] > t).mean())
                                     for name, t in zip(cpu.model, cpu.threshold)]
        cpu['matched_points'] = n
        cpu.to_csv(OUT / 'cpu_baselines_matched_prefix.csv', index=False)
        window_ids = np.linspace(0, n // width - 1, cfg['counterfactual_windows'], dtype=int)
        invariance = []
        cases = []
        for k, window_id in enumerate(window_ids):
            start = int(window_id * width); finish = start + width
            base_window = x2[start:finish]
            base_residual = clean_residuals[window_id]
            means = {name: values[1][start:finish].mean(0) for name, values in expected.items()}
            for length in cfg['perturbation_lengths']:
                a = (width - length) // 2; b = a + length
                for channel in range(15):
                    for sign in (-1, 1):
                        shift = sign * cfg['shift_fit_std']
                        target = base_window[:, indices].copy()
                        target[a:b, channel] += shift
                        if length == width:
                            residual = base_residual
                            if k == 0 and channel in (0, 14):
                                changed = base_window.copy(); changed[:, indices[channel]] += shift
                                actual = infer(changed, cfg['seed'] + 200000 + int(window_id))
                                diff = float(np.abs(actual - base_residual).max())
                                invariance.append({'channel': cfg['targets'][channel], 'sign': sign, 'max_residual_difference': diff})
                                write_json(OUT / 'full_shift_verification.json', invariance)
                                assert diff < 5e-4, 'Full-shift invariance replay failed; preserve and stop'
                        else:
                            changed = base_window.copy(); changed[a:b, indices[channel]] += shift
                            residual = infer(changed, cfg['seed'] + 200000 + int(window_id))
                        changed_means = dict(means)
                        changed_means['duplicate'] = means['duplicate'] + (length / width) * shift * copy_jacobian[channel]
                        for name, error in variants(residual, target, changed_means).items():
                            squared = np.square(error[a:b])
                            alarm = squared.mean(1) > thresholds[name]
                            original = score_parts['train2'][name][start+a:start+b] > thresholds[name]
                            ranks = np.argsort(-squared.mean(0), kind='stable')
                            hit1, hit3 = bool(ranks[0] == channel), bool(channel in ranks[:3])
                            cases.append({'model': name, 'window': int(window_id), 'channel': cfg['targets'][channel],
                                          'length': length, 'sign': sign, 'coverage': float(alarm.mean()),
                                          'new_alarm_coverage': float((alarm & ~original).mean()),
                                          'hit': bool(alarm.any()), 'target_hit1': hit1, 'target_hit3': hit3,
                                          'joint_hit1': bool(alarm.any() and hit1), 'joint_hit3': bool(alarm.any() and hit3)})
            print(f'Completed paired perturbations for window {k+1}/{len(window_ids)}', flush=True)
        cases = pd.DataFrame(cases)
        cases.to_csv(OUT / 'all_target_perturbations.csv', index=False)
        cases.groupby(['model', 'length']).agg(cases=('hit', 'size'), hit_fraction=('hit', 'mean'),
            mean_coverage=('coverage', 'mean'), median_coverage=('coverage', 'median'),
            new_alarm_coverage=('new_alarm_coverage', 'mean'), target_hit1=('target_hit1', 'mean'),
            target_hit3=('target_hit3', 'mean'), joint_hit1=('joint_hit1', 'mean'),
            joint_hit3=('joint_hit3', 'mean')).to_csv(OUT / 'target_perturbation_summary.csv')
        mismatch = []
        internal = saved['ridge']['ridge-internal']
        for k, window_id in enumerate(window_ids):
            a = int(window_id * width); b = a + width
            r = int(window_ids[(k + 1) % len(window_ids)] * width)
            wrong = np.c_[c2[a:b], e2[r:r+width]]
            mean = internal['model'].predict(internal['input_scaler'].transform(wrong)).mean(0)
            error = variants(clean_residuals[window_id], x2[a:b, indices], {'internal': mean})['catch-internal']
            mismatch.append({'window': int(window_id),
                'clean_target_alarm_fraction': float((score_parts['train2']['catch-internal'][a:b] > thresholds['catch-internal']).mean()),
                'changed_context_target_alarm_fraction': float((np.square(error).mean(1) > thresholds['catch-internal']).mean())})
        pd.DataFrame(mismatch).to_csv(OUT / 'context_mismatch.csv', index=False)
        write_json(OUT / 'manifest.json', {
            'seed': cfg['seed'], 'normal_only': True, 'training_updates': 0,
            'checkpoint_sha256': digest(CHECKPOINT / 'checkpoint.pt'),
            'conditional_predictor_sha256': digest(SOURCE / 'models.pkl'),
            'protocol_sha256': digest(Path(__file__).with_name('DC_PROTOCOL.md')),
            'upstream_commit': provenance['commit'], 'target_columns': cfg['targets'],
            'backbone_input_count': 86, 'scoring_target_count': 15,
            'parameters': sum(p.numel() for p in model.parameters()),
            'normal_train2_points': n, 'excluded_normal_tail': len(x2)-n,
            'gpu': torch.cuda.get_device_name(0), 'peak_gpu_bytes': torch.cuda.max_memory_allocated(),
            'elapsed_seconds': time.perf_counter()-begin, 'alignment': [alignment1, alignment2],
            'interpretation': 'Saved-checkpoint mechanism pilot; additional context enters the mean branch only. No newly trained frequency-context architecture or real-attack claim.'})
        write_json(OUT / 'status.json', {'status': 'COMPLETED', 'job_id': os.environ.get('SLURM_JOB_ID')})
    except Exception:
        write_json(OUT / 'status.json', {'status': 'FAILED', 'traceback': traceback.format_exc()})
        raise


if __name__ == '__main__':
    main()
