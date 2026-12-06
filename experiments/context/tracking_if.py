"""Fixed physics-feature Isolation Forest comparison on development normal data.

The 21-input controls share the same forest budget and scored timestamps. Derived
features are always regenerated after intervention. This joint detector does not
provide a target-residual ranking or identify which side of a relation is faulty.
"""
import json
import os
from pathlib import Path
import pickle
import resource
import time
import traceback

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler

from audit_normal import write_json
from tracking_common import ROOT, SOURCE, COMMANDS, POSITIONS, normal_record, sha

HERE = Path(__file__).parent
OUT = ROOT / 'results/context/tracking-if-2021'
MODES = ['targets', 'commands', 'tracking', 'shuffled', 'noise']


def extras(mode, raw_targets, commands, noise, positions):
    if mode == 'commands':
        return commands
    if mode == 'tracking':
        return raw_targets[:, positions] - commands
    if mode == 'shuffled':
        return raw_targets[:, positions] - commands[:, np.roll(np.arange(6), -1)]
    if mode == 'noise':
        return noise
    raise ValueError(mode)


def features(mode, raw, command, noise, saved, models, positions):
    target = (raw - saved['target_scaler'].mean_) / saved['target_scaler'].scale_
    if mode == 'targets':
        return target
    extra = extras(mode, raw, command, noise, positions)
    return np.c_[target, models[mode]['extra_scaler'].transform(extra)]


def normal_metrics(score, threshold):
    alarm = score > threshold
    episodes = np.diff(np.r_[False, alarm].astype(int)).clip(0).sum()
    return {'points': len(score), 'normal_fpr': float(alarm.mean()),
            'false_alarm_episodes_per_hour': float(episodes / (len(score) / 3600)),
            'threshold': float(threshold)}


def main():
    OUT.mkdir(parents=True, exist_ok=False)
    for name in ['tracking_if.py', 'tracking_common.py', 'TRACKING_IF_PROTOCOL.md', 'pilot_config.json']:
        (OUT / name).write_bytes((HERE / name).read_bytes())
    write_json(OUT / 'status.json', {'status': 'RUNNING', 'job_id': os.environ.get('SLURM_JOB_ID')})
    try:
        begin = time.perf_counter()
        cfg = json.loads((HERE / 'pilot_config.json').read_text())
        with (SOURCE / 'models.pkl').open('rb') as stream:
            saved = pickle.load(stream)
        targets = cfg['targets']
        positions = [targets.index(p) for p in POSITIONS]
        frames = {i: normal_record(i) for i in (1, 2, 3)}
        raw = {i: x[targets].to_numpy() for i, x in frames.items()}
        command = {i: x[COMMANDS].to_numpy() for i, x in frames.items()}
        noise = {i: np.random.default_rng(12020+i).normal(size=(len(x), 6)) for i, x in frames.items()}
        f, c0, c1 = cfg['fit_end'], cfg['threshold_start'], cfg['threshold_end']
        models = {'targets': {'forest': saved['iforest']}}
        timings, sizes, splits = [], [], []
        for mode in MODES:
            start = time.perf_counter()
            if mode != 'targets':
                extra = extras(mode, raw[1], command[1], noise[1], positions)
                models[mode] = {'extra_scaler': StandardScaler().fit(extra[:f])}
                x = features(mode, raw[1][:f], command[1][:f], noise[1][:f], saved, models, positions)
                models[mode]['forest'] = IsolationForest(n_estimators=100, max_samples=256,
                    max_features=1., bootstrap=False, random_state=2021, n_jobs=4).fit(x)
            forest = models[mode]['forest']
            timings.append({'model': mode, 'fit_seconds': time.perf_counter()-start,
                            'reused_model': mode == 'targets'})
            feature_count = forest.n_features_in_
            assert feature_count == (15 if mode == 'targets' else 21)
            sizes.append({'model': mode, 'features': feature_count, 'trees': len(forest.estimators_),
                          'tree_nodes': sum(tree.tree_.node_count for tree in forest.estimators_)})
            counts = np.zeros(feature_count, dtype=int)
            for tree in forest.estimators_:
                indices = tree.tree_.feature
                counts += np.bincount(indices[indices >= 0], minlength=feature_count)
            for j, count in enumerate(counts):
                splits.append({'model': mode, 'feature_index': j,
                    'feature': targets[j] if j < 15 else f'{mode}_{COMMANDS[j-15]}',
                    'splits': int(count), 'interpretation': 'split usage, not attribution'})

        # Essential checks: preservation of the old baseline and the stated algebra.
        tracking = extras('tracking', raw[2][:64], command[2][:64], noise[2][:64], positions)
        assert np.allclose(raw[2][:64, positions] - tracking, command[2][:64], atol=1e-12)
        altered_y, altered_d = raw[2][:64].copy(), command[2][:64].copy()
        altered_y[:, positions[0]] += .25; altered_d[:, 0] += .25
        assert np.allclose(extras('tracking', altered_y, altered_d, noise[2][:64], positions), tracking, atol=1e-12)
        calibration, thresholds, scores, normal = {}, {}, {}, []
        replay = {}
        for mode in MODES:
            forest = models[mode]['forest']
            x = features(mode, raw[1][c0:c1], command[1][c0:c1], noise[1][c0:c1], saved, models, positions)
            calibration[mode] = -forest.score_samples(x)
            thresholds[mode] = float(np.quantile(calibration[mode], .99))
            np.save(OUT / f'{mode}_threshold_scores.npy', calibration[mode])
            normal.append({'model': mode, 'period': 'threshold', **normal_metrics(calibration[mode], thresholds[mode])})
            for record, a, b, period in [(1, f, cfg['validation_end'], 'validation'),
                                        (2, 0, len(raw[2]), 'train2'), (3, 0, len(raw[3]), 'train3')]:
                x = features(mode, raw[record][a:b], command[record][a:b], noise[record][a:b], saved, models, positions)
                score = -forest.score_samples(x)
                assert np.isfinite(score).all()
                np.save(OUT / f'{mode}_{period}_scores.npy', score)
                normal.append({'model': mode, 'period': period, **normal_metrics(score, thresholds[mode])})
                if record != 1:
                    scores[mode, record] = score
                    if mode == 'targets':
                        old_path = SOURCE / 'iforest_train2_scores.npy' if record == 2 else ROOT / 'results/context/train3-confirmation-2021/iforest_scores.npy'
                        old = np.load(old_path)
                        replay[period] = float(np.max(np.abs(score - old)))
                        assert np.array_equal(score, old)
            if mode == 'targets':
                assert np.array_equal(calibration[mode], np.load(SOURCE / 'iforest_calibration_scores.npy'))
        pd.DataFrame(normal).to_csv(OUT / 'normal_transfer.csv', index=False)
        print(pd.DataFrame(normal).to_string(index=False), flush=True)

        # Batch the 16 windows in each call. Only the intervened points are scored;
        # IF is pointwise, so the unchanged surrounding rows cannot affect the score.
        cases = []
        width = cfg['window']
        interventions = [('target', j, length) for length in cfg['perturbation_lengths'] for j in range(15)]
        interventions += [(kind, j, width) for kind in ['command', 'coordinated'] for j in positions]
        for record in (2, 3):
            windows = np.linspace(0, len(raw[record])//width-1, cfg['counterfactual_windows'], dtype=int)
            for kind, channel, length in interventions:
                idx = windows[:, None]*width + (width-length)//2 + np.arange(length)[None, :]
                flat = idx.ravel()
                for sign in (-1, 1):
                    y, d = raw[record][flat].copy(), command[record][flat].copy()
                    shift = sign*cfg['shift_fit_std']*saved['target_scaler'].scale_[channel]
                    if kind in ('target', 'coordinated'):
                        y[:, channel] += shift
                    if kind in ('command', 'coordinated'):
                        d[:, positions.index(channel)] += shift
                    if kind == 'coordinated':
                        assert np.allclose(y[:, positions]-d,
                            raw[record][flat][:, positions]-command[record][flat], atol=1e-12)
                    invalid_y = ((y[:, channel] < 0) | (y[:, channel] > 100)) if channel in positions and kind != 'command' else np.zeros(len(flat), bool)
                    invalid_d = ((d[:, positions.index(channel)] < 0) | (d[:, positions.index(channel)] > 100)) if kind != 'target' else np.zeros(len(flat), bool)
                    invalid = (invalid_y | invalid_d).reshape(len(windows), length)
                    for mode in MODES:
                        x = features(mode, y, d, noise[record][flat], saved, models, positions)
                        changed = -models[mode]['forest'].score_samples(x)
                        assert np.isfinite(changed).all()
                        alarm = changed.reshape(len(windows), length) > thresholds[mode]
                        clean = scores[mode, record][idx] > thresholds[mode]
                        if mode == 'targets' and kind == 'command':
                            assert np.array_equal(changed, scores[mode, record][flat])
                        for k, window in enumerate(windows):
                            cases.append({'model': mode, 'record': record, 'intervention': kind,
                                'window': int(window), 'length': length, 'target': targets[channel],
                                'target_group': 'valve' if channel in positions else 'other', 'sign': sign,
                                'shift_raw_units': float(shift), 'coverage': float(alarm[k].mean()),
                                'clean_coverage': float(clean[k].mean()),
                                'new_alarm_coverage': float((alarm[k] & ~clean[k]).mean()),
                                'removed_alarm_coverage': float((~alarm[k] & clean[k]).mean()),
                                'hit': bool(alarm[k].any()), 'new_hit': bool((alarm[k] & ~clean[k]).any()),
                                'outside_valve_range_fraction': float(invalid[k].mean())})
            print(f'Completed record {record} perturbations', flush=True)
        cases = pd.DataFrame(cases)
        cases.to_csv(OUT / 'all_perturbations.csv', index=False)
        keys = ['model', 'record', 'intervention', 'length']
        aggregate = dict(cases=('hit', 'size'), coverage=('coverage', 'mean'),
            new_alarm_coverage=('new_alarm_coverage', 'mean'), clean_coverage=('clean_coverage', 'mean'),
            removed_alarm_coverage=('removed_alarm_coverage', 'mean'), hit=('hit', 'mean'),
            new_hit=('new_hit', 'mean'), outside_valve_range_fraction=('outside_valve_range_fraction', 'mean'))
        cases.groupby(keys).agg(**aggregate).to_csv(OUT / 'perturbation_summary.csv')
        cases.groupby(keys+['target_group']).agg(**aggregate).to_csv(OUT / 'perturbation_by_group.csv')
        cases.groupby(keys+['target']).agg(**aggregate).to_csv(OUT / 'perturbation_by_target.csv')
        pd.DataFrame(timings).to_csv(OUT / 'fit_cost.csv', index=False)
        pd.DataFrame(sizes).to_csv(OUT / 'model_size.csv', index=False)
        pd.DataFrame(splits).to_csv(OUT / 'feature_splits.csv', index=False)
        with (OUT / 'models.pkl').open('xb') as stream:
            pickle.dump({'models': models, 'target_scaler': saved['target_scaler'],
                         'targets': targets, 'positions': positions, 'thresholds': thresholds}, stream)
        write_json(OUT / 'manifest.json', {'normal_only': True, 'train4_used': False,
            'records': {str(i): {'points': len(x), 'start': str(x.index[0]), 'end': str(x.index[-1])} for i, x in frames.items()},
            'baseline_replay_max_difference': replay, 'protocol_sha256': sha(HERE / 'TRACKING_IF_PROTOCOL.md'),
            'source_model_sha256': sha(SOURCE / 'models.pkl'), 'config_sha256': sha(HERE / 'pilot_config.json'),
            'elapsed_seconds': time.perf_counter()-begin,
            'max_rss_kib': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            'validation_role': 'train2 and train3 are development, not fresh holdouts',
            'localization': 'Not provided: a joint Isolation Forest score has no target residual ranking.'})
        write_json(OUT / 'status.json', {'status': 'COMPLETED', 'job_id': os.environ.get('SLURM_JOB_ID')})
    except Exception:
        write_json(OUT / 'status.json', {'status': 'FAILED', 'traceback': traceback.format_exc()})
        raise


if __name__ == '__main__':
    main()
