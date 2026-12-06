"""All20 frozen candidates on paired, already-observed HAI attack recordings."""
import gc
import json
import os
from pathlib import Path
import pickle
import time
import traceback
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score, roc_auc_score, precision_recall_fscore_support

from common import ROOT, DATA, MODES, SPLITS, WIDTH, inputs, load_arrays, sha, write_json
from train_catch import energies, residuals_for
from trained_mask import CATCHModel, infer
from trained_mask_model import install_control
from strict_mask_screen import strict_attention
from gdn_model import GDN
from train_gdn import residuals, robust_channels, score_forms
from prepare_attack import N, OLD

HERE = Path(__file__).parent
OUT = ROOT / 'results/relations/attack-evaluation-2021'
ATTACK = ROOT / 'results/relations/attack-data-2021'
CATCH = ROOT / 'results/relations/catch-context-2021'
GRAPH = ROOT / 'results/relations/gdn-2021'
SIMPLE = ROOT / 'results/relations/baselines-2021'


def main():
    OUT.mkdir(parents=True, exist_ok=False)
    for name in ('evaluate_attack.py', 'ATTACK_PROTOCOL.md', 'common.py'):
        (OUT / name).write_bytes((HERE / name).read_bytes())
    write_json(OUT / 'status.json', {'status': 'RUNNING', 'job_id': os.environ.get('SLURM_JOB_ID')})
    try:
        begin = time.perf_counter()
        torch.set_num_threads(4)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        for folder in (ATTACK, CATCH, GRAPH, SIMPLE):
            assert json.loads((folder / 'status.json').read_text())['status'] == 'COMPLETED'
        config = SimpleNamespace(**json.loads((CATCH / 'backbone_config.json').read_text()))
        real = {r: np.load(ATTACK / f'test{r}_real.npy', mmap_mode='r') for r in (1, 2)}
        noise = {r: np.load(ATTACK / f'test{r}_noise.npy', mmap_mode='r') for r in (1, 2)}
        normal, normal_noise = load_arrays()
        limits, sources, replay = {}, {}, []
        targets = json.loads((DATA / 'columns.json').read_text())['targets']
        # Freeze all models and thresholds before any predictions or labels.
        for mode in MODES:
            folder = CATCH / mode
            checkpoint = folder / 'checkpoint.pt'
            digest = sha(checkpoint)
            assert digest == json.loads((folder / 'manifest.json').read_text())['checkpoint_sha256']
            sources[str(checkpoint.relative_to(ROOT))] = digest
            for form, threshold in json.loads((folder / 'thresholds.json').read_text()).items():
                limits[f'catch-{mode}-{form}'] = threshold
        limits.update(json.loads((SIMPLE / 'thresholds.json').read_text()))
        for name in ('gdn', 'persistence'):
            for form, threshold in json.loads((GRAPH / name / 'thresholds.json').read_text()).items():
                limits[f'{name}-{form}'] = threshold
            sources[f'results/relations/gdn-2021/{name}/robust_statistics.npz'] = sha(GRAPH / name / 'robust_statistics.npz')
        graph_digest = sha(GRAPH / 'checkpoint.pt')
        assert graph_digest == json.loads((GRAPH / 'manifest.json').read_text())['checkpoint_sha256']
        sources[str((GRAPH / 'checkpoint.pt').relative_to(ROOT))] = graph_digest
        for path in (DATA / 'scaler.pkl', SIMPLE / 'models.pkl', ATTACK / 'data_manifest.json',
                     ROOT / 'results/context/attack-eligibility/event_eligibility.csv'):
            sources[str(path.relative_to(ROOT))] = sha(path)
        assert len(limits) == 20
        write_json(OUT / 'source_freeze.json', {'sources': sources, 'thresholds': limits,
            'candidate_count': 20, 'protocol_sha256': sha(HERE / 'ATTACK_PROTOCOL.md'),
            'training_updates': 0, 'threshold_updates': 0, 'common_warmup_excluded': 8})
        for mode in MODES:
            folder = CATCH / mode
            model = CATCHModel(config).cuda().eval()
            install_control(model, 'frequency')
            handles = strict_attention(model)
            model.load_state_dict(torch.load(folder / 'checkpoint.pt', map_location='cpu', weights_only=True))
            saved = np.load(folder / 'validation1_residuals.npy')
            actual = residuals_for(model, normal, normal_noise, mode, 1, *SPLITS['validation'])
            difference = float(np.max(np.abs(actual - saved)))
            replay.append({'model': f'catch-{mode}', 'kind': 'checkpoint_normal_validation', 'max_difference': difference})
            write_json(OUT / 'replay.json', replay)
            assert np.array_equal(actual, saved)
            for form, energy in energies(saved).items():
                score = energy.mean(1)
                expected = np.load(folder / f'validation1_{form}_scores.npy')
                assert np.array_equal(score, expected)
                replay.append({'model': f'catch-{mode}-{form}', 'kind': 'saved_normal_score', 'max_difference': 0.})
            for record in (1, 2):
                blocks = []
                for window in range(N[record] // WIDTH):
                    values = inputs(real, noise, mode, record, slice(window*WIDTH, (window+1)*WIDTH))
                    error, _, _ = infer(model, values, 2021 + record*1000000 + window)
                    blocks.append(error)
                error = np.ascontiguousarray(np.stack(blocks), dtype=np.float32)
                np.save(OUT / f'catch-{mode}_test{record}_residuals.npy', error)
                for form, energy in energies(error).items():
                    np.save(OUT / f'catch-{mode}-{form}_test{record}_scores.npy', energy.mean(1))
            for handle in handles:
                handle.remove()
            del model, actual, error, blocks
            gc.collect()
            torch.cuda.empty_cache()
            print('Predicted', mode, flush=True)
        with (SIMPLE / 'models.pkl').open('rb') as stream:
            models = pickle.load(stream)
        for form, energy in energies(np.load(SIMPLE / 'pca_validation1_residuals.npy')).items():
            expected = np.load(SIMPLE / f'pca-{form}_validation1_scores.npy')
            assert np.array_equal(energy.mean(1), expected)
            replay.append({'model': f'pca-{form}', 'kind': 'saved_normal_score', 'max_difference': 0.})
        for record in (1, 2):
            target = np.array(real[record][:, :15], order='C')
            error = np.ascontiguousarray(target - models['pca'].inverse_transform(models['pca'].transform(target)), dtype=np.float32)
            np.save(OUT / f'pca_test{record}_residuals.npy', error)
            for form, energy in energies(error).items():
                np.save(OUT / f'pca-{form}_test{record}_scores.npy', energy.mean(1))
            np.save(OUT / f'if_test{record}_scores.npy', -models['if'].score_samples(target))
        model = GDN().cuda().eval()
        model.load_state_dict(torch.load(GRAPH / 'checkpoint.pt', map_location='cuda', weights_only=True))
        for name, predictor in (('gdn', model), ('persistence', None)):
            folder = GRAPH / name
            statistics = np.load(folder / 'robust_statistics.npz')
            median, iqr = statistics['median'], statistics['iqr']
            normal_values = torch.from_numpy(np.array(normal[1], order='C')).cuda()
            actual = residuals(predictor, normal_values, *SPLITS['validation'])
            saved = np.load(folder / 'validation1_residuals.npy')
            difference = float(np.max(np.abs(actual - saved)))
            replay.append({'model': name, 'kind': 'checkpoint_normal_validation', 'max_difference': difference})
            write_json(OUT / 'replay.json', replay)
            assert np.array_equal(actual, saved)
            for form, score in score_forms(saved, median, iqr).items():
                expected = np.load(folder / f'validation1_{form}_scores.npy')
                assert np.array_equal(score, expected, equal_nan=True)
                replay.append({'model': f'{name}-{form}', 'kind': 'saved_normal_score', 'max_difference': 0.})
            for record in (1, 2):
                values = torch.from_numpy(np.array(real[record], order='C')).cuda()
                error = residuals(predictor, values, 5, N[record])
                padded = np.full((N[record], 15), np.nan, dtype=np.float32)
                padded[5:] = error
                np.save(OUT / f'{name}_test{record}_residuals.npy', padded)
                for form, score in score_forms(error, median, iqr).items():
                    padded_score = np.full(N[record], np.nan)
                    padded_score[5:] = score
                    np.save(OUT / f'{name}-{form}_test{record}_scores.npy', padded_score)
        del model
        write_json(OUT / 'replay.json', replay)
        write_json(OUT / 'prediction_status.json', {'status': 'ALL20_PREDICTED_BEFORE_LABEL_LOAD'})
        # Predictions are now fixed. Labels cannot affect checkpoints, thresholds or score forms.
        eligibility = pd.read_csv(ROOT / 'results/context/attack-eligibility/event_eligibility.csv', keep_default_na=False)
        metrics, events = [], []
        for record in (1, 2):
            labels = np.load(OLD[record] / 'labels.npy').astype(bool)
            assert len(labels) == N[record]
            record_events = eligibility[eligibility.record == record]
            truth = np.zeros(len(labels), dtype=bool)
            for event in record_events.itertuples(index=False):
                assert event.start_index >= 8
                truth[event.start_index:event.end_exclusive] = True
            assert np.array_equal(truth, labels)
            for name, threshold in limits.items():
                scores = np.load(OUT / f'{name}_test{record}_scores.npy')
                assert np.isfinite(scores[8:]).all()
                alarm = scores > threshold
                precision, recall, f1, _ = precision_recall_fscore_support(labels[8:], alarm[8:], average='binary', zero_division=0)
                contribution = None
                if name != 'if':
                    base, form = name.rsplit('-', 1)
                    error = np.load(OUT / f'{base}_test{record}_residuals.npy').reshape(-1, 15)
                    if base in ('gdn', 'persistence'):
                        contribution = np.full_like(error, np.nan, dtype=np.float64)
                        if form == 'time':
                            contribution[5:] = np.square(error[5:].astype(np.float64))
                        else:
                            statistics = np.load(GRAPH / base / 'robust_statistics.npz')
                            contribution[5:] = robust_channels(error[5:], statistics['median'], statistics['iqr'])
                    else:
                        contribution = energies(error)[form]
                per_model = []
                for event in record_events.itertuples(index=False):
                    a, b = event.start_index, event.end_exclusive
                    hits = np.flatnonzero(alarm[a:b])
                    hit = bool(len(hits))
                    row = {'model': name, 'record': record, 'attack_id': event.attack_id,
                           'start': a, 'end_exclusive': b, 'duration': b-a,
                           'hit': hit, 'coverage': float(alarm[a:b].mean()),
                           'first_hit_delay_rows': int(hits[0]) if hit else None,
                           'direct_eligible': bool(event.direct_eligible), 'truth': event.direct_scored_targets}
                    if contribution is not None and event.direct_eligible:
                        named = set(event.direct_scored_targets.split(';'))
                        order = np.argsort(-contribution[a:b].mean(0), kind='stable')
                        ranking = [targets[j] for j in order]
                        row['ranked_channels'] = ';'.join(ranking)
                        for k in (1, 3, 5):
                            found = len(set(ranking[:k]) & named)
                            row[f'hit{k}'] = found > 0
                            row[f'recall{k}'] = found / len(named)
                            row[f'joint{k}'] = hit and found > 0
                    events.append(row)
                    per_model.append(row)
                negatives = ~labels[8:]
                false_alarm = alarm[8:] & negatives
                episodes = int(np.diff(np.r_[False, false_alarm].astype(int)).clip(0).sum())
                metrics.append({'model': name, 'record': record, 'points': len(labels)-8,
                                'warmup_excluded': 8, 'positives': int(labels[8:].sum()),
                                'ap': float(average_precision_score(labels[8:], scores[8:])),
                                'roc_auc': float(roc_auc_score(labels[8:], scores[8:])),
                                'precision': float(precision), 'recall': float(recall), 'f1': float(f1),
                                'normal_fpr': float(alarm[8:][negatives].mean()),
                                'false_alarm_episodes_per_normal_hour': episodes/(int(negatives.sum())/3600),
                                'threshold_unchanged': threshold, 'events': len(per_model),
                                'events_hit': sum(row['hit'] for row in per_model),
                                'event_macro_coverage': float(np.mean([row['coverage'] for row in per_model])),
                                'event_median_coverage': float(np.median([row['coverage'] for row in per_model]))})
        table = pd.DataFrame(events)
        table.to_csv(OUT / 'events_and_localization.csv', index=False)
        direct = table[table.direct_eligible & table.model.ne('if')]
        aggregates = {'eligible_events': ('attack_id', 'size')}
        for k in (1, 3, 5):
            for field in (f'hit{k}', f'recall{k}', f'joint{k}'):
                aggregates[field] = (field, 'mean')
        direct.groupby('model').agg(**aggregates).to_csv(OUT / 'localization_all13.csv')
        direct.groupby(['model', 'record']).agg(**aggregates).to_csv(OUT / 'localization_by_record.csv')
        pd.DataFrame(metrics).to_csv(OUT / 'metrics.csv', index=False)
        write_json(OUT / 'manifest.json', {'elapsed_seconds': time.perf_counter()-begin,
            'candidate_count': 20, 'training_updates': 0, 'threshold_updates': 0, 'train4_used': False,
            'data_manifest_sha256': sha(ATTACK / 'data_manifest.json'),
            'evaluation_role': 'Exploratory on already-observed attacks; no fresh attack holdout.',
            'localization_scope': '13 partially direct-target-covered events, not complete root cause.',
            'common_evaluation_start': 8, 'source_sha256': sha(HERE / 'evaluate_attack.py')})
        write_json(OUT / 'status.json', {'status': 'COMPLETED', 'job_id': os.environ.get('SLURM_JOB_ID')})
        print(pd.DataFrame(metrics)[['model', 'record', 'ap', 'normal_fpr', 'events_hit', 'event_macro_coverage']].to_string(index=False), flush=True)
    except Exception:
        write_json(OUT / 'status.json', {'status': 'FAILED', 'traceback': traceback.format_exc()})
        raise


if __name__ == '__main__':
    main()
