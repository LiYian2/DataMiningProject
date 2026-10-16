"""Frozen three-seed CATCH reference evaluation on already-observed HAI attacks.

Run inside the allocated A40 container, after all three reference fits complete.
No training, threshold fitting, seed selection, new pilot, or train4 access.
"""
from datetime import datetime, timezone
import gc
import hashlib
from itertools import combinations
import json
import os
from pathlib import Path
import shutil
import sys
import time
import traceback
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (
    average_precision_score,
    precision_recall_fscore_support,
    roc_auc_score,
)

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / 'experiments/relations'))
from common import DATA, SPLITS, WIDTH, inputs, sha, write_json
from train_catch import energies, residuals_for
from trained_mask import CATCHModel, infer
from trained_mask_model import install_control
from strict_mask_screen import strict_attention

SEEDS = (2021, 3021, 4021)
FORMS = ('time', 'frequency', 'joint')
TOP_K = (1, 3, 5)
N = {1: 53248, 2: 229376}
WARMUP = 8
OUT = ROOT / 'results/evidence_paths/reference-attacks-v1'
ATTACK = ROOT / 'results/relations/attack-data-2021'
ELIGIBILITY = ROOT / 'results/context/attack-eligibility/event_eligibility.csv'
LABEL_DIRS = {
    1: ROOT / 'results/hai/expanded-2021',
    2: ROOT / 'results/hai/test2-confirmation-v2-2021',
}


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def state_digest(model):
    """Hash parameters and buffers without changing their requires_grad flags."""
    digest = hashlib.sha256()
    for name, value in model.state_dict().items():
        digest.update(name.encode())
        digest.update(memoryview(value.detach().cpu().numpy()).cast('B'))
    return digest.hexdigest()


def snapshot_sources():
    """Copy imported project modules and the complete CATCH implementation."""
    paths = {
        HERE / 'evaluate_references.py', HERE / 'SEED_EVALUATION.md',
        HERE / 'reference.py', HERE / 'PROTOCOL.md', HERE / 'run.sh',
        HERE / 'REFERENCE_FREEZE.json',
    }
    for module in list(sys.modules.values()):
        filename = getattr(module, '__file__', None)
        if filename is None:
            continue
        path = Path(filename).resolve()
        project_source = path.is_relative_to(ROOT / 'experiments') or path.is_relative_to(ROOT / 'CATCH')
        if path.suffix == '.py' and project_source:
            paths.add(path)
    paths.update((ROOT / 'CATCH/ts_benchmark/baselines/catch').rglob('*.py'))
    inventory = {}
    for path in sorted(paths):
        relative = path.relative_to(ROOT)
        destination = OUT / 'source' / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, destination)
        inventory[str(relative)] = sha(path)
        assert sha(destination) == inventory[str(relative)]
    write_json(OUT / 'source_inventory.json', inventory)
    return inventory


def freeze_inputs():
    """Freeze every candidate before any validation or attack model inference."""
    frozen, thresholds, configurations, reference_manifests = {}, {}, {}, {}
    for path in (
        DATA / 'manifest.json', DATA / 'columns.json', DATA / 'scaler.pkl',
        DATA / 'train1_real.npy', ATTACK / 'data_manifest.json', ELIGIBILITY,
    ):
        frozen[str(path.relative_to(ROOT))] = sha(path)
    for folder in (DATA, ATTACK):
        assert json.loads((folder / 'status.json').read_text())['status'] == 'COMPLETED'
    data_manifest = json.loads((ATTACK / 'data_manifest.json').read_text())
    assert data_manifest['normal_scaler_sha256'] == sha(DATA / 'scaler.pkl')
    for record in (1, 2):
        path = ATTACK / f'test{record}_real.npy'
        digest = sha(path)
        metadata = next(row for row in data_manifest['records'] if row['record'] == record)
        assert metadata['evaluated_rows'] == N[record]
        assert digest == metadata['array_sha256']
        frozen[str(path.relative_to(ROOT))] = digest
    for seed in SEEDS:
        folder = ROOT / f'results/evidence_paths/reference-{seed}-v1'
        status = json.loads((folder / 'status.json').read_text())
        assert status['status'] == 'COMPLETED' and status['seed'] == seed
        manifest = json.loads((folder / 'manifest.json').read_text())
        assert manifest['seed'] == seed and manifest['updates'] == 1152
        assert manifest['parameters'] == 386726720
        assert manifest['evaluation_rng_base'] == 2021
        assert manifest['train4_used'] is False and manifest['attack_data_used'] is False
        assert 'A40' in manifest['gpu'], 'These references must all be trained on A40.'
        assert manifest['torch_version'] == torch.__version__, 'Preserve the reference runtime for exact replay.'
        checkpoint_hash = sha(folder / 'checkpoint.pt')
        assert checkpoint_hash == manifest['checkpoint_sha256']
        assert manifest['data_manifest_sha256'] == sha(DATA / 'manifest.json')
        config = json.loads((folder / 'backbone_config.json').read_text())
        assert config['c_in'] == 50 and config['num_epochs'] == 12
        assert config['batch_size'] == 32
        configurations[seed] = config
        values = json.loads((folder / 'thresholds.json').read_text())
        assert set(values) == set(FORMS)
        assert all(np.isfinite(value) and value >= 0 for value in values.values())
        thresholds[seed] = values
        reference_manifests[seed] = manifest
        files = [
            'status.json', 'manifest.json', 'checkpoint.pt', 'backbone_config.json',
            'thresholds.json', 'training.json', 'normal_scores.csv', 'validation1_residuals.npy',
            *[f'validation1_{form}_scores.npy' for form in FORMS],
        ]
        for filename, expected in manifest['source_hashes'].items():
            assert sha(folder / filename) == expected
            files.append(filename)
        for filename in files:
            path = folder / filename
            frozen[str(path.relative_to(ROOT))] = sha(path)
            if path.suffix in ('.json', '.csv', '.md', '.py', '.sh'):
                destination = OUT / 'frozen_inputs' / f'reference-{seed}' / filename
                destination.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(path, destination)
        assert len(json.loads((folder / 'training.json').read_text())) == 12
    assert all(configurations[seed] == configurations[SEEDS[0]] for seed in SEEDS)
    assert all(reference_manifests[seed]['source_hashes'] == reference_manifests[SEEDS[0]]['source_hashes']
               for seed in SEEDS), 'The three seeds must share the frozen reference recipe.'
    source_hashes = snapshot_sources()
    freeze = {
        'created_utc': utc_now(), 'input_sha256': frozen, 'source_sha256': source_hashes,
        'thresholds': thresholds, 'training_seeds': SEEDS, 'score_forms': FORMS,
        'candidate_count': 9, 'training_updates': 0, 'threshold_updates': 0,
        'normal_rng': '2021 + record * 100000 + absolute_start // 2048',
        'attack_rng': '2021 + record * 1000000 + window',
        'common_warmup_excluded': WARMUP, 'attack_rows': N,
        'labels_parsed': False, 'train4_used': False,
    }
    write_json(OUT / 'source_freeze.json', freeze)
    return configurations[SEEDS[0]], thresholds, reference_manifests, freeze


def verify_unchanged(freeze):
    for category in ('input_sha256', 'source_sha256'):
        for relative, expected in freeze[category].items():
            assert sha(ROOT / relative) == expected, f'Changed frozen file: {relative}'


def predict(config, freeze):
    """Exact A40 normal replay, then all six attack residual arrays and 18 scores."""
    normal = {1: np.load(DATA / 'train1_real.npy', mmap_mode='r')}
    attack = {record: np.load(ATTACK / f'test{record}_real.npy', mmap_mode='r') for record in (1, 2)}
    for record, values in attack.items():
        assert values.shape == (N[record], 50)
    replay_rows, state_rows, prediction_hashes = [], [], {}
    replay_folder = OUT / 'normal_replay'
    replay_folder.mkdir()
    for seed in SEEDS:
        folder = ROOT / f'results/evidence_paths/reference-{seed}-v1'
        model = CATCHModel(SimpleNamespace(**config))
        install_control(model, 'frequency')
        model.cuda().eval()
        handles = strict_attention(model)
        state = torch.load(folder / 'checkpoint.pt', map_location='cpu', weights_only=True)
        model.load_state_dict(state)
        del state
        before = state_digest(model)
        assert all(parameter.requires_grad for parameter in model.parameters())
        actual = residuals_for(model, normal, {}, 'existing', 1, *SPLITS['validation'])
        expected = np.load(folder / 'validation1_residuals.npy')
        np.save(replay_folder / f'{seed}_validation1_actual.npy', actual)
        replay_rows.append({
            'seed': seed, 'kind': 'A40_normal_validation_residuals',
            'shape': list(actual.shape), 'exact': bool(np.array_equal(actual, expected)),
            'maximum_absolute_difference': float(np.max(np.abs(actual.astype(np.float64) - expected))),
        })
        write_json(OUT / 'replay.json', replay_rows)
        assert np.array_equal(actual, expected), 'Exact normal replay failed; saved actual residuals, no tolerance relaxation.'
        for form, contribution in energies(actual).items():
            scores = contribution.mean(1)
            saved = np.load(folder / f'validation1_{form}_scores.npy')
            exact = bool(np.array_equal(scores, saved))
            replay_rows.append({'seed': seed, 'kind': f'normal_{form}_score', 'exact': exact,
                                'maximum_absolute_difference': float(np.max(np.abs(scores - saved)))})
            write_json(OUT / 'replay.json', replay_rows)
            assert exact, f'Exact normal {form} score replay failed.'
        del actual, expected, contribution, scores, saved
        for record in (1, 2):
            blocks = []
            for window in range(N[record] // WIDTH):
                values = inputs(attack, {}, 'existing', record, slice(window * WIDTH, (window + 1) * WIDTH))
                error, _, _ = infer(model, values, 2021 + record * 1000000 + window)
                blocks.append(error)
            residual = np.ascontiguousarray(np.stack(blocks), dtype=np.float32)
            assert residual.shape == (N[record] // WIDTH, WIDTH, 15)
            assert np.isfinite(residual).all()
            path = OUT / f'reference-{seed}_test{record}_residuals.npy'
            np.save(path, residual)
            prediction_hashes[path.name] = sha(path)
            for form, contribution in energies(residual).items():
                scores = contribution.mean(1)
                assert scores.shape == (N[record],) and np.isfinite(scores).all()
                path = OUT / f'reference-{seed}-{form}_test{record}_scores.npy'
                np.save(path, scores)
                prediction_hashes[path.name] = sha(path)
            del residual, blocks, error, contribution, scores
        after = state_digest(model)
        assert before == after
        assert all(parameter.grad is None for parameter in model.parameters())
        state_rows.append({'seed': seed, 'state_sha256_before': before,
                           'state_sha256_after': after, 'all_gradients_none': True})
        for handle in handles:
            handle.remove()
        del model, values
        gc.collect()
        torch.cuda.empty_cache()
        print(f'Exact normal replay and both attack predictions complete for seed {seed}', flush=True)
    assert len(prediction_hashes) == 24
    verify_unchanged(freeze)
    write_json(OUT / 'model_state_checks.json', state_rows)
    write_json(OUT / 'prediction_status.json', {
        'status': 'ALL9_CANDIDATES_PREDICTED_BEFORE_LABEL_LOAD',
        'completed_utc': utc_now(), 'prediction_sha256': prediction_hashes,
        'residual_arrays': 6, 'score_arrays': 18, 'labels_parsed': False,
    })
    return prediction_hashes


def score_saved_predictions(thresholds, prediction_hashes):
    """Labels enter only after the prediction-status barrier is persisted."""
    barrier = json.loads((OUT / 'prediction_status.json').read_text())
    assert barrier['status'] == 'ALL9_CANDIDATES_PREDICTED_BEFORE_LABEL_LOAD'
    for filename, expected in prediction_hashes.items():
        assert sha(OUT / filename) == expected
    eligibility = pd.read_csv(ELIGIBILITY, keep_default_na=False)
    assert eligibility.direct_eligible.dtype == bool
    assert len(eligibility) == 52 and int(eligibility.direct_eligible.sum()) == 13
    assert not eligibility.duplicated(['record', 'attack_id']).any()
    targets = json.loads((DATA / 'columns.json').read_text())['targets']
    assert len(targets) == 15 and len(set(targets)) == 15
    metrics, event_rows, label_audit = [], [], []
    for record in (1, 2):
        label_path = LABEL_DIRS[record] / 'labels.npy'
        raw_labels = np.load(label_path)
        assert raw_labels.shape == (N[record],) and np.isin(raw_labels, (0, 1)).all()
        labels = raw_labels.astype(bool)
        record_events = eligibility[eligibility.record == record]
        assert len(record_events) == {1: 14, 2: 38}[record]
        assert int(record_events.direct_eligible.sum()) == {1: 4, 2: 9}[record]
        reconstructed = np.zeros(N[record], dtype=bool)
        for event in record_events.itertuples(index=False):
            assert WARMUP <= event.start_index < event.end_exclusive <= N[record]
            assert not reconstructed[event.start_index:event.end_exclusive].any()
            reconstructed[event.start_index:event.end_exclusive] = True
        assert np.array_equal(reconstructed, labels)
        label_audit.append({'record': record, 'path': str(label_path.relative_to(ROOT)),
                            'sha256': sha(label_path), 'rows': N[record],
                            'event_intervals_exactly_reconstruct_labels': True})
        for seed in SEEDS:
            residual = np.load(OUT / f'reference-{seed}_test{record}_residuals.npy')
            for form, contribution in energies(residual).items():
                scores = np.load(OUT / f'reference-{seed}-{form}_test{record}_scores.npy')
                assert np.array_equal(contribution.mean(1), scores)
                threshold = thresholds[seed][form]
                alarm = scores > threshold
                precision, recall, f1, _ = precision_recall_fscore_support(
                    labels[WARMUP:], alarm[WARMUP:], average='binary', zero_division=0)
                per_candidate = []
                for event in record_events.itertuples(index=False):
                    a, b = int(event.start_index), int(event.end_exclusive)
                    detected_rows = np.flatnonzero(alarm[a:b])
                    detected = bool(len(detected_rows))
                    # Every event gets a rank, including misses and events without direct truth.
                    order = np.argsort(-contribution[a:b].mean(0), kind='stable')
                    ranking = [targets[index] for index in order]
                    row = {
                        'model': f'reference-{seed}-{form}', 'seed': seed, 'scoring': form,
                        'record': record, 'attack_id': event.attack_id,
                        'start': a, 'end_exclusive': b, 'duration': b - a,
                        'hit': detected, 'coverage': float(alarm[a:b].mean()),
                        'first_hit_delay_rows': int(detected_rows[0]) if detected else None,
                        'direct_eligible': bool(event.direct_eligible),
                        'truth': event.direct_scored_targets,
                        'ranked_channels': ';'.join(ranking),
                    }
                    if event.direct_eligible:
                        named = set(event.direct_scored_targets.split(';'))
                        assert named and named <= set(targets)
                        for k in TOP_K:
                            found = len(set(ranking[:k]) & named)
                            row[f'hit{k}'] = found > 0
                            row[f'recall{k}'] = found / len(named)
                            row[f'joint{k}'] = detected and found > 0
                            row[f'joint_recall{k}'] = (found / len(named)) if detected else 0.0
                    event_rows.append(row)
                    per_candidate.append(row)
                negatives = ~labels[WARMUP:]
                false_alarm = alarm[WARMUP:] & negatives
                episodes = int(np.diff(np.r_[False, false_alarm].astype(int)).clip(0).sum())
                metrics.append({
                    'model': f'reference-{seed}-{form}', 'seed': seed, 'scoring': form,
                    'record': record, 'points': N[record] - WARMUP,
                    'warmup_excluded': WARMUP, 'positives': int(labels[WARMUP:].sum()),
                    'ap': float(average_precision_score(labels[WARMUP:], scores[WARMUP:])),
                    'roc_auc': float(roc_auc_score(labels[WARMUP:], scores[WARMUP:])),
                    'precision': float(precision), 'recall': float(recall), 'f1': float(f1),
                    'normal_fpr': float(alarm[WARMUP:][negatives].mean()),
                    'false_alarm_episodes': episodes,
                    'normal_hours': int(negatives.sum()) / 3600,
                    'false_alarm_episodes_per_normal_hour': episodes / (int(negatives.sum()) / 3600),
                    'threshold_unchanged': threshold, 'events': len(per_candidate),
                    'events_hit': sum(row['hit'] for row in per_candidate),
                    'event_macro_coverage': float(np.mean([row['coverage'] for row in per_candidate])),
                    'event_median_coverage': float(np.median([row['coverage'] for row in per_candidate])),
                })
            del residual, contribution, scores
    events = pd.DataFrame(event_rows)
    metrics = pd.DataFrame(metrics)
    assert len(events) == 52 * 9 and len(metrics) == 18
    events.to_csv(OUT / 'events_and_localization.csv', index=False)
    metrics.to_csv(OUT / 'metrics.csv', index=False)
    write_json(OUT / 'label_audit.json', {
        'labels_loaded_after_all_predictions': True, 'records': label_audit,
        'eligibility_sha256': sha(ELIGIBILITY), 'events': 52,
        'partial_direct_eligible_events': 13, 'fully_covered_root_cause_events': 0,
    })
    direct = events[events.direct_eligible].copy()
    aggregate = {'eligible_events': ('attack_id', 'size'), 'events_hit': ('hit', 'sum')}
    for k in TOP_K:
        for field in (f'hit{k}', f'recall{k}', f'joint{k}', f'joint_recall{k}'):
            aggregate[field] = (field, 'mean')
    localized = direct.groupby(['model', 'seed', 'scoring'], as_index=False).agg(**aggregate)
    assert len(localized) == 9 and localized.eligible_events.eq(13).all()
    localized.to_csv(OUT / 'localization_all13.csv', index=False)
    direct.groupby(['model', 'seed', 'scoring', 'record'], as_index=False).agg(**aggregate).to_csv(
        OUT / 'localization_by_record.csv', index=False)
    metric_fields = ['ap', 'roc_auc', 'precision', 'recall', 'f1', 'normal_fpr',
                     'false_alarm_episodes_per_normal_hour', 'events_hit',
                     'event_macro_coverage', 'event_median_coverage']
    seed_summary = metrics.groupby(['scoring', 'record'])[metric_fields].agg(['mean', 'std', 'count'])
    seed_summary.columns = ['_'.join(column) for column in seed_summary.columns]
    seed_summary.to_csv(OUT / 'metrics_across_seeds.csv')
    localization_fields = [field for field in aggregate if field not in ('eligible_events', 'events_hit')]
    localization_summary = localized.groupby('scoring')[localization_fields].agg(['mean', 'std', 'count'])
    localization_summary.columns = ['_'.join(column) for column in localization_summary.columns]
    localization_summary.to_csv(OUT / 'localization_across_seeds.csv')
    ranking_stability(events)
    return metrics


def ranking_stability(events):
    """All 52 attacks × all three unordered seed pairs; misses stay in every table."""
    rows = []
    for (form, record, attack_id), group in events.groupby(['scoring', 'record', 'attack_id']):
        assert len(group) == 3 and set(group.seed) == set(SEEDS)
        by_seed = {int(row.seed): row for row in group.itertuples(index=False)}
        for seed_a, seed_b in combinations(SEEDS, 2):
            left, right = by_seed[seed_a], by_seed[seed_b]
            assert left.direct_eligible == right.direct_eligible and left.truth == right.truth
            left_rank = left.ranked_channels.split(';')
            right_rank = right.ranked_channels.split(';')
            for k in TOP_K:
                first, second = set(left_rank[:k]), set(right_rank[:k])
                rows.append({
                    'scoring': form, 'record': record, 'attack_id': attack_id,
                    'seed_a': seed_a, 'seed_b': seed_b, 'k': k,
                    'jaccard': len(first & second) / len(first | second),
                    'topk_a': ';'.join(left_rank[:k]), 'topk_b': ';'.join(right_rank[:k]),
                    'detected_a': bool(left.hit), 'detected_b': bool(right.hit),
                    'both_detected': bool(left.hit and right.hit),
                    'direct_eligible': bool(left.direct_eligible), 'truth': left.truth,
                    'joint_success_a': bool(getattr(left, f'joint{k}')) if left.direct_eligible else None,
                    'joint_success_b': bool(getattr(right, f'joint{k}')) if right.direct_eligible else None,
                })
    table = pd.DataFrame(rows)
    assert len(table) == 52 * 3 * 3 * 3
    table.to_csv(OUT / 'ranking_jaccard_by_event.csv', index=False)
    summaries = []
    for name, subset in (('all52_events', table), ('partial_direct13_events', table[table.direct_eligible])):
        summary = subset.groupby(['scoring', 'k', 'seed_a', 'seed_b'], as_index=False).agg(
            events=('attack_id', 'size'), jaccard_mean=('jaccard', 'mean'),
            jaccard_median=('jaccard', 'median'), jaccard_min=('jaccard', 'min'),
            both_detected_events=('both_detected', 'sum'))
        assert summary.events.eq(52 if name == 'all52_events' else 13).all()
        summary.insert(0, 'scope', name)
        summaries.append(summary)
    pd.concat(summaries, ignore_index=True).to_csv(OUT / 'ranking_jaccard_summary.csv', index=False)


def main():
    OUT.mkdir(parents=True, exist_ok=False)
    begin = time.perf_counter()
    phase = 'freeze'
    write_json(OUT / 'status.json', {'status': 'RUNNING', 'host': os.uname().nodename,
                                    'started_utc': utc_now()})
    try:
        torch.set_num_threads(4)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        assert torch.cuda.is_available()
        gpu = torch.cuda.get_device_name(0)
        assert 'A40' in gpu, 'Replay on the allocated A40; do not silently change hardware.'
        torch.cuda.reset_peak_memory_stats()
        config, thresholds, reference_manifests, freeze = freeze_inputs()
        phase = 'normal_replay_and_predictions'
        prediction_hashes = predict(config, freeze)
        phase = 'frozen_label_evaluation'
        metrics = score_saved_predictions(thresholds, prediction_hashes)
        verify_unchanged(freeze)
        write_json(OUT / 'manifest.json', {
            'completed_utc': utc_now(), 'elapsed_seconds': time.perf_counter() - begin,
            'gpu': gpu, 'torch_version': torch.__version__, 'python_version': sys.version,
            'peak_gpu_allocated_bytes': torch.cuda.max_memory_allocated(),
            'training_seeds': SEEDS, 'candidate_count': 9, 'score_forms': FORMS,
            'training_updates': 0, 'threshold_updates': 0, 'train4_used': False,
            'normal_replay': 'Exact residual and three-score equality for all three A40 checkpoints.',
            'evaluation_role': 'Exploratory repeated evaluation of already-observed attacks; no fresh holdout.',
            'localization_scope': '13 partially covered direct-target events; misses retained; not causal root truth.',
            'ranking_scope': 'All52 and partial-direct13, all three unordered training-seed pairs; no detection filtering.',
            'seed_statistics': 'Sample standard deviation across three training seeds, not data-sampling uncertainty.',
            'latency_scope': 'First-hit row offset is descriptive; CATCH uses future observations within offline windows.',
            'reference_best_epochs': {seed: reference_manifests[seed]['best_epoch'] for seed in SEEDS},
            'source_freeze_sha256': sha(OUT / 'source_freeze.json'),
            'source_inventory_sha256': sha(OUT / 'source_inventory.json'),
            'predictions_saved_before_labels': True, 'common_warmup_excluded': WARMUP,
            'score_selection': 'None: all time/frequency/joint candidates and all seeds reported.',
        })
        write_json(OUT / 'status.json', {'status': 'COMPLETED', 'completed_utc': utc_now()})
        print(metrics[['seed', 'scoring', 'record', 'ap', 'normal_fpr', 'events_hit',
                       'event_macro_coverage']].to_string(index=False), flush=True)
    except Exception:
        write_json(OUT / 'status.json', {'status': 'FAILED', 'phase': phase,
                                        'traceback': traceback.format_exc(), 'failed_utc': utc_now()})
        raise


if __name__ == '__main__':
    main()
