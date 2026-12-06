"""Frozen observed-attack evaluation of the four context/frequency CATCH cells.

No fitting, threshold change, new mapping, score selection, or train4 access.
Run inside the allocated A40 container after all four training cells complete.
"""
from datetime import datetime, timezone
import gc
import json
import os
from pathlib import Path
import pickle
import shutil
import sys
import time
import traceback
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score, precision_recall_fscore_support, roc_auc_score

import context_factorial as cf
from common import DATA, SPLITS, WIDTH, sha, write_json
from audit_normal import read_features
from train_catch import energies
from trained_mask import CATCHModel, infer
from trained_mask_model import install_control
from strict_mask_screen import strict_attention

HERE, ROOT = cf.HERE, cf.ROOT
CELLS, FORMS, EXTRA = cf.CELLS, cf.FORMS, cf.EXTRA
OUT = ROOT / 'results/evidence_paths/factorial-attacks-v1'
ATTACK = ROOT / 'results/relations/attack-data-2021'
ELIGIBILITY = ROOT / 'results/context/attack-eligibility/event_eligibility.csv'
EVALUATION_FREEZE = HERE / 'FACTORIAL_EVALUATION_FREEZE.json'
N = {1: 53248, 2: 229376}
LABEL_DIRS = {1: ROOT / 'results/hai/expanded-2021',
              2: ROOT / 'results/hai/test2-confirmation-v2-2021'}
TOP_K, WARMUP = (1, 3, 5), 8


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def cell_folder(cell):
    return ROOT / f'results/evidence_paths/factorial-{cell}-2021-v1'


def check_evaluation_freeze():
    prospective = json.loads(EVALUATION_FREEZE.read_text())
    assert {'evaluate_factorial.py', 'FACTORIAL_EVALUATION.md'} <= set(prospective)
    for filename, digest in prospective.items():
        assert sha(HERE / filename) == digest, f'Changed evaluator source: {filename}'
    cf.check_prospective_freeze()


def snapshot_sources():
    paths = {HERE / 'evaluate_factorial.py', HERE / 'FACTORIAL_EVALUATION.md',
             EVALUATION_FREEZE, HERE / 'context_factorial.py',
             HERE / 'FACTORIAL_PROTOCOL.md', cf.FREEZE}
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
    """Freeze all four trained candidates before parsing attack feature values."""
    check_evaluation_freeze()
    assert json.loads((cf.CACHE / 'status.json').read_text())['status'] == 'COMPLETED'
    assert json.loads((ATTACK / 'status.json').read_text())['status'] == 'COMPLETED'
    cache_manifest = json.loads((cf.CACHE / 'manifest.json').read_text())
    cf.verify_source_inventory(cache_manifest['source_sha256'])
    assert cache_manifest['extra_columns'] == EXTRA
    assert cache_manifest['fit_points'] == 393216 and cache_manifest['base29_exactly_preserved'] is True
    assert cache_manifest['train4_used'] is False and cache_manifest['attack_data_used'] is False
    attack_manifest = json.loads((ATTACK / 'data_manifest.json').read_text())
    assert attack_manifest['normal_scaler_sha256'] == sha(DATA / 'scaler.pkl')
    assert cache_manifest['base_scaler_sha256'] == sha(DATA / 'scaler.pkl')
    frozen, thresholds, configs, manifests = {}, {}, {}, {}
    for path in (cf.CACHE / 'manifest.json', cf.CACHE / 'columns.json',
                 cf.CACHE / 'extra_scaler.pkl', cf.CACHE / 'extra_scaler.npz',
                 cf.CACHE / 'train1_real.npy', DATA / 'scaler.pkl', DATA / 'columns.json',
                 DATA / 'manifest.json', ATTACK / 'data_manifest.json', ELIGIBILITY):
        frozen[str(path.relative_to(ROOT))] = sha(path)
    for filename, expected in cache_manifest['cache_sha256'].items():
        assert sha(cf.CACHE / filename) == expected
    for record in (1, 2):
        # Hash bytes now; parse labels only after every prediction is saved.
        label_path = LABEL_DIRS[record] / 'labels.npy'
        frozen[str(label_path.relative_to(ROOT))] = sha(label_path)
        metadata = next(row for row in attack_manifest['records'] if row['record'] == record)
        assert metadata['evaluated_rows'] == N[record]
        expected_files = {
            ATTACK / f'test{record}_real.npy': metadata['array_sha256'],
            ROOT / f'dataset/hai-23.05/hai-test{record}.csv': metadata['hai_sha256'],
            ROOT / f'dataset/haiend-23.05/end-test{record}.csv': metadata['end_download']['sha256'],
        }
        for path, expected in expected_files.items():
            digest = sha(path)
            assert digest == expected, f'Attack source differs from paired-data manifest: {path}'
            frozen[str(path.relative_to(ROOT))] = digest
    for cell in CELLS:
        folder = cell_folder(cell)
        assert json.loads((folder / 'status.json').read_text())['status'] == 'COMPLETED'
        manifest = json.loads((folder / 'manifest.json').read_text())
        mask, context = cell.split('-')
        assert manifest['cell'] == cell and manifest['mask'] == mask and manifest['context'] == context
        assert manifest['seed'] == 2021 and manifest['updates'] == 1152
        assert manifest['parameters'] == 386726720 and manifest['evaluation_rng_base'] == 2021
        assert manifest['train4_used'] is False and manifest['attack_data_used'] is False
        assert manifest['normal_only'] is True
        assert 'A40' in manifest['gpu'] and manifest['torch_version'] == torch.__version__
        assert manifest['checkpoint_sha256'] == sha(folder / 'checkpoint.pt')
        assert manifest['cache_manifest_sha256'] == sha(cf.CACHE / 'manifest.json')
        assert manifest['base_scaler_sha256'] == sha(DATA / 'scaler.pkl')
        assert manifest['extra_scaler_sha256'] == sha(cf.CACHE / 'extra_scaler.pkl')
        cf.verify_source_inventory(manifest['source_sha256'])
        manifests[cell] = manifest
        config = json.loads((folder / 'backbone_config.json').read_text())
        assert config['c_in'] == 50 and config['num_epochs'] == 12 and config['batch_size'] == 32
        configs[cell] = config
        limits = json.loads((folder / 'thresholds.json').read_text())
        assert set(limits) == set(FORMS) and all(np.isfinite(value) and value >= 0 for value in limits.values())
        thresholds[cell] = limits
        files = ('status.json', 'manifest.json', 'backbone_config.json', 'cell_config.json',
                 'checkpoint.pt', 'training.json', 'thresholds.json', 'normal_scores.csv',
                 'validation1_residuals.npy', *[f'validation1_{form}_scores.npy' for form in FORMS])
        for filename in files:
            path = folder / filename
            frozen[str(path.relative_to(ROOT))] = sha(path)
            if path.suffix in ('.json', '.csv'):
                destination = OUT / 'frozen_inputs' / cell / filename
                destination.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(path, destination)
    assert all(configs[cell] == configs[CELLS[0]] for cell in CELLS)
    assert len({manifests[cell]['initial_state_sha256'] for cell in CELLS}) == 1
    assert all(manifests[cell]['source_sha256'] == manifests[CELLS[0]]['source_sha256'] for cell in CELLS)
    source_hashes = snapshot_sources()
    freeze = {'created_utc': utc_now(), 'input_sha256': frozen, 'source_sha256': source_hashes,
              'cells': CELLS, 'thresholds': thresholds, 'score_forms': FORMS, 'candidate_count': 12,
              'extra_columns': EXTRA, 'copy_target_indices': [0, 1, 2],
              'normal_rng': '2021 + record*100000 + absolute_start//2048',
              'attack_rng': '2021 + record*1000000 + window', 'attack_rows': N,
              'common_warmup_excluded': WARMUP, 'labels_parsed': False,
              'training_updates': 0, 'threshold_updates': 0, 'train4_used': False}
    write_json(OUT / 'source_freeze.json', freeze)
    return configs[CELLS[0]], thresholds, manifests, freeze, attack_manifest


def verify_unchanged(freeze):
    for field in ('input_sha256', 'source_sha256'):
        for relative, expected in freeze[field].items():
            assert sha(ROOT / relative) == expected, f'Changed frozen file: {relative}'


def paired_attack_inputs(attack_manifest):
    """Use literal existing column names and exact timestamps; never infer mappings."""
    folder = OUT / 'attack_inputs'
    folder.mkdir()
    columns = json.loads((cf.CACHE / 'columns.json').read_text())
    old_columns = json.loads((DATA / 'columns.json').read_text())
    assert columns['extra'] == EXTRA and columns['base'] == old_columns['base']
    assert columns['targets'] == old_columns['targets'] and columns['copy_target_indices'] == [0, 1, 2]
    with (cf.CACHE / 'extra_scaler.pkl').open('rb') as stream:
        extra_scaler = pickle.load(stream)
    with (DATA / 'scaler.pkl').open('rb') as stream:
        base_scaler = pickle.load(stream)
    assert extra_scaler.n_features_in_ == 3 and extra_scaler.n_samples_seen_ == 393216
    descriptions, hashes = [], {}
    for record in (1, 2):
        hai = read_features(ROOT / f'dataset/hai-23.05/hai-test{record}.csv', 86)
        end = read_features(ROOT / f'dataset/haiend-23.05/end-test{record}.csv', 225)
        prefix = hai.iloc[:N[record]]
        assert len(prefix) == N[record] and prefix.index.isin(end.index).all()
        extra_frame = end.loc[prefix.index, EXTRA]
        assert extra_frame.index.equals(prefix.index) and list(extra_frame.columns) == EXTRA
        previous = np.load(ATTACK / f'test{record}_real.npy', mmap_mode='r')
        assert previous.shape == (N[record], 50)
        # Verify that the exact timestamp-selected HAI prefix matches the original29 cached inputs.
        raw_base = prefix[columns['base']].to_numpy(dtype=np.float64)
        checked_base = ((raw_base - base_scaler.mean_[:29]) / base_scaler.scale_[:29]).astype(np.float32)
        assert np.array_equal(checked_base, previous[:, :29])
        values = np.zeros((N[record], 50), dtype=np.float32)
        values[:, :29] = previous[:, :29]
        values[:, 29:32] = extra_scaler.transform(extra_frame.to_numpy(dtype=np.float64)).astype(np.float32)
        assert np.isfinite(values).all() and np.all(values[:, 32:] == 0)
        assert np.array_equal(values[:, :29], previous[:, :29])
        metadata = next(row for row in attack_manifest['records'] if row['record'] == record)
        assert str(prefix.index[0]) == metadata['prefix_start']
        assert str(prefix.index[-1]) == metadata['prefix_end']
        path = folder / f'test{record}_real.npy'
        np.save(path, values)
        hashes[str(path.relative_to(OUT))] = sha(path)
        descriptions.append({'record': record, 'rows': N[record],
            'start': str(prefix.index[0]), 'end': str(prefix.index[-1]),
            'exact_timestamp_pairing': True, 'base29_exact_replay': True,
            'extra_columns': EXTRA, 'extra_scaler_refitted': False,
            'copy_definition': 'Current measured columns0:3 copied to29:32; remaining18 slots zero.'})
        del hai, end, prefix, extra_frame, previous, raw_base, checked_base, values
    write_json(folder / 'manifest.json', {'records': descriptions, 'array_sha256': hashes,
        'base_scaler_sha256': sha(DATA / 'scaler.pkl'),
        'extra_scaler_sha256': sha(cf.CACHE / 'extra_scaler.pkl'),
        'labels_parsed': False, 'mapping': 'Exact existing column names, no aliases or attack-target additions.'})
    return {record: np.load(folder / f'test{record}_real.npy', mmap_mode='r') for record in (1, 2)}, hashes


def predict(config, attack_inputs, freeze):
    normal = {1: np.load(cf.CACHE / 'train1_real.npy', mmap_mode='r')}
    replay_folder = OUT / 'normal_replay'
    replay_folder.mkdir()
    replay_rows, state_rows, hashes = [], [], {}
    for cell in CELLS:
        mask, context = cell.split('-')
        folder = cell_folder(cell)
        model = CATCHModel(SimpleNamespace(**config))
        install_control(model, mask)
        model.cuda().eval()
        handles = strict_attention(model)
        model.load_state_dict(torch.load(folder / 'checkpoint.pt', map_location='cpu', weights_only=True))
        before = cf.state_digest(model)
        assert all(parameter.requires_grad for parameter in model.parameters())
        actual = cf.normal_residuals(model, normal, context, 1, *SPLITS['validation'])
        expected = np.load(folder / 'validation1_residuals.npy')
        np.save(replay_folder / f'{cell}_validation1_actual.npy', actual)
        exact = bool(np.array_equal(actual, expected))
        replay_rows.append({'cell': cell, 'kind': 'normal_validation_residuals', 'exact': exact,
                            'maximum_absolute_difference': float(np.max(np.abs(actual.astype(np.float64) - expected)))})
        write_json(OUT / 'replay.json', replay_rows)
        assert exact, 'Normal replay failed; actual residuals saved; do not relax tolerance.'
        for form, contribution in energies(actual).items():
            scores = contribution.mean(1)
            saved = np.load(folder / f'validation1_{form}_scores.npy')
            exact = bool(np.array_equal(scores, saved))
            replay_rows.append({'cell': cell, 'kind': f'normal_{form}_score', 'exact': exact,
                                'maximum_absolute_difference': float(np.max(np.abs(scores - saved)))})
            write_json(OUT / 'replay.json', replay_rows)
            assert exact
        del actual, expected, scores, contribution, saved
        for record in (1, 2):
            blocks = []
            for window in range(N[record] // WIDTH):
                values = cf.cell_inputs(attack_inputs, context, record, slice(window * WIDTH, (window + 1) * WIDTH))
                error, _, _ = infer(model, values, 2021 + record * 1000000 + window)
                blocks.append(error)
            residual = np.ascontiguousarray(np.stack(blocks), dtype=np.float32)
            assert residual.shape == (N[record] // WIDTH, WIDTH, 15) and np.isfinite(residual).all()
            path = OUT / f'{cell}_test{record}_residuals.npy'
            np.save(path, residual); hashes[path.name] = sha(path)
            for form, contribution in energies(residual).items():
                scores = contribution.mean(1)
                assert scores.shape == (N[record],) and np.isfinite(scores).all()
                path = OUT / f'{cell}-{form}_test{record}_scores.npy'
                np.save(path, scores); hashes[path.name] = sha(path)
            del blocks, error, residual, contribution, scores
        after = cf.state_digest(model)
        assert before == after and all(parameter.grad is None for parameter in model.parameters())
        state_rows.append({'cell': cell, 'before_sha256': before, 'after_sha256': after, 'gradients_none': True})
        for handle in handles:
            handle.remove()
        del model, values
        gc.collect(); torch.cuda.empty_cache()
        print(f'Exact normal replay and both attack predictions complete: {cell}', flush=True)
    assert len(hashes) == 32
    verify_unchanged(freeze)
    write_json(OUT / 'model_state_checks.json', state_rows)
    write_json(OUT / 'prediction_status.json', {
        'status': 'ALL12_CANDIDATES_PREDICTED_BEFORE_LABEL_LOAD', 'completed_utc': utc_now(),
        'prediction_sha256': hashes, 'residual_arrays': 8, 'score_arrays': 24, 'labels_parsed': False})
    return hashes


def describe_event(event, alarm, contribution, targets, cell, form):
    a, b = int(event.start_index), int(event.end_exclusive)
    detected_rows = np.flatnonzero(alarm[a:b])
    detected = bool(len(detected_rows))
    order = np.argsort(-contribution[a:b].mean(0), kind='stable')
    ranking = [targets[index] for index in order]
    mask, context = cell.split('-')
    row = {'model': f'{cell}-{form}', 'cell': cell, 'mask': mask, 'context': context,
           'scoring': form, 'seed': 2021, 'record': int(event.record), 'attack_id': event.attack_id,
           'start': a, 'end_exclusive': b, 'duration': b - a, 'hit': detected,
           'coverage': float(alarm[a:b].mean()),
           'first_hit_delay_rows': int(detected_rows[0]) if detected else None,
           'direct_eligible': bool(event.direct_eligible), 'truth': event.direct_scored_targets,
           'ranked_channels': ';'.join(ranking)}
    if event.direct_eligible:
        truth = set(event.direct_scored_targets.split(';'))
        assert truth and truth <= set(targets)
        for k in TOP_K:
            found = len(set(ranking[:k]) & truth)
            row[f'hit{k}'] = found > 0
            row[f'recall{k}'] = found / len(truth)
            row[f'joint{k}'] = detected and found > 0
            row[f'joint_recall{k}'] = found / len(truth) if detected else 0.0
    return row


def factorial_contrasts(table, groups, fields):
    """Raw signed contrasts; never reverse an inconvenient metric's sign."""
    rows = []
    for key, group in table.groupby(groups, sort=True):
        key = key if isinstance(key, tuple) else (key,)
        assert len(group) == 4 and set(group.cell) == set(CELLS)
        values = group.set_index('cell')
        for field in fields:
            fr, fc, sr, sc = [float(values.loc[cell, field]) for cell in CELLS]
            assert np.isfinite([fr, fc, sr, sc]).all()
            direction = 'lower' if field in ('normal_fpr', 'false_alarm_episodes_per_normal_hour') else 'higher'
            rows.append({**dict(zip(groups, key)), 'metric': field, 'preferred_direction': direction,
                'frequency_real': fr, 'frequency_copy': fc, 'shared_real': sr, 'shared_copy': sc,
                'frequency_real_minus_copy': fr - fc, 'shared_real_minus_copy': sr - sc,
                'interaction_frequency_minus_shared': (fr - fc) - (sr - sc)})
    return pd.DataFrame(rows)


def evaluate_saved(thresholds, prediction_hashes, input_hashes):
    barrier = json.loads((OUT / 'prediction_status.json').read_text())
    assert barrier['status'] == 'ALL12_CANDIDATES_PREDICTED_BEFORE_LABEL_LOAD'
    for relative, expected in {**prediction_hashes, **input_hashes}.items():
        assert sha(OUT / relative) == expected
    # First parsing of the event labels/eligibility in this process occurs here.
    eligibility = pd.read_csv(ELIGIBILITY, keep_default_na=False)
    assert eligibility.direct_eligible.dtype == bool
    assert len(eligibility) == 52 and int(eligibility.direct_eligible.sum()) == 13
    assert not eligibility.duplicated(['record', 'attack_id']).any()
    assert not eligibility.all_named_targets_scored.any()
    targets = json.loads((cf.CACHE / 'columns.json').read_text())['targets']
    assert len(targets) == 15 and len(set(targets)) == 15
    metrics, events, label_audit = [], [], []
    for record in (1, 2):
        path = LABEL_DIRS[record] / 'labels.npy'
        raw = np.load(path)
        assert raw.shape == (N[record],) and np.isin(raw, (0, 1)).all()
        labels = raw.astype(bool)
        selected = eligibility[eligibility.record == record]
        assert len(selected) == {1: 14, 2: 38}[record]
        assert int(selected.direct_eligible.sum()) == {1: 4, 2: 9}[record]
        reconstructed = np.zeros(N[record], dtype=bool)
        for event in selected.itertuples(index=False):
            assert WARMUP <= event.start_index < event.end_exclusive <= N[record]
            assert not reconstructed[event.start_index:event.end_exclusive].any()
            reconstructed[event.start_index:event.end_exclusive] = True
        assert np.array_equal(reconstructed, labels)
        label_audit.append({'record': record, 'path': str(path.relative_to(ROOT)), 'sha256': sha(path),
                            'event_intervals_exactly_reconstruct_labels': True})
        for cell in CELLS:
            mask, context = cell.split('-')
            residual = np.load(OUT / f'{cell}_test{record}_residuals.npy')
            for form, contribution in energies(residual).items():
                scores = np.load(OUT / f'{cell}-{form}_test{record}_scores.npy')
                assert np.array_equal(contribution.mean(1), scores)
                threshold = thresholds[cell][form]
                alarm = scores > threshold
                precision, recall, f1, _ = precision_recall_fscore_support(
                    labels[WARMUP:], alarm[WARMUP:], average='binary', zero_division=0)
                per_candidate = [describe_event(event, alarm, contribution, targets, cell, form)
                                 for event in selected.itertuples(index=False)]
                events.extend(per_candidate)
                negatives = ~labels[WARMUP:]
                false_alarm = alarm[WARMUP:] & negatives
                episodes = int(np.diff(np.r_[False, false_alarm].astype(int)).clip(0).sum())
                metrics.append({'model': f'{cell}-{form}', 'cell': cell, 'mask': mask, 'context': context,
                    'seed': 2021, 'scoring': form, 'record': record, 'points': N[record] - WARMUP,
                    'warmup_excluded': WARMUP, 'positives': int(labels[WARMUP:].sum()),
                    'ap': float(average_precision_score(labels[WARMUP:], scores[WARMUP:])),
                    'roc_auc': float(roc_auc_score(labels[WARMUP:], scores[WARMUP:])),
                    'precision': float(precision), 'recall': float(recall), 'f1': float(f1),
                    'normal_fpr': float(alarm[WARMUP:][negatives].mean()),
                    'false_alarm_episodes': episodes, 'normal_hours': int(negatives.sum()) / 3600,
                    'false_alarm_episodes_per_normal_hour': episodes / (int(negatives.sum()) / 3600),
                    'threshold_unchanged': threshold, 'events': len(per_candidate),
                    'events_hit': sum(row['hit'] for row in per_candidate),
                    'event_recall': float(np.mean([row['hit'] for row in per_candidate])),
                    'event_macro_coverage': float(np.mean([row['coverage'] for row in per_candidate])),
                    'event_median_coverage': float(np.median([row['coverage'] for row in per_candidate]))})
            del residual, contribution, scores
    metrics = pd.DataFrame(metrics); events = pd.DataFrame(events)
    assert len(metrics) == 24 and len(events) == 52 * 12
    metrics.to_csv(OUT / 'metrics.csv', index=False)
    events.to_csv(OUT / 'events_and_localization.csv', index=False)
    write_json(OUT / 'label_audit.json', {'records': label_audit, 'events': 52,
        'partial_direct_eligible_events': 13, 'fully_covered_root_cause_events': 0,
        'labels_loaded_after_all_predictions': True, 'eligibility_sha256': sha(ELIGIBILITY)})
    direct = events[events.direct_eligible]
    aggregation = {'eligible_events': ('attack_id', 'size'), 'events_hit': ('hit', 'sum')}
    localization_fields = []
    for k in TOP_K:
        for field in (f'hit{k}', f'recall{k}', f'joint{k}', f'joint_recall{k}'):
            aggregation[field] = (field, 'mean'); localization_fields.append(field)
    group_columns = ['model', 'cell', 'mask', 'context', 'scoring']
    localization = direct.groupby(group_columns, as_index=False).agg(**aggregation)
    by_record = direct.groupby(group_columns + ['record'], as_index=False).agg(**aggregation)
    assert len(localization) == 12 and localization.eligible_events.eq(13).all()
    assert len(by_record) == 24
    localization.to_csv(OUT / 'localization_all13.csv', index=False)
    by_record.to_csv(OUT / 'localization_by_record.csv', index=False)
    metric_fields = ['ap', 'roc_auc', 'precision', 'recall', 'f1', 'normal_fpr',
                     'false_alarm_episodes_per_normal_hour', 'event_recall',
                     'event_macro_coverage', 'event_median_coverage']
    factorial_contrasts(metrics, ['record', 'scoring'], metric_fields).to_csv(
        OUT / 'detection_contrasts.csv', index=False)
    factorial_contrasts(localization, ['scoring'], localization_fields).to_csv(
        OUT / 'localization_contrasts_all13.csv', index=False)
    factorial_contrasts(by_record, ['record', 'scoring'], localization_fields).to_csv(
        OUT / 'localization_contrasts_by_record.csv', index=False)
    return metrics


def main():
    OUT.mkdir(parents=True, exist_ok=False)
    begin, phase = time.perf_counter(), 'source_and_candidate_freeze'
    write_json(OUT / 'status.json', {'status': 'RUNNING', 'host': os.uname().nodename, 'started_utc': utc_now()})
    try:
        torch.set_num_threads(4)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        assert torch.cuda.is_available() and 'A40' in torch.cuda.get_device_name(0)
        torch.cuda.reset_peak_memory_stats()
        config, thresholds, manifests, freeze, attack_manifest = freeze_inputs()
        phase = 'exact_paired_attack_inputs'
        attack_inputs, input_hashes = paired_attack_inputs(attack_manifest)
        phase = 'normal_replay_and_all_predictions'
        prediction_hashes = predict(config, attack_inputs, freeze)
        phase = 'labels_metrics_and_frozen_contrasts'
        metrics = evaluate_saved(thresholds, prediction_hashes, input_hashes)
        verify_unchanged(freeze)
        write_json(OUT / 'manifest.json', {'completed_utc': utc_now(), 'elapsed_seconds': time.perf_counter() - begin,
            'gpu': torch.cuda.get_device_name(0), 'torch_version': torch.__version__, 'python_version': sys.version,
            'peak_gpu_allocated_bytes': torch.cuda.max_memory_allocated(), 'cells': CELLS,
            'seed': 2021, 'score_forms': FORMS, 'candidate_count': 12,
            'training_updates': 0, 'threshold_updates': 0, 'train4_used': False,
            'prediction_files': 32, 'all_predictions_saved_before_labels': True,
            'source_freeze_sha256': sha(OUT / 'source_freeze.json'),
            'source_inventory_sha256': sha(OUT / 'source_inventory.json'),
            'attack_inputs_manifest_sha256': sha(OUT / 'attack_inputs/manifest.json'),
            'best_epochs': {cell: manifests[cell]['best_epoch'] for cell in CELLS},
            'interaction': '(frequency-real minus frequency-copy) minus (shared-real minus shared-copy)',
            'selection': 'None: all four cells and three score forms are reported.',
            'uncertainty': 'One training seed; no significance, cross-seed consistency, or fresh attack confirmation.',
            'evaluation_role': 'Exploratory on already-observed attacks.',
            'localization_scope': '13 partially direct-target-covered events; misses retained; no causal root truth.',
            'latency_scope': 'Offline window uses future observations; first-hit row offset is not causal latency.'})
        write_json(OUT / 'status.json', {'status': 'COMPLETED', 'completed_utc': utc_now()})
        print(metrics[['cell', 'scoring', 'record', 'ap', 'normal_fpr', 'events_hit',
                       'event_macro_coverage']].to_string(index=False), flush=True)
    except Exception:
        write_json(OUT / 'status.json', {'status': 'FAILED', 'phase': phase,
            'traceback': traceback.format_exc(), 'failed_utc': utc_now()})
        raise


if __name__ == '__main__':
    main()
