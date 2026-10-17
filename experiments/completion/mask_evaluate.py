"""Frozen observed-attack scoring of shared-zero, independent-zero/real.

Run only inside the allocated A40 container. Every checkpoint and threshold is
fixed before prediction; every prediction is saved before labels are parsed.
"""
from datetime import datetime, timezone
import gc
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
from sklearn.metrics import average_precision_score, precision_recall_fscore_support, roc_auc_score

import mask_closure as mc
import mask_summary as summary
import evaluate_factorial as old

cf = mc.cf
ROOT, HERE = mc.ROOT, mc.HERE
CELLS, FORMS = mc.NEW, cf.FORMS
OUT = ROOT / 'results/completion/mask-attacks-v1'
FREEZE = HERE / 'MASK_EVALUATION_FREEZE.json'
BARRIER = 'ALL9_CANDIDATES_PREDICTED_BEFORE_LABEL_LOAD'
REQUIRED_SMALL = ('status.json', 'manifest.json', 'backbone_config.json', 'cell_config.json', 'thresholds.json')


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def file_stat(path):
    stat = path.stat()
    return {'bytes': stat.st_size, 'mtime_ns': stat.st_mtime_ns, 'inode': stat.st_ino}


def snapshot_sources():
    inventory = mc.snapshot(OUT)
    for path in (HERE / 'mask_evaluate.py', HERE / 'mask_summary.py', HERE / 'MASK_EVALUATION.md', FREEZE):
        relative = path.relative_to(ROOT)
        target = OUT / 'source' / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, target)
        inventory[str(relative)] = cf.sha(path)
        assert cf.sha(target) == inventory[str(relative)]
    cf.write_json(OUT / 'source_inventory.json', inventory)
    return inventory


def freeze_inputs():
    prospective = json.loads(FREEZE.read_text())
    assert prospective['schema_version'] == 1 and set(prospective['candidates']) == set(CELLS)
    required_sources = {str(path.relative_to(ROOT)) for path in (
        HERE / 'mask_evaluate.py', HERE / 'mask_summary.py', HERE / 'MASK_EVALUATION.md',
        cf.HERE / 'evaluate_factorial.py')}
    assert required_sources <= set(prospective['source'])
    cf.verify_source_inventory(prospective['source'])
    mc.check_freeze()
    assert json.loads((mc.PREFLIGHT / 'status.json').read_text())['status'] == 'COMPLETED'
    preflight = json.loads((mc.PREFLIGHT / 'manifest.json').read_text())
    checks = json.loads((mc.PREFLIGHT / 'checks.json').read_text())
    assert {row['cell'] for row in checks} == set(mc.ALL)
    assert all(row['anchor_validation1_exact'] for row in checks if row['cell'] in mc.ANCHORS)
    assert all(row['target_output_invariant_to_extra_context'] for row in checks if row['cell'].startswith('independent-'))
    assert json.loads((cf.CACHE / 'status.json').read_text())['status'] == 'COMPLETED'
    assert json.loads((old.ATTACK / 'status.json').read_text())['status'] == 'COMPLETED'
    cache = json.loads((cf.CACHE / 'manifest.json').read_text())
    cf.verify_source_inventory(cache['source_sha256'])
    assert cache['extra_columns'] == cf.EXTRA and cache['fit_points'] == 393216
    assert cache['base29_exactly_preserved'] is True and cache['train4_used'] is cache['attack_data_used'] is False
    assert preflight['cache_manifest_sha256'] == cf.sha(cf.CACHE / 'manifest.json')
    attack = json.loads((old.ATTACK / 'data_manifest.json').read_text())
    base_scaler_sha = cf.sha(old.DATA / 'scaler.pkl')
    assert attack['normal_scaler_sha256'] == cache['base_scaler_sha256'] == base_scaler_sha
    hashes, checkpoints, thresholds, configs, manifests = {}, {}, {}, {}, {}

    def freeze(path, expected=None):
        digest = cf.sha(path)
        assert expected is None or digest == expected, f'Changed input: {path}'
        hashes[str(path.relative_to(ROOT))] = digest
        return digest

    for path in (FREEZE, mc.FREEZE, mc.PREFLIGHT / 'status.json', mc.PREFLIGHT / 'manifest.json',
                 mc.PREFLIGHT / 'checks.json', cf.CACHE / 'manifest.json', cf.CACHE / 'columns.json',
                 cf.CACHE / 'extra_scaler.pkl', cf.CACHE / 'extra_scaler.npz',
                 old.DATA / 'scaler.pkl', old.DATA / 'columns.json', old.DATA / 'manifest.json',
                 old.ATTACK / 'data_manifest.json', old.ELIGIBILITY):
        freeze(path)
    for filename, digest in cache['cache_sha256'].items():
        freeze(cf.CACHE / filename, digest)
    for record in (1, 2):
        # Hash label/event bytes now; do not parse their values until the barrier.
        freeze(old.LABEL_DIRS[record] / 'labels.npy')
        metadata = next(row for row in attack['records'] if row['record'] == record)
        assert metadata['evaluated_rows'] == old.N[record]
        for path, digest in {
            old.ATTACK / f'test{record}_real.npy': metadata['array_sha256'],
            ROOT / f'dataset/hai-23.05/hai-test{record}.csv': metadata['hai_sha256'],
            ROOT / f'dataset/haiend-23.05/end-test{record}.csv': metadata['end_download']['sha256'],
        }.items():
            freeze(path, digest)
    for cell in CELLS:
        folder = mc.BASE / cell
        fixed = prospective['candidates'][cell]
        assert fixed['directory'] == str(folder.relative_to(ROOT))
        assert set(REQUIRED_SMALL) <= set(fixed['files_sha256'])
        for filename, digest in fixed['files_sha256'].items():
            assert Path(filename).name == filename and filename != 'checkpoint.pt'
            freeze(folder / filename, digest)
        assert json.loads((folder / 'status.json').read_text())['status'] == 'COMPLETED'
        manifest = json.loads((folder / 'manifest.json').read_text())
        mask, context = cell.split('-')
        assert manifest['cell'] == cell and manifest['mask'] == mask and manifest['context'] == context
        assert manifest['seed'] == manifest['evaluation_rng_base'] == 2021 and manifest['updates'] == 1152
        assert manifest['parameters'] == 386726720 and manifest['normal_only'] is True
        assert manifest['train4_used'] is manifest['attack_data_used'] is False
        assert 'A40' in manifest['gpu'] and manifest['torch_version'] == torch.__version__
        assert manifest['cache_manifest_sha256'] == cf.sha(cf.CACHE / 'manifest.json')
        assert manifest['base_scaler_sha256'] == base_scaler_sha
        assert manifest['extra_scaler_sha256'] == cf.sha(cf.CACHE / 'extra_scaler.pkl')
        assert manifest['initial_state_sha256'] == preflight['initial_state_sha256']
        cf.verify_source_inventory(manifest['source_sha256'])
        checkpoint = folder / 'checkpoint.pt'
        # Only this container process reads large weights. The prospective freeze
        # copies the trainer's recorded digest, without a login-node rehash.
        assert fixed['checkpoint_sha256'] == manifest['checkpoint_sha256']
        assert cf.sha(checkpoint) == fixed['checkpoint_sha256']
        checkpoints[str(checkpoint.relative_to(ROOT))] = dict(sha256=fixed['checkpoint_sha256'], **file_stat(checkpoint))
        config = json.loads((folder / 'backbone_config.json').read_text())
        assert config['c_in'] == 50 and config['num_epochs'] == 12 and config['batch_size'] == 32
        configs[cell], manifests[cell] = config, manifest
        limits = json.loads((folder / 'thresholds.json').read_text())
        assert set(limits) == set(FORMS) and all(np.isfinite(value) and value >= 0 for value in limits.values())
        thresholds[cell] = limits
        filenames = (*REQUIRED_SMALL, 'training.json', 'normal_scores.csv', 'channel_mse.csv',
                     'partial_shift_cases.csv', 'validation1_residuals.npy',
                     *[f'validation1_{form}_scores.npy' for form in FORMS])
        if mask == 'independent':
            independence = json.loads((folder / 'trained_independence.json').read_text())
            assert independence['exact'] and independence['state_unchanged']
            filenames += ('trained_independence.json',)
        for filename in filenames:
            path = folder / filename
            freeze(path)
            if path.suffix in ('.json', '.csv'):
                target = OUT / 'frozen_inputs' / cell / filename
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(path, target)
    assert all(configs[cell] == configs[CELLS[0]] for cell in CELLS)
    inventory = snapshot_sources()
    frozen = dict(created_utc=utc_now(), cells=CELLS, candidate_count=9, score_forms=FORMS,
        input_sha256=hashes, source_sha256=inventory, checkpoints=checkpoints, thresholds=thresholds,
        checkpoint_hash_policy='Trainer digest copied prospectively; actual bytes checked once inside the A40 job; final stat and loaded-state checks.',
        normal_rng='2021 + record*100000 + absolute_start//2048',
        attack_rng='2021 + record*1000000 + window', attack_rows=old.N, common_warmup_excluded=8,
        extra_columns=cf.EXTRA, labels_parsed=False, training_updates=0, threshold_updates=0, train4_used=False)
    cf.write_json(OUT / 'source_freeze.json', frozen)
    return configs[CELLS[0]], thresholds, manifests, frozen, attack


def verify_unchanged(frozen):
    for field in ('input_sha256', 'source_sha256'):
        cf.verify_source_inventory(frozen[field])
    for relative, expected in frozen['checkpoints'].items():
        assert file_stat(ROOT / relative) == {key: expected[key] for key in ('bytes', 'mtime_ns', 'inode')}


def predict(config, attack_inputs, frozen, manifests):
    normal = {1: np.load(cf.CACHE / 'train1_real.npy', mmap_mode='r')}
    replay_folder = OUT / 'normal_replay'; replay_folder.mkdir()
    replay, states, hashes = [], [], {}
    for cell in CELLS:
        mask, context = cell.split('-')
        folder = mc.BASE / cell
        model = old.CATCHModel(SimpleNamespace(**config))
        old.install_control(model, mask)
        model.cuda().eval()
        handles = old.strict_attention(model)
        model.load_state_dict(torch.load(folder / 'checkpoint.pt', map_location='cpu', weights_only=True))
        before = cf.state_digest(model)
        assert before == manifests[cell]['model_state_before_evaluation'] == manifests[cell]['model_state_after_evaluation']
        actual = cf.normal_residuals(model, normal, context, 1, *old.SPLITS['validation'])
        expected = np.load(folder / 'validation1_residuals.npy')
        np.save(replay_folder / f'{cell}_validation1_actual.npy', actual)
        checks = [('residual', actual, expected)]
        checks.extend((form, contribution.mean(1), np.load(folder / f'validation1_{form}_scores.npy'))
                      for form, contribution in old.energies(actual).items())
        for kind, value, saved in checks:
            exact = bool(np.array_equal(value, saved))
            replay.append(dict(cell=cell, kind=kind, exact=exact,
                maximum_absolute_difference=float(np.max(np.abs(value.astype(np.float64)-saved)))))
            cf.write_json(OUT / 'replay.json', replay)
            assert exact, 'Exact normal replay failed; preserve actual residuals and stop without tolerance changes.'
        for record in (1, 2):
            blocks = []
            for window in range(old.N[record] // old.WIDTH):
                value = mc.cell_inputs(attack_inputs, context, record,
                                      slice(window * old.WIDTH, (window + 1) * old.WIDTH))
                error, _, _ = old.infer(model, value, 2021 + record * 1000000 + window)
                blocks.append(error)
            residual = np.ascontiguousarray(np.stack(blocks), dtype=np.float32)
            assert residual.shape == (old.N[record] // old.WIDTH, old.WIDTH, 15) and np.isfinite(residual).all()
            path = OUT / f'{cell}_test{record}_residuals.npy'
            np.save(path, residual); hashes[path.name] = cf.sha(path)
            for form, contribution in old.energies(residual).items():
                score = contribution.mean(1)
                assert score.shape == (old.N[record],) and np.isfinite(score).all()
                path = OUT / f'{cell}-{form}_test{record}_scores.npy'
                np.save(path, score); hashes[path.name] = cf.sha(path)
            del blocks, error, residual, contribution, score
        after = cf.state_digest(model)
        assert before == after and all(parameter.grad is None for parameter in model.parameters())
        states.append(dict(cell=cell, before_sha256=before, after_sha256=after, gradients_none=True))
        for handle in handles:
            handle.remove()
        del model, actual, expected, checks, value, saved
        gc.collect(); torch.cuda.empty_cache()
        print(f'Exact validation replay and both attack predictions complete: {cell}', flush=True)
    assert len(hashes) == 24 and len(replay) == 12
    verify_unchanged(frozen)
    cf.write_json(OUT / 'model_state_checks.json', states)
    cf.write_json(OUT / 'prediction_status.json', dict(status=BARRIER, completed_utc=utc_now(),
        prediction_sha256=hashes, residual_arrays=6, score_arrays=18, labels_parsed=False))
    return hashes


def evaluate_saved(thresholds, prediction_hashes, input_hashes):
    barrier = json.loads((OUT / 'prediction_status.json').read_text())
    assert barrier['status'] == BARRIER and barrier['residual_arrays'] == 6 and barrier['score_arrays'] == 18
    for relative, digest in {**prediction_hashes, **input_hashes}.items():
        assert cf.sha(OUT / relative) == digest
    # The only label/eligibility parsing occurs after every cell/record/form is saved.
    eligibility = pd.read_csv(old.ELIGIBILITY, keep_default_na=False)
    assert eligibility.direct_eligible.dtype == bool and len(eligibility) == 52
    assert int(eligibility.direct_eligible.sum()) == 13 and not eligibility.all_named_targets_scored.any()
    assert not eligibility.duplicated(['record', 'attack_id']).any()
    targets = json.loads((cf.CACHE / 'columns.json').read_text())['targets']
    assert len(targets) == len(set(targets)) == 15
    metrics, events, labels_audit = [], [], []
    for record in (1, 2):
        path = old.LABEL_DIRS[record] / 'labels.npy'
        raw = np.load(path)
        assert raw.shape == (old.N[record],) and np.isin(raw, (0, 1)).all()
        labels = raw.astype(bool)
        selected = eligibility[eligibility.record.eq(record)]
        assert len(selected) == {1: 14, 2: 38}[record]
        assert int(selected.direct_eligible.sum()) == {1: 4, 2: 9}[record]
        reconstructed = np.zeros(old.N[record], dtype=bool)
        for event in selected.itertuples(index=False):
            assert 8 <= event.start_index < event.end_exclusive <= old.N[record]
            assert not reconstructed[event.start_index:event.end_exclusive].any()
            reconstructed[event.start_index:event.end_exclusive] = True
        assert np.array_equal(reconstructed, labels)
        labels_audit.append(dict(record=record, path=str(path.relative_to(ROOT)), sha256=cf.sha(path),
                                 event_intervals_exactly_reconstruct_labels=True))
        for cell in CELLS:
            mask, context = cell.split('-')
            residual = np.load(OUT / f'{cell}_test{record}_residuals.npy')
            for form, contribution in old.energies(residual).items():
                scores = np.load(OUT / f'{cell}-{form}_test{record}_scores.npy')
                assert np.array_equal(contribution.mean(1), scores)
                threshold = thresholds[cell][form]; alarm = scores > threshold
                precision, recall, f1, _ = precision_recall_fscore_support(
                    labels[8:], alarm[8:], average='binary', zero_division=0)
                per_event = [old.describe_event(event, alarm, contribution, targets, cell, form)
                             for event in selected.itertuples(index=False)]
                events.extend(per_event)
                negatives = ~labels[8:]; false_alarm = alarm[8:] & negatives
                episodes = int(np.diff(np.r_[False, false_alarm].astype(int)).clip(0).sum())
                metrics.append(dict(model=f'{cell}-{form}', cell=cell, mask=mask, context=context,
                    seed=2021, scoring=form, record=record, points=old.N[record]-8, warmup_excluded=8,
                    positives=int(labels[8:].sum()), ap=float(average_precision_score(labels[8:], scores[8:])),
                    roc_auc=float(roc_auc_score(labels[8:], scores[8:])), precision=float(precision),
                    recall=float(recall), f1=float(f1), normal_fpr=float(alarm[8:][negatives].mean()),
                    false_alarm_episodes=episodes, normal_hours=int(negatives.sum())/3600,
                    false_alarm_episodes_per_normal_hour=episodes/(int(negatives.sum())/3600),
                    threshold_unchanged=threshold, events=len(per_event), events_hit=sum(row['hit'] for row in per_event),
                    event_recall=float(np.mean([row['hit'] for row in per_event])),
                    event_macro_coverage=float(np.mean([row['coverage'] for row in per_event])),
                    event_median_coverage=float(np.median([row['coverage'] for row in per_event]))))
    metrics, events = pd.DataFrame(metrics), pd.DataFrame(events)
    assert len(metrics) == 18 and len(events) == 468
    metrics.to_csv(OUT / 'metrics.csv', index=False)
    events.to_csv(OUT / 'events_and_localization.csv', index=False)
    events['role'] = 'main'
    all13, by_record = summary.aggregate_localization(events)
    assert len(all13) == 9 and len(by_record) == 18
    all13.to_csv(OUT / 'localization_all13.csv', index=False)
    by_record.to_csv(OUT / 'localization_by_record.csv', index=False)
    cf.write_json(OUT / 'label_audit.json', dict(records=labels_audit, events=52,
        partial_direct_eligible_events=13, fully_covered_root_cause_events=0,
        labels_loaded_after_all_predictions=True, eligibility_sha256=cf.sha(old.ELIGIBILITY)))
    return metrics


def main():
    mc.configure_shared_trainer()
    old.OUT = OUT  # Reuse exact timestamp/base29/extra-scaler input checks unchanged.
    OUT.mkdir(parents=True, exist_ok=False)
    start, phase = time.perf_counter(), 'freeze_inputs'
    cf.write_json(OUT / 'status.json', dict(status='RUNNING', host=os.uname().nodename, started_utc=utc_now()))
    try:
        torch.set_num_threads(4)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        assert torch.cuda.is_available() and 'A40' in torch.cuda.get_device_name(0)
        torch.cuda.reset_peak_memory_stats()
        config, thresholds, manifests, frozen, attack_manifest = freeze_inputs()
        phase = 'paired_attack_inputs'
        attack_inputs, input_hashes = old.paired_attack_inputs(attack_manifest)
        phase = 'normal_replay_and_all_predictions'
        prediction_hashes = predict(config, attack_inputs, frozen, manifests)
        phase = 'labels_and_metrics'
        metrics = evaluate_saved(thresholds, prediction_hashes, input_hashes)
        verify_unchanged(frozen)
        cf.write_json(OUT / 'manifest.json', dict(completed_utc=utc_now(), elapsed_seconds=time.perf_counter()-start,
            cells=CELLS, seed=2021, score_forms=FORMS, candidate_count=9, prediction_files=24,
            gpu=torch.cuda.get_device_name(0), torch_version=torch.__version__, python_version=sys.version,
            numpy_version=np.__version__, pandas_version=pd.__version__,
            peak_gpu_allocated_bytes=torch.cuda.max_memory_allocated(), training_updates=0,
            threshold_updates=0, train4_used=False, all_predictions_saved_before_labels=True,
            source_freeze_sha256=cf.sha(OUT / 'source_freeze.json'),
            source_inventory_sha256=cf.sha(OUT / 'source_inventory.json'),
            attack_inputs_manifest_sha256=cf.sha(OUT / 'attack_inputs/manifest.json'),
            best_epochs={cell: manifests[cell]['best_epoch'] for cell in CELLS},
            selection='None: all three cells and all time/frequency/joint forms.',
            evaluation_role='Exploratory on already-observed prefixes; no fresh attack holdout.',
            uncertainty='One matched training seed; no significance or cross-seed interaction claim.',
            localization_scope='All13 partially direct-target-covered events, including misses; no causal root truth.',
            latency_scope='Offline future-containing windows; first-hit row offset is not causal latency.'))
        cf.write_json(OUT / 'status.json', dict(status='COMPLETED', completed_utc=utc_now()))
        print(metrics[['cell', 'scoring', 'record', 'ap', 'normal_fpr', 'events_hit', 'event_macro_coverage']].to_string(index=False))
    except Exception:
        cf.write_json(OUT / 'status.json', dict(status='FAILED', phase=phase,
            failed_utc=utc_now(), traceback=traceback.format_exc()))
        raise


if __name__ == '__main__':
    main()
