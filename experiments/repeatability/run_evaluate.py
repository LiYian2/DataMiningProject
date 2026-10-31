"""Evaluate both new seed sets once, then describe all three paired estimates."""
import json
import os
import signal
import subprocess
import time
import traceback

import numpy as np
import pandas as pd

from adapter import (ROOT, OUT, FREEZE, NEW_SEEDS, cf, ef, torch, bind, snapshot,
                     cell_folder, verify_pair, verify, sha)
from freeze import OLD_ATTACK, NORMAL
from summaries import aggregate, interaction

DESTINATION = OUT / 'evaluation-v1'


def on_timeout(signum, frame):
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
    raise TimeoutError('Frozen evaluation wall-clock budget reached; preserve partial predictions.')


def freeze_candidates(out, frozen):
    inputs = dict(frozen['input_sha256'])
    initial, orders, records = {}, {}, []
    old_folders = [ROOT / f'results/evidence_paths/factorial-{cell}-2021-v1' for cell in cf.CELLS]
    old_manifests = [json.loads((folder / 'manifest.json').read_text()) for folder in old_folders]
    assert len({row['initial_state_sha256'] for row in old_manifests}) == 1
    initial[2021] = old_manifests[0]['initial_state_sha256']
    orders[2021] = [sha(old_folders[0] / f'epoch{epoch}_order.npy') for epoch in range(1, 13)]
    for folder in old_folders:
        assert [sha(folder / f'epoch{epoch}_order.npy') for epoch in range(1, 13)] == orders[2021]
    config, thresholds = None, {}
    for training_seed in NEW_SEEDS:
        for pair in ('frequency', 'shared'):
            assert json.loads((OUT / f'seed-{training_seed}-{pair}-v1/status.json').read_text())['status'] == 'COMPLETED'
        folders = [cell_folder(training_seed, cell) for cell in cf.CELLS]
        pairing = verify_pair(folders)
        initial[training_seed] = pairing['initial_state_sha256']
        orders[training_seed] = list(pairing['epoch_order_sha256'].values())
        assert pairing['training_windows_sha256'] == sha(old_folders[0] / 'training_windows.npy')
        thresholds[training_seed] = {}
        for cell, folder in zip(cf.CELLS, folders):
            assert json.loads((folder / 'status.json').read_text())['status'] == 'COMPLETED'
            document = json.loads((folder / 'manifest.json').read_text())
            assert document['seed'] == training_seed and document['cell'] == cell
            assert document['parameters'] == 386726720 and document['updates'] == 1152
            assert document['evaluation_rng_base'] == 2021 and document['normal_only'] is True
            assert document['train4_used'] is False and document['attack_data_used'] is False
            checkpoint_digest = sha(folder / 'checkpoint.pt')
            assert document['checkpoint_sha256'] == checkpoint_digest
            assert document['cache_manifest_sha256'] == sha(cf.CACHE / 'manifest.json')
            assert document['base_scaler_sha256'] == sha(cf.DATA / 'scaler.pkl')
            assert document['extra_scaler_sha256'] == sha(cf.CACHE / 'extra_scaler.pkl')
            assert document['torch_version'] == torch.__version__ and 'A40' in document['gpu']
            cf.verify_source_inventory(document['source_sha256'])
            actual_config = json.loads((folder / 'backbone_config.json').read_text())
            config = config or actual_config
            assert actual_config == config
            assert actual_config == json.loads((old_folders[0] / 'backbone_config.json').read_text())
            limits = json.loads((folder / 'thresholds.json').read_text())
            assert set(limits) == set(cf.FORMS) and all(np.isfinite(value) and value >= 0 for value in limits.values())
            thresholds[training_seed][cell] = limits
            files = ('status.json', 'manifest.json', 'backbone_config.json', 'cell_config.json', 'checkpoint.pt',
                'training.json', 'thresholds.json', 'normal_scores.csv', 'channel_mse.csv', 'adapter_ledger.json',
                'training_rng.json', 'training_windows.npy', 'validation1_residuals.npy',
                *[f'validation1_{form}_scores.npy' for form in cf.FORMS],
                *[f'epoch{epoch}_order.npy' for epoch in range(1, 13)])
            for name in files:
                path = folder / name
                inputs[str(path.relative_to(ROOT))] = checkpoint_digest if name == 'checkpoint.pt' else sha(path)
            records.append({'seed': training_seed, 'cell': cell, 'best_epoch': document['best_epoch'],
                            'checkpoint_sha256': document['checkpoint_sha256'], 'updates': document['updates']})
    assert len(set(initial.values())) == 3, 'Different training seed labels did not change initialization.'
    assert len({tuple(value) for value in orders.values()}) == 3, 'Epoch-order schedules did not change across seeds.'
    candidate_freeze = {'input_sha256': inputs, 'source_sha256': frozen['source_sha256'],
        'initial_state_sha256': initial, 'epoch_order_sha256': orders, 'candidates': records,
        'evaluation_rng_base': 2021, 'labels_parsed': False, 'train4_used': False,
        'thresholds': thresholds, 'new_candidate_count': 24, 'training_updates_in_this_job': 0}
    cf.write_json(out / 'candidate_freeze.json', candidate_freeze)
    return config, thresholds, candidate_freeze


def evaluate_one(out, training_seed, config, thresholds, frozen):
    out.mkdir(parents=True, exist_ok=False)
    cf.write_json(out / 'status.json', {'status': 'RUNNING'})
    original_describe = ef.describe_event

    def describe_event(*args, **kwargs):
        row = original_describe(*args, **kwargs)
        assert row['seed'] == 2021
        row['seed'] = training_seed
        return row

    attack_manifest = json.loads((ROOT / OLD_ATTACK / 'attack_inputs/manifest.json').read_text())
    assert attack_manifest['base_scaler_sha256'] == sha(cf.DATA / 'scaler.pkl')
    assert attack_manifest['extra_scaler_sha256'] == sha(cf.CACHE / 'extra_scaler.pkl')
    for relative, expected in attack_manifest['array_sha256'].items():
        assert sha(ROOT / OLD_ATTACK / relative) == expected
    arrays = {record: np.load(ROOT / OLD_ATTACK / f'attack_inputs/test{record}_real.npy', mmap_mode='r')
              for record in (1, 2)}
    for record, values in arrays.items():
        assert values.shape == (ef.N[record], 50) and np.all(values[:, 32:] == 0)
    # The cached arrays were paired and scaled in the frozen 2021 evaluator.
    # ef.predict saves all twelve candidates before ef.evaluate_saved opens labels.
    # Checkpoints are fully hashed before prediction and once again after both
    # seed sets; avoid re-reading all eight large files after each seed as well.
    prediction_guard = {**frozen, 'input_sha256': {
        relative: digest for relative, digest in frozen['input_sha256'].items()
        if not relative.endswith('/checkpoint.pt')}}
    with bind(cf, SEED=2021), bind(ef, OUT=out,
              cell_folder=lambda cell: cell_folder(training_seed, cell), describe_event=describe_event):
        prediction_hashes = ef.predict(config, arrays, prediction_guard)
        metrics = ef.evaluate_saved(thresholds, prediction_hashes, {})
        assert metrics.seed.eq(2021).all()  # Literal historical metadata, not inference randomness.
        metrics['seed'] = training_seed
        metrics.to_csv(out / 'metrics.csv', index=False)
    events = pd.read_csv(out / 'events_and_localization.csv')
    assert events.seed.eq(training_seed).all()
    cf.write_json(out / 'adapter_ledger.json', {
        'temporary_globals': ['context_factorial.SEED', 'evaluate_factorial.OUT',
                              'evaluate_factorial.cell_folder', 'evaluate_factorial.describe_event'],
        'all_globals_restored': True, 'training_seed': training_seed, 'evaluation_rng_base': 2021,
        'metadata_corrections': [{'file': 'metrics.csv', 'field': 'seed', 'legacy_reported': 2021,
                                  'actual_training_seed': training_seed}],
        'array_or_metric_adjustments': False, 'cached_attack_inputs': str(OLD_ATTACK / 'attack_inputs'),
        'labels_loaded_after_all_four_cell_predictions': True,
    })
    cf.write_json(out / 'manifest.json', {'training_seed': training_seed,
        'evaluation_rng_base': 2021, 'training_updates': 0, 'threshold_updates': 0,
        'train4_used': False, 'attack_role': 'Previously observed development records.',
        'localization': 'All 13 partially direct-target-covered events; whole-event ranking; misses retained.',
        'prediction_sha256': prediction_hashes,
        'table_sha256': {path.name: sha(path) for path in out.glob('*.csv')}})
    cf.write_json(out / 'status.json', {'status': 'COMPLETED'})


def summarize(out):
    sources = {2021: ROOT / OLD_ATTACK, **{seed: out / str(seed) for seed in NEW_SEEDS}}
    for folder in sources.values():
        assert json.loads((folder / 'status.json').read_text())['status'] == 'COMPLETED'
    metrics, normal, localization, by_record, contrasts, loc_contrasts, loc_by_record = [], [], [], [], [], [], []
    tables = [('metrics.csv', metrics), ('localization_all13.csv', localization),
              ('localization_by_record.csv', by_record), ('detection_contrasts.csv', contrasts),
              ('localization_contrasts_all13.csv', loc_contrasts),
              ('localization_contrasts_by_record.csv', loc_by_record)]
    for training_seed, folder in sources.items():
        for filename, accumulator in tables:
            table = pd.read_csv(folder / filename)
            if 'seed' in table:
                assert table.seed.eq(training_seed).all()
            table['seed'] = training_seed
            accumulator.append(table)
        for cell in cf.CELLS:
            cell_path = (ROOT / f'results/evidence_paths/factorial-{cell}-2021-v1'
                         if training_seed == 2021 else cell_folder(training_seed, cell))
            table = pd.read_csv(cell_path / 'normal_scores.csv')
            table['seed'] = training_seed
            normal.append(table)
    combined = {
        'metrics': pd.concat(metrics, ignore_index=True), 'normal': pd.concat(normal, ignore_index=True),
        'localization_all13': pd.concat(localization, ignore_index=True),
        'localization_by_record': pd.concat(by_record, ignore_index=True),
        'detection_contrasts': pd.concat(contrasts, ignore_index=True),
        'localization_contrasts_all13': pd.concat(loc_contrasts, ignore_index=True),
        'localization_contrasts_by_record': pd.concat(loc_by_record, ignore_index=True),
    }
    summary = out / 'summary'
    summary.mkdir(exist_ok=False)
    for name, table in combined.items():
        table.to_csv(summary / f'{name}_all_seeds.csv', index=False)
    detection_fields = ['ap', 'roc_auc', 'precision', 'recall', 'f1', 'normal_fpr',
        'false_alarm_episodes_per_normal_hour', 'event_recall', 'event_macro_coverage', 'event_median_coverage']
    aggregate(combined['metrics'], ['cell', 'record', 'scoring'], detection_fields).to_csv(
        summary / 'metrics_seed_summary.csv', index=False)
    aggregate(combined['normal'], ['cell', 'period', 'scoring'],
              ['normal_fpr', 'mean_score', 'alarm_episodes_per_hour']).to_csv(
        summary / 'normal_seed_summary.csv', index=False)
    localization_fields = [f'{prefix}{k}' for k in (1, 3, 5)
                           for prefix in ('hit', 'recall', 'joint', 'joint_recall')]
    assert combined['localization_all13'].eligible_events.eq(13).all()
    for record, expected in ((1, 4), (2, 9)):
        assert combined['localization_by_record'].query('record == @record').eligible_events.eq(expected).all()
    for name, groups in (('localization_all13', ['cell', 'scoring']),
                         ('localization_by_record', ['cell', 'record', 'scoring'])):
        aggregate(combined[name], groups, localization_fields).to_csv(summary / f'{name}_seed_summary.csv', index=False)
    for name, groups in (('detection_contrasts', ['record', 'scoring', 'metric']),
                         ('localization_contrasts_all13', ['scoring', 'metric']),
                         ('localization_contrasts_by_record', ['record', 'scoring', 'metric'])):
        aggregate(combined[name], groups, ['interaction_frequency_minus_shared',
            'frequency_real_minus_copy', 'shared_real_minus_copy']).to_csv(
                summary / f'{name}_seed_summary.csv', index=False)
    # Independent algebra check from the raw AP table, never a selected score.
    primary = []
    for (training_seed, record, scoring), group in combined['metrics'].groupby(['seed', 'record', 'scoring']):
        assert len(group) == 4 and set(group.cell) == set(cf.CELLS)
        actual = interaction(group.set_index('cell').ap.to_dict())
        expected = combined['detection_contrasts'].query(
            'seed == @training_seed and record == @record and scoring == @scoring and metric == "ap"')
        assert len(expected) == 1 and abs(actual - expected.interaction_frequency_minus_shared.iloc[0]) < 1e-12
        primary.append({'seed': training_seed, 'record': record, 'scoring': scoring, 'interaction_ap': actual})
    primary = pd.DataFrame(primary)
    primary.to_csv(summary / 'ap_interactions_each_seed.csv', index=False)
    aggregate(primary, ['record', 'scoring'], ['interaction_ap']).to_csv(summary / 'ap_interactions_summary.csv', index=False)
    primary.query('scoring == "time"').to_csv(summary / 'PRIMARY_TIME_each_seed.csv', index=False)
    aggregate(primary.query('scoring == "time"'), ['record', 'scoring'], ['interaction_ap']).to_csv(
        summary / 'PRIMARY_TIME_summary.csv', index=False)
    cf.write_json(summary / 'manifest.json', {'seeds': [2021, 3021, 4021], 'primary_score': 'time',
        'record_aggregation': 'Separate; no pooling.', 'sd_ddof': 1, 'significance_claim': False,
        'fresh_attack_confirmation': False, 'selection_or_additional_seeds': False,
        'files_sha256': {path.name: sha(path) for path in summary.glob('*.csv')}})


def main():
    signal.signal(signal.SIGTERM, on_timeout)
    DESTINATION.mkdir(parents=True, exist_ok=False)
    begin, phase, active = time.perf_counter(), 'source_and_input_integrity', None
    cf.write_json(DESTINATION / 'status.json', {'status': 'RUNNING', 'job_id': os.environ.get('SLURM_JOB_ID')})
    try:
        frozen = json.loads(FREEZE.read_text())
        verify(frozen)
        snapshot(DESTINATION, frozen)
        cf.check_prospective_freeze()
        ef.check_evaluation_freeze()
        torch.set_num_threads(4)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        assert torch.cuda.is_available() and 'A40' in torch.cuda.get_device_name(0)
        phase = 'all_eight_new_candidate_freeze'
        config, thresholds, candidates = freeze_candidates(DESTINATION, frozen)
        for training_seed in NEW_SEEDS:
            phase = f'predict_and_evaluate_seed_{training_seed}'
            active = DESTINATION / str(training_seed)
            evaluate_one(active, training_seed, config, thresholds[training_seed], candidates)
            active = None
        phase = 'three_seed_descriptive_summary'
        summarize(DESTINATION)
        ef.verify_unchanged(candidates)
        cf.write_json(DESTINATION / 'manifest.json', {'elapsed_seconds': time.perf_counter() - begin,
            'gpu': torch.cuda.get_device_name(0), 'job_id': os.environ.get('SLURM_JOB_ID'),
            'git_head': subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip(),
            'seeds': [2021, 3021, 4021], 'evaluated_new_seed_sets': 2,
            'training_updates': 0, 'threshold_updates': 0, 'train4_used': False,
            'candidate_freeze_sha256': sha(DESTINATION / 'candidate_freeze.json')})
        cf.write_json(DESTINATION / 'status.json', {'status': 'COMPLETED'})
    except Exception:
        failure = {'status': 'FAILED', 'phase': phase, 'traceback': traceback.format_exc(),
                   'elapsed_seconds': time.perf_counter() - begin, 'no_automatic_retry': True}
        cf.write_json(DESTINATION / 'status.json', failure)
        if active is not None and active.is_dir() and not (active / 'manifest.json').exists():
            cf.write_json(active / 'status.json', failure)
        raise


if __name__ == '__main__':
    main()
