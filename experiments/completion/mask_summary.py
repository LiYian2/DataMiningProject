"""Small-table summary of six matched mask/input cells and two copy controls.

This script reads saved CSV/JSON only: no model, raw data, residual array, or
train4 is loaded. Reference seeds other than 2021 are deliberately excluded.
"""
import argparse
from datetime import datetime, timezone
import hashlib
from itertools import combinations
import json
from pathlib import Path
import shutil
import traceback

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
MASKS = ('frequency', 'shared', 'independent')
FORMS = ('time', 'frequency', 'joint')
MAIN = tuple(f'{mask}-{context}' for mask in MASKS for context in ('zero', 'real'))
AUXILIARY = ('frequency-copy', 'shared-copy')
CELLS = MAIN + AUXILIARY
PERIODS = ('validation1', 'validation2', 'calibration1', 'calibration2', 'train3')
N = {1: 53248, 2: 229376}
LOCALIZATION_FIELDS = tuple(f'{stem}{k}' for k in (1, 3, 5)
                            for stem in ('hit', 'recall', 'joint', 'joint_recall'))
PROBE_FIELDS = ('coverage', 'preexisting_alarm_coverage', 'new_alarm_coverage',
                'hit', 'target_hit1', 'target_hit3', 'joint_hit1', 'joint_hit3')
DETECTION_FIELDS = ('ap', 'roc_auc', 'precision', 'recall', 'f1', 'normal_fpr',
                    'false_alarm_episodes_per_normal_hour', 'event_recall',
                    'event_macro_coverage', 'event_median_coverage')


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + '\n')


def training_folder(root, cell):
    if cell == 'frequency-zero':
        return root / 'results/evidence_paths/reference-2021-v1'
    if cell in ('shared-zero', 'independent-zero', 'independent-real'):
        return root / 'results/completion/mask-v1' / cell
    return root / f'results/evidence_paths/factorial-{cell}-2021-v1'


def attack_folder(root, cell):
    if cell == 'frequency-zero':
        return root / 'results/evidence_paths/reference-attacks-v1'
    if cell in ('shared-zero', 'independent-zero', 'independent-real'):
        return root / 'results/completion/mask-attacks-v1'
    return root / 'results/evidence_paths/factorial-attacks-v1'


def boolean(values, nullable=False):
    """Avoid treating the CSV string 'False' as truthy or blank as a miss."""
    mapping = {True: True, False: False, 'True': True, 'False': False,
               'true': True, 'false': False, '1': True, '0': False}
    clean = values.replace('', pd.NA)
    parsed = clean.map(mapping)
    assert not (clean.notna() & parsed.isna()).any(), f'Unrecognized Boolean values: {values.tolist()}'
    assert nullable or not parsed.isna().any()
    return parsed.astype('boolean') if nullable else parsed.astype(bool)


def canonical(table, cell, select=False):
    table = table.copy()
    if select:
        if cell == 'frequency-zero':
            assert 'seed' in table
            table = table[table.seed.eq(2021)].copy()
        else:
            assert 'cell' in table
            table = table[table.cell.eq(cell)].copy()
    if 'seed' in table:
        assert table.seed.eq(2021).all()
    if 'cell' in table:
        assert table.cell.eq(cell).all()
    for original in ('model', 'mode'):
        if original in table:
            table[f'source_{original}'] = table.pop(original)
    table['cell'] = cell
    table['mask'], table['context'] = cell.split('-')
    table['seed'] = 2021
    table['role'] = 'main' if cell in MAIN else 'copy_auxiliary'
    return table


def unique_grid(table, groups, size):
    assert len(table) == size, (groups, len(table), size)
    assert not table.duplicated(groups).any(), groups


def aggregate_localization(events):
    """All 13 eligible events, including missed events, define each denominator."""
    direct = events[events.direct_eligible].copy()
    for field in LOCALIZATION_FIELDS:
        direct[field] = pd.to_numeric(direct[field], errors='raise').astype(float)
        assert direct[field].between(0, 1).all()
    groups = ['cell', 'mask', 'context', 'seed', 'role', 'scoring']
    aggregation = {'eligible_events': ('attack_id', 'size'), 'events_hit': ('hit', 'sum')}
    aggregation.update({field: (field, 'mean') for field in LOCALIZATION_FIELDS})
    all13 = direct.groupby(groups, as_index=False).agg(**aggregation)
    by_record = direct.groupby(groups + ['record'], as_index=False).agg(**aggregation)
    assert all13.eligible_events.eq(13).all()
    assert by_record.eligible_events.eq(by_record.record.map({1: 4, 2: 9})).all()
    return all13, by_record


def validate_events(events, targets):
    assert set(events.scoring) == set(FORMS)
    for field in ('hit', 'direct_eligible'):
        events[field] = boolean(events[field])
    for field in LOCALIZATION_FIELDS:
        if field.startswith(('hit', 'joint')) and not field.startswith('joint_recall'):
            events[field] = boolean(events[field], nullable=True).astype('Float64')
        else:
            events[field] = pd.to_numeric(events[field].replace('', pd.NA), errors='raise')
    unique_grid(events, ['cell', 'scoring', 'record', 'attack_id'], len(CELLS) * 3 * 52)
    expected_metadata = None
    for (cell, form), group in events.groupby(['cell', 'scoring']):
        assert len(group) == 52 and int(group.direct_eligible.sum()) == 13
        for record, block in group.groupby('record'):
            assert len(block) == {1: 14, 2: 38}[record]
            assert int(block.direct_eligible.sum()) == {1: 4, 2: 9}[record]
        columns = ['record', 'attack_id', 'start', 'end_exclusive', 'duration', 'direct_eligible', 'truth']
        metadata = group[columns].sort_values(['record', 'attack_id']).reset_index(drop=True)
        if expected_metadata is None:
            expected_metadata = metadata
        else:
            pd.testing.assert_frame_equal(metadata, expected_metadata)
        assert group.coverage.between(0, 1).all()
        assert (group.hit == group.coverage.gt(0)).all()
        for event in group.itertuples(index=False):
            assert 8 <= event.start < event.end_exclusive <= N[event.record]
            assert event.duration == event.end_exclusive - event.start
            ranking = event.ranked_channels.split(';')
            assert len(ranking) == 15 and set(ranking) == set(targets)
            if not event.direct_eligible:
                assert all(pd.isna(getattr(event, field)) for field in LOCALIZATION_FIELDS)
                continue
            truth = set(event.truth.split(';'))
            assert truth and truth <= set(targets)
            for k in (1, 3, 5):
                found = len(set(ranking[:k]) & truth)
                expected = (found > 0, found / len(truth), event.hit and found > 0,
                            found / len(truth) if event.hit else 0.0)
                actual = [getattr(event, f'{stem}{k}') for stem in ('hit', 'recall', 'joint', 'joint_recall')]
                np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-14)
    return events


def contrast_rows(table, groups, fields, domain):
    """Return raw signed real-control effects and all three pairwise interactions."""
    main_rows, copy_rows = [], []
    grouped = table.groupby(groups, sort=True, dropna=False) if groups else [((), table)]
    for key, group in grouped:
        key = key if isinstance(key, tuple) else (key,)
        assert len(group) == 8 and set(group.cell) == set(CELLS), (domain, key)
        values = group.set_index('cell')
        for metric in fields:
            direction = ('lower' if metric in ('mse', 'normal_fpr', 'alarm_episodes_per_hour',
                         'false_alarm_episodes_per_normal_hour', 'preexisting_alarm_coverage')
                         else 'descriptive' if metric in ('threshold', 'mean_score') else 'higher')
            base = dict(domain=domain, **dict(zip(groups, key)), metric=metric, preferred_direction=direction)
            for control, masks, output in (('zero', MASKS, main_rows),
                                            ('copy', ('frequency', 'shared'), copy_rows)):
                effect = {}
                for mask in masks:
                    real, other = float(values.loc[f'{mask}-real', metric]), float(values.loc[f'{mask}-{control}', metric])
                    assert np.isfinite([real, other]).all(), (domain, metric, mask)
                    effect[mask] = (real, other, real - other)
                    output.append(dict(base, contrast=f'real_minus_{control}', mask_a=mask, mask_b='',
                        real_a=real, control_a=other, effect_a=real-other, value=real-other))
                for left, right in combinations(masks, 2):
                    a, b = effect[left], effect[right]
                    output.append(dict(base, contrast=f'interaction_real_minus_{control}', mask_a=left,
                        mask_b=right, real_a=a[0], control_a=a[1], effect_a=a[2],
                        real_b=b[0], control_b=b[1], effect_b=b[2], value=a[2]-b[2]))
    return main_rows, copy_rows


class SmallFiles:
    def __init__(self, root):
        self.root, self.hashes = root, {}

    def record(self, path):
        assert path.suffix in ('.csv', '.json'), path
        relative = str(path.relative_to(self.root))
        digest = sha(path)
        if relative in self.hashes:
            assert self.hashes[relative] == digest
        self.hashes[relative] = digest

    def json(self, path):
        self.record(path)
        return json.loads(path.read_text())

    def csv(self, path):
        self.record(path)
        return pd.read_csv(path, keep_default_na=False)


def summarize(root, out):
    files = SmallFiles(root)
    normals, channels, probes, metrics, events, assets, histories = [], [], [], [], [], [], []
    saved_local, saved_record = [], []
    configs, initial, thresholds, target_set, probe_keys = [], [], {}, None, None
    preflight = files.json(root / 'results/completion/mask-v1/preflight/checks.json')
    assert {row['cell'] for row in preflight} == set(MAIN)
    copy_preflight = files.json(root / 'results/evidence_paths/factorial-preflight-v1/checks.json')
    gradient_counts = {row['cell']: row['parameters_with_gradient'] for row in
                       preflight + [row for row in copy_preflight if row['cell'] in AUXILIARY]}
    assert set(gradient_counts) == set(CELLS)
    for cell in CELLS:
        folder = training_folder(root, cell)
        assert files.json(folder / 'status.json')['status'] == 'COMPLETED'
        manifest = files.json(folder / 'manifest.json')
        assert manifest['seed'] == 2021 and manifest['updates'] == 1152
        assert manifest['parameters'] == 386726720 and manifest['evaluation_rng_base'] == 2021
        assert manifest['attack_data_used'] is False and manifest['train4_used'] is False
        assert 'A40' in manifest['gpu']
        configs.append(files.json(folder / 'backbone_config.json'))
        initial.append(manifest['initial_state_sha256'])
        history = canonical(pd.DataFrame(files.json(folder / 'training.json')), cell)
        assert list(history.epoch) == list(range(1, 13))
        assert list(history.updates) == [96 * epoch for epoch in range(1, 13)]
        selected = history.loc[history.validation_mse.idxmin()]
        assert int(selected.epoch) == manifest['best_epoch']
        np.testing.assert_allclose(selected.validation_mse, manifest['best_validation_mse'], rtol=0, atol=1e-14)
        histories.append(history)
        limits = files.json(folder / 'thresholds.json')
        assert set(limits) == set(FORMS)
        thresholds[cell] = limits
        normal = canonical(files.csv(folder / 'normal_scores.csv'), cell)
        channel = canonical(files.csv(folder / 'channel_mse.csv'), cell)
        probe = canonical(files.csv(folder / 'partial_shift_cases.csv'), cell)
        unique_grid(normal, ['period', 'scoring'], 15)
        unique_grid(channel, ['period', 'target'], 75)
        unique_grid(probe, ['window', 'target', 'sign'], 240)
        assert set(normal.period) == set(channel.period) == set(PERIODS)
        assert set(normal.scoring) == set(FORMS)
        assert channel.groupby('period').size().eq(15).all()
        if target_set is None:
            target_set = set(channel.target)
            probe_keys = probe[['window', 'target', 'sign']].sort_values(['window', 'target', 'sign']).reset_index(drop=True)
        assert len(target_set) == 15 and set(channel.target) == set(probe.target) == target_set
        pd.testing.assert_frame_equal(probe[['window', 'target', 'sign']].sort_values(
            ['window', 'target', 'sign']).reset_index(drop=True), probe_keys)
        assert probe.window.nunique() == 8 and set(probe.sign) == {-1, 1}
        for field in PROBE_FIELDS[3:]:
            probe[field] = boolean(probe[field])
        for field in PROBE_FIELDS[:3]:
            assert probe[field].between(0, 1).all()
        assert (probe.new_alarm_coverage <= probe.coverage).all()
        assert probe.hit.eq(probe.coverage.gt(0)).all()
        assert probe.joint_hit1.eq(probe.hit & probe.target_hit1).all()
        assert probe.joint_hit3.eq(probe.hit & probe.target_hit3).all()
        for row in normal.itertuples(index=False):
            np.testing.assert_allclose(row.threshold, limits[row.scoring], rtol=1e-14, atol=0)
            assert np.isfinite([row.normal_fpr, row.mean_score]).all() and 0 <= row.normal_fpr <= 1
            if row.scoring == 'time':
                np.testing.assert_allclose(row.mean_score, channel[channel.period.eq(row.period)].mse.mean(),
                                           rtol=1e-12, atol=1e-14)
        normals.append(normal); channels.append(channel); probes.append(probe)
        assets.append(dict(cell=cell, role='main' if cell in MAIN else 'copy_auxiliary',
            training_directory=str(folder.relative_to(root)), checkpoint_sha256=manifest['checkpoint_sha256'],
            seed=2021, initial_state_sha256=manifest['initial_state_sha256'], parameters=manifest['parameters'],
            parameters_with_gradient_at_initial_probe=gradient_counts[cell],
            updates=manifest['updates'], best_epoch=manifest['best_epoch'],
            best_validation_mse=manifest['best_validation_mse'], fit_seconds=manifest['fit_seconds'],
            elapsed_seconds=manifest['elapsed_seconds'], peak_gpu_allocated_bytes=manifest['peak_gpu_allocated_bytes'],
            torch_version=manifest['torch_version'], checkpoint_hash_source='Completed training manifest; no weight file read.'))
        attack = attack_folder(root, cell)
        assert files.json(attack / 'status.json')['status'] == 'COMPLETED'
        audit = files.json(attack / 'manifest.json')
        assert audit['training_updates'] == audit['threshold_updates'] == 0 and audit['train4_used'] is False
        assert audit.get('all_predictions_saved_before_labels', audit.get('predictions_saved_before_labels')) is True
        metrics.append(canonical(files.csv(attack / 'metrics.csv'), cell, select=True))
        events.append(canonical(files.csv(attack / 'events_and_localization.csv'), cell, select=True))
        saved_local.append(canonical(files.csv(attack / 'localization_all13.csv'), cell, select=True))
        saved_record.append(canonical(files.csv(attack / 'localization_by_record.csv'), cell, select=True))
    assert len(set(initial)) == 1 and all(config == configs[0] for config in configs)
    assert configs[0]['c_in'] == 50 and configs[0]['num_epochs'] == 12 and configs[0]['batch_size'] == 32
    normal, channel, probe, metric = (pd.concat(parts, ignore_index=True) for parts in (normals, channels, probes, metrics))
    event = validate_events(pd.concat(events, ignore_index=True), target_set)
    unique_grid(metric, ['cell', 'record', 'scoring'], 48)
    # The reference CSV predates event_recall; derive it from its unchanged event counts.
    metric['event_recall'] = metric.events_hit / metric.events
    for row in metric.itertuples(index=False):
        assert row.points == N[row.record] - 8 and row.warmup_excluded == 8
        assert row.events == {1: 14, 2: 38}[row.record]
        block = event[event.cell.eq(row.cell) & event.record.eq(row.record) & event.scoring.eq(row.scoring)]
        assert int(block.hit.sum()) == row.events_hit
        np.testing.assert_allclose([block.coverage.mean(), block.coverage.median()],
            [row.event_macro_coverage, row.event_median_coverage], rtol=0, atol=1e-12)
        np.testing.assert_allclose(row.threshold_unchanged, thresholds[row.cell][row.scoring], rtol=1e-14, atol=0)
    assert metric.groupby('record').positives.nunique().eq(1).all()
    assert normal.groupby(['period', 'scoring']).points.nunique().eq(1).all()
    local, by_record = aggregate_localization(event)
    for computed, saved, keys in ((local, pd.concat(saved_local), ['cell', 'scoring']),
                                  (by_record, pd.concat(saved_record), ['cell', 'scoring', 'record'])):
        fields = ['eligible_events', 'events_hit', *LOCALIZATION_FIELDS]
        assert len(computed) == len(saved)
        a, b = (table.set_index(keys).sort_index()[fields].astype(float) for table in (computed, saved))
        assert a.index.equals(b.index)
        np.testing.assert_allclose(a, b, rtol=0, atol=1e-12)
    normal_mse = channel.groupby(['cell', 'mask', 'context', 'seed', 'role', 'period'], as_index=False).agg(
        targets=('target', 'size'), mse=('mse', 'mean'))
    assert normal_mse.targets.eq(15).all()
    tables = {'normal_scores.csv': normal, 'channel_mse.csv': channel, 'normal_mse.csv': normal_mse,
              'partial_shift_cases.csv': probe, 'metrics.csv': metric, 'events_and_localization.csv': event,
              'localization_all13.csv': local, 'localization_by_record.csv': by_record,
              'training_assets.csv': pd.DataFrame(assets),
              'training_history.csv': pd.concat(histories, ignore_index=True)}
    comparisons = [('normal_mse', normal_mse, ['period'], ['mse']),
                   ('normal_channel_mse', channel, ['period', 'target'], ['mse']),
                   ('normal_scores', normal, ['period', 'scoring'],
                    ['normal_fpr', 'mean_score', 'alarm_episodes_per_hour', 'threshold']),
                   ('attack_detection', metric, ['record', 'scoring'], DETECTION_FIELDS),
                   ('attack_event_detection', event, ['record', 'scoring', 'attack_id'], ['hit', 'coverage']),
                   ('localization_all13', local, ['scoring'], LOCALIZATION_FIELDS),
                   ('localization_by_record', by_record, ['record', 'scoring'], LOCALIZATION_FIELDS),
                   ('localization_each_eligible_event', event[event.direct_eligible],
                    ['record', 'scoring', 'attack_id'], LOCALIZATION_FIELDS)]
    groups = ['cell', 'mask', 'context', 'seed', 'role']
    for suffix, strata, expected in (('all240', [], 240), ('by_target', ['target'], 16),
                                     ('by_background', ['window'], 30), ('by_sign', ['sign'], 120)):
        aggregation = {'cases': ('hit', 'size'), **{field: (field, 'mean') for field in PROBE_FIELDS}}
        summary = probe.groupby(groups + strata, as_index=False).agg(**aggregation)
        assert summary.cases.eq(expected).all()
        tables[f'partial_shift_{suffix}.csv'] = summary
        comparisons.append((f'partial_shift_{suffix}', summary, strata, PROBE_FIELDS))
    main_rows, copy_rows = [], []
    for domain, table, groups, fields in comparisons:
        primary, auxiliary = contrast_rows(table, groups, fields, domain)
        main_rows.extend(primary); copy_rows.extend(auxiliary)
    tables['contrasts_main.csv'] = pd.DataFrame(main_rows)
    tables['contrasts_copy_auxiliary.csv'] = pd.DataFrame(copy_rows)
    for filename, table in tables.items():
        table.to_csv(out / filename, index=False)
    # Copy only the summary's small source files. No historic source or result is changed.
    (out / 'source').mkdir()
    for path in (HERE / 'mask_summary.py', HERE / 'MASK_EVALUATION.md'):
        shutil.copyfile(path, out / 'source' / path.name)
    for relative, expected in files.hashes.items():
        assert sha(root / relative) == expected
    manifest = dict(completed_utc=datetime.now(timezone.utc).isoformat(), cells=CELLS,
        main_cells=MAIN, auxiliary_cells=AUXILIARY, training_seed=2021, score_forms=FORMS,
        source_sha256={path.name: sha(path) for path in (HERE / 'mask_summary.py', HERE / 'MASK_EVALUATION.md')},
        input_sha256=files.hashes, output_sha256={name: sha(out / name) for name in tables},
        rows={name: len(table) for name, table in tables.items()},
        events_per_cell_per_score=52, partial_eligible_events_per_cell_per_score=13,
        synthetic_cases_per_cell=240, synthetic_backgrounds=8, synthetic_targets=15, synthetic_signs=2,
        train4_used=False, training_updates=0, threshold_updates=0, model_weights_loaded=False,
        input_scope='Saved CSV/JSON only. Reference seed2021; no seed or scoring-form selection.',
        comparison='Raw signed real-minus-zero within each mask; all three ordered-by-protocol mask-pair differences.',
        copy_scope='Real-minus-copy and frequency-minus-shared copy interaction kept in a separate auxiliary table.',
        missing_fields='Reference channel_mse lacks bias and residual_variance; preserved as missing, never inferred.',
        parameter_scope='Initial-probe gradient-bearing parameter count is recorded, not a measure of effective statistical capacity.',
        uncertainty='One matched training seed; reference three-seed spread is not interaction uncertainty.',
        interpretation='Strict diagonal attention blocks cross-channel inference, but shared weights and all-channel DC loss remain.',
        attack_scope='Already-observed prefixes; no fresh holdout, root-cause truth, or online latency claim.')
    write_json(out / 'manifest.json', manifest)
    return manifest


def self_check():
    fixture = pd.DataFrame([dict(cell=cell, metric_value=value) for cell, value in zip(CELLS, (1, 4, 2, 7, 3, 9, 2, 4))])
    primary, auxiliary = contrast_rows(fixture, [], ['metric_value'], 'fixture')
    effects = {(row['contrast'], row['mask_a'], row['mask_b']): row['value'] for row in primary}
    assert effects['real_minus_zero', 'frequency', ''] == 3
    assert effects['interaction_real_minus_zero', 'frequency', 'shared'] == -2
    assert effects['interaction_real_minus_zero', 'shared', 'independent'] == -1
    assert len(primary) == 6 and len(auxiliary) == 3
    assert boolean(pd.Series(['False', 'True'])).tolist() == [False, True]
    rows = []
    for i in range(13):
        row = dict(cell='frequency-zero', mask='frequency', context='zero', seed=2021,
                   role='main', scoring='time', record=1 if i < 4 else 2,
                   attack_id=str(i), hit=i == 0, direct_eligible=True)
        row.update({field: float(i == 0) if field.startswith('joint') else 1.0 for field in LOCALIZATION_FIELDS})
        rows.append(row)
    aggregate, _ = aggregate_localization(pd.DataFrame(rows))
    assert aggregate.iloc[0].eligible_events == 13 and aggregate.iloc[0].joint1 == 1 / 13
    assert aggregate.iloc[0].hit1 == 1.0
    print('PASS: signed contrasts, strict Boolean parsing, and the full 13-event denominator.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=ROOT, help='Project root containing results/.')
    parser.add_argument('--out', type=Path)
    parser.add_argument('--self-check', action='store_true')
    args = parser.parse_args()
    if args.self_check:
        self_check(); return
    root = args.root.resolve()
    out = args.out.resolve() if args.out else root / 'results/completion/mask-summary-v1'
    out.mkdir(parents=True, exist_ok=False)
    write_json(out / 'status.json', {'status': 'RUNNING'})
    try:
        manifest = summarize(root, out)
        write_json(out / 'status.json', {'status': 'COMPLETED', 'completed_utc': manifest['completed_utc']})
        print(json.dumps(manifest['rows'], indent=2))
    except Exception:
        write_json(out / 'status.json', {'status': 'FAILED', 'traceback': traceback.format_exc()})
        raise


if __name__ == '__main__':
    main()
