"""Summarize the frozen soft-loop screen from small CSV/JSON files only.

No model, raw record, residual array, attack label or train4 is loaded. Only
physical-main/TIME can pass the gate; every completed control remains reported.
"""
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shutil
import traceback

import numpy as np
import pandas as pd

from loop_prior import density_matching_step

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
CORE = ('reference', 'physical', 'shuffled', 'physical-weak', 'generic1')
PERIODS = ('validation1', 'validation2', 'calibration1', 'calibration2', 'train3')
TRANSFER = ('validation1', 'validation2', 'train3')
FORMS = ('time', 'frequency', 'joint')
PROBE = ('coverage', 'new_alarm_coverage', 'interior_new_coverage',
         'post128_new_coverage', 'hit', 'target_hit1', 'target_hit3', 'joint_hit1')
DENSITY = ('known_expected', 'known_sampled', 'global_expected', 'global_sampled',
           'penalized_expected', 'common_physical_expected')


def sha(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + '\n')


class Inputs:
    def __init__(self, root):
        self.root, self.hashes = root, {}

    def read(self, path):
        assert path.suffix in ('.json', '.csv')
        relative, digest = str(path.relative_to(self.root)), sha(path)
        assert self.hashes.get(relative, digest) == digest
        self.hashes[relative] = digest
        return json.loads(path.read_text()) if path.suffix == '.json' else pd.read_csv(path)


def unique(table, keys, count):
    assert len(table) == count and not table.duplicated(keys).any(), (keys, len(table), count)


def booleans(table, names):
    mapping = {True: True, False: False, 'True': True, 'False': False, 'true': True, 'false': False}
    for name in names:
        value = table[name].map(mapping)
        assert value.notna().all(), f'Invalid Boolean column: {name}'
        table[name] = value.astype(bool)


def density_tables(cell, rows, design, period_bounds):
    table = pd.DataFrame(rows)
    assert set(table.period) == set(PERIODS)
    unique(table, ['period', 'record', 'start'], len(table))
    assert np.isfinite(table[list(DENSITY)]).all().all()
    assert table[list(DENSITY)].ge(0).all().all() and table[list(DENSITY)].le(1).all().all()
    assert table.known_edge_observations.gt(0).all()
    for period, (record, start, end) in period_bounds.items():
        group = table[table.period.eq(period)]
        assert group.record.eq(record).all()
        assert np.array_equal(np.sort(group.start.to_numpy()), np.arange(start, end, 2048))
    assert all(row.known_edge_observations == 342 * len(row.known_by_patch_expected)
               for row in table.itertuples(index=False)), 'Every B1 window must cover the same known342 edges'
    grouped = list(table.groupby('period', sort=False))
    grouped.append(('validation_pooled', table[table.period.isin(('validation1', 'validation2'))]))
    summaries, patches, queries = [], [], []
    for period, group in grouped:
        weight = group.known_edge_observations.to_numpy()
        row = dict(cell=cell, period=period, windows=len(group), known_edge_observations=int(weight.sum()))
        row.update({name: float(np.average(group[name], weights=weight)) for name in DENSITY})
        summaries.append(row)
        for field, destination in (('known_by_patch_expected', patches), ('known_by_query_expected', queries)):
            values = np.array(group[field].tolist(), dtype=float)
            assert np.isfinite(values).all() and ((0 <= values) & (values <= 1)).all()
            average = np.average(values, axis=0, weights=weight)
            np.testing.assert_allclose(average.mean(), row['known_expected'], rtol=0, atol=1e-12)
            if destination is queries:
                assert len(average) == len(design['known_indices']) == 19
            for index, value in enumerate(average):
                item = dict(cell=cell, period=period, index=index, expected_density=float(value))
                if destination is queries:
                    item.update(channel_index=design['known_indices'][index], channel=design['known_names'][index])
                destination.append(item)
    return summaries, patches, queries


def contrasts(table, keys, fields, controls, domain):
    rows = []
    physical = table[table.cell.eq('physical')].set_index(keys)
    for control in controls:
        other = table[table.cell.eq(control)].set_index(keys)
        assert physical.index.sort_values().equals(other.index.sort_values())
        other = other.reindex(physical.index)
        for key, values in physical.iterrows():
            key = key if isinstance(key, tuple) else (key,)
            for field in fields:
                a, b = float(values[field]), float(other.loc[key, field])
                rows.append(dict(domain=domain, **dict(zip(keys, key)), control=control, metric=field,
                                 physical=a, control_value=b, physical_minus_control=a - b))
    return rows


def gate(normal, mse, probe, matching, generic_names):
    checks = []
    def add(name, value, limit, passed, detail):
        checks.append(dict(check=name, value=value, limit=limit, passed=passed, detail=detail))
    add('implementation', True, True, True, 'Completed preflight and exact saved replay checks passed.')
    matched = matching['status'] == 'MATCHED'
    density_pass = True if matched else None if matching['status'] == 'RUN' else False
    control_note = ('Matched within0.005 using normal validation only.' if matched else
                    'Further allowed density matching remains unresolved.' if matching['status'] == 'RUN' else
                    matching.get('reason', 'Three-fit budget exhausted without a density match.'))
    add('density_control', matching['status'], 'MATCHED', density_pass,
        control_note)
    selected = generic_names[matching['selected_index']] if matched else None
    for period in TRANSFER:
        fpr = float(normal.loc[('physical', period, 'time'), 'normal_fpr'])
        value, reference = float(mse.loc[('physical', period), 'mse']), float(mse.loc[('reference', period), 'mse'])
        add(f'{period}_fpr', fpr, .02, bool(fpr <= .02), 'TIME normal false-positive fraction.')
        add(f'{period}_mse', value, 1.05 * reference, bool(value <= 1.05 * reference), 'Target15 mean MSE; reference-relative limit.')
    for length in (128, 512):
        primary = probe.loc[('physical', 'time', length)]
        # These coverages are counts: compare the exact 5pp boundary using integers.
        denominator = int(primary['cases']) * (length - 64)
        positives = round(float(primary['interior_new_coverage']) * denominator)
        for label, control in (('reference', 'reference'), ('shuffled', 'shuffled'), ('matched_generic', selected)):
            count_difference = None
            if control:
                other = probe.loc[(control, 'time', length)]
                assert int(other['cases']) == int(primary['cases'])
                count_difference = positives - round(float(other['interior_new_coverage']) * denominator)
            delta = count_difference / denominator if count_difference is not None else None
            add(f'step{length}_interior_vs_{label}', delta, .05,
                bool(20 * count_difference >= denominator) if count_difference is not None else None,
                f'Physical minus {control or "unavailable matched generic"}; trim32 at both ends.')
        post_denominator = int(primary['cases']) * 128
        post_count = round(float(primary['post128_new_coverage']) * post_denominator)
        add(f'step{length}_post128', post_count / post_denominator, .05,
            bool(20 * post_count <= post_denominator), 'Mean new alarms in128 points after injection.')
    failed = [row['check'] for row in checks if row['passed'] is False]
    pending = [row['check'] for row in checks if row['passed'] is None]
    decision = 'STOP' if failed else 'INCOMPLETE_DENSITY_MATCHING' if pending else 'ELIGIBLE_FOR_SEPARATE_CONFIRMATION'
    return dict(candidate='physical', scoring='time', decision=decision, checks=checks,
                failed=failed, unassessed=pending, matched_generic=selected,
                density_control_status=matching['status'], density_control_note=control_note,
                weak_arm_can_replace_primary=False, training_seed=2021, train4_used=False)


def markdown(table):
    def value(item):
        if pd.isna(item):
            return '—'
        return f'{item:.6g}' if isinstance(item, (float, np.floating)) else str(item).replace('|', '/')
    lines = ['| ' + ' | '.join(map(str, table.columns)) + ' |', '| ' + ' | '.join(['---'] * len(table.columns)) + ' |']
    lines.extend('| ' + ' | '.join(value(x) for x in row) + ' |' for row in table.itertuples(index=False, name=None))
    return '\n'.join(lines)


def summarize(root, out):
    files, base = Inputs(root), root / 'results/completion/loop-v1'
    frozen = files.read(root / 'experiments/completion/LOOP_FREEZE.json')
    for name in ('loop_summary.py', 'loop_train.py', 'loop_prior.py', 'LOOP_PROTOCOL.md'):
        relative = f'experiments/completion/{name}'
        assert sha(root / relative) == frozen['source'][relative]
        assert sha(HERE / name) == frozen['source'][relative], 'Run the frozen helper/protocol.'
    assert files.read(base / 'preflight/status.json')['status'] == 'COMPLETED'
    preflight = files.read(base / 'preflight/manifest.json')
    assert all(preflight[name] is True for name in ('no_optimizer_updates', 'observer_outputs_exact', 'observer_rng_exact', 'anchor_replay_exact'))
    assert preflight['blocked_attention_mass_max'] == 0
    strength = files.read(base / 'preflight/strength.json')
    for name in ('strength.json', 'manifest.json'):
        relative = f'results/completion/loop-v1/preflight/{name}'
        assert sha(root / relative) == frozen['evidence'][relative], 'Changed numerical preflight evidence'
    cache_path = root / 'results/evidence_paths/factorial-normal-data-v1/manifest.json'
    cache = files.read(cache_path)
    assert sha(cache_path) == preflight['cache_manifest_sha256']
    bounds = {f'{role}{record}': (record, *cache['splits'][role])
              for role in ('validation', 'calibration') for record in (1, 2)}
    train3_rows = next(row['rows'] for row in cache['records'] if row['record'] == 3)
    bounds['train3'] = (3, 0, train3_rows // 2048 * 2048)
    anchor_path = root / 'results/evidence_paths/reference-2021-v1/manifest.json'
    anchor = files.read(anchor_path)
    assert sha(anchor_path) == preflight['anchor_manifest_sha256']
    assert anchor['checkpoint_sha256'] == preflight['anchor_checkpoint_sha256']
    cells = CORE + tuple(name for name in ('generic2', 'generic3') if (base / name).exists())
    assert 'generic3' not in cells or 'generic2' in cells
    normals, channels, probes, densities, patches, queries, assets, training = [], [], [], [], [], [], [], []
    configs, matching_after, expected_keys, design = {}, {}, None, None
    for cell in cells:
        folder = base / cell
        status = files.read(folder / 'status.json')
        assert status['status'] == 'COMPLETED', f'Incomplete/failed fit is not a scientific negative: {cell}'
        manifest = files.read(folder / 'manifest.json')
        assert manifest['attack_data_used'] is False and manifest['train4_used'] is False
        assert files.read(folder / 'replay.json')['validation1_exact'] is True
        current_design = files.read(folder / 'prior_design.json')
        design = current_design if design is None else design
        assert current_design == design and design['density_denominator'] == 342
        assert design['penalty_edges'] == {'physical': 260, 'shuffled': 260, 'generic': 342}
        if cell == 'reference':
            assert manifest['no_training'] and manifest['exact_validation1_anchor_replay']
            assert manifest['anchor_manifest_sha256'] == sha(anchor_path)
            configs[cell] = {'lambda': 0.0}
        else:
            assert manifest['seed'] == 2021 and manifest['updates'] == 1152 and manifest['parameters'] == 386726720
            assert manifest['initial_state_sha256'] == preflight['initial_state_sha256'] and 'A40' in manifest['gpu']
            configs[cell] = files.read(folder / 'cell_config.json')
            config = configs[cell]
            variant = 'generic' if cell.startswith('generic') else cell.removesuffix('-weak')
            assert config['cell'] == cell and config['variant'] == manifest['variant'] == variant
            assert config['seed'] == 2021 and config['updates'] == 1152 and config['train4_used'] is False
            assert config['lambda'] == manifest['strength']
            history = pd.DataFrame(files.read(folder / 'training.json'))
            assert history.epoch.tolist() == list(range(1, 13)) and history.updates.tolist() == list(range(96, 1153, 96))
            assert int(history.loc[history.validation_mse.idxmin(), 'epoch']) == manifest['best_epoch']
            np.testing.assert_allclose(history.training_loss, history.target_loss + .005 * history.contrastive_loss
                                       + configs[cell]['lambda'] * history.prior_loss, rtol=2e-6, atol=1e-8)
            training.append(history.assign(cell=cell))
        expected_strength = strength['lambda_weak'] if cell == 'physical-weak' else strength['lambda_primary']
        if cell in ('physical', 'physical-weak', 'shuffled'):
            assert configs[cell]['lambda'] == expected_strength
        if cell.startswith('generic'):
            matching_after[cell] = files.read(folder / 'matching_after.json')
        limits = files.read(folder / 'thresholds.json')
        normal = files.read(folder / 'normal_scores.csv').assign(cell=cell)
        channel = files.read(folder / 'channel_mse.csv').assign(cell=cell)
        probe = files.read(folder / 'long_probe_cases.csv').assign(cell=cell)
        unique(normal, ['period', 'scoring'], 15); unique(channel, ['period', 'target'], 75)
        unique(probe, ['window', 'target', 'sign', 'length', 'scoring'], 1440)
        assert set(normal.period) == set(channel.period) == set(PERIODS)
        assert set(normal.scoring) == set(probe.scoring) == set(limits) == set(FORMS)
        assert set(channel.target) == set(probe.target) == set(design['base_columns'][:15])
        assert probe.window.nunique() == 8 and set(probe.sign) == {-1, 1} and set(probe.length) == {128, 512}
        metadata = probe[['case', 'window', 'target', 'sign', 'length']].drop_duplicates().sort_values('case').reset_index(drop=True)
        assert metadata.case.tolist() == list(range(480))
        if expected_keys is None:
            expected_keys = metadata
        pd.testing.assert_frame_equal(metadata, expected_keys)
        booleans(probe, PROBE[4:])
        assert probe[list(PROBE)].ge(0).all().all() and probe[list(PROBE)].le(1).all().all()
        assert (probe.new_alarm_coverage <= probe.coverage).all() and probe.hit.eq(probe.coverage.gt(0)).all()
        assert probe.joint_hit1.eq(probe.hit & probe.target_hit1).all()
        assert (probe.target_hit1 <= probe.target_hit3).all()
        for field, width in (('coverage', probe.length), ('new_alarm_coverage', probe.length),
                             ('interior_new_coverage', probe.length - 64), ('post128_new_coverage', 128)):
            counts = probe[field] * width
            np.testing.assert_allclose(counts, np.rint(counts), rtol=0, atol=1e-10)
        assert normal.normal_fpr.between(0, 1).all() and np.isfinite(channel.mse).all() and channel.mse.ge(0).all()
        for row in normal.itertuples(index=False):
            assert row.points == bounds[row.period][2] - bounds[row.period][1]
            np.testing.assert_allclose(row.threshold, limits[row.scoring], rtol=1e-14, atol=0)
            if row.scoring == 'time':
                np.testing.assert_allclose(row.mean_score, channel[channel.period.eq(row.period)].mse.mean(), rtol=1e-12, atol=1e-14)
        normals.append(normal); channels.append(channel); probes.append(probe)
        den, patch, query = density_tables(cell, files.read(folder / 'edge_density_windows.json'), design, bounds)
        saved_density = files.read(folder / 'edge_density.json')['validation_known_expected']
        computed = next(row['known_expected'] for row in den if row['period'] == 'validation_pooled')
        np.testing.assert_allclose(saved_density, computed, rtol=0, atol=1e-12)
        configs[cell]['density'] = saved_density
        densities.extend(den); patches.extend(patch); queries.extend(query)
        assets.append(dict(cell=cell, strength=configs[cell]['lambda'], new_training=cell != 'reference',
            fit_seconds=manifest.get('fit_seconds', 0), elapsed_seconds=status.get('elapsed_seconds'),
            best_epoch=manifest.get('best_epoch', anchor['best_epoch']),
            checkpoint_sha256=manifest.get('checkpoint_sha256', anchor['checkpoint_sha256']),
            selected_state_sha256=manifest['selected_state_sha256']))
    normal, channel, probe = (pd.concat(parts, ignore_index=True) for parts in (normals, channels, probes))
    assert normal.groupby(['period', 'scoring']).points.nunique().eq(1).all()
    mse = channel.groupby(['cell', 'period'], as_index=False).agg(targets=('target', 'size'), mse=('mse', 'mean'))
    assert mse.targets.eq(15).all()
    generic_names = [name for name in cells if name.startswith('generic')]
    history, attempts = [], []
    for cell in generic_names:
        before = density_matching_step(configs['physical']['density'], history, strength['lambda_primary'])
        assert before['status'] == 'RUN' and configs[cell]['lambda'] == before['next_strength']
        assert configs[cell]['matching'] == dict(target_density=configs['physical']['density'], history=history, decision=before)
        history.append(dict(strength=configs[cell]['lambda'], density=configs[cell]['density']))
        decision = density_matching_step(configs['physical']['density'], history, strength['lambda_primary'])
        assert matching_after[cell] == dict(history=history, decision=decision)
        attempts.append(dict(cell=cell, attempt=len(history), strength=history[-1]['strength'],
            known_density=history[-1]['density'], target_density=configs['physical']['density'],
            absolute_gap=abs(history[-1]['density'] - configs['physical']['density']),
            decision_after=decision['status'], reason=decision.get('reason', '')))
    selected = generic_names[decision['selected_index']] if decision['status'] == 'MATCHED' else None
    closest = generic_names[min(range(len(history)), key=lambda i: (abs(history[i]['density'] - configs['physical']['density']), i))]
    for row in attempts:
        row.update(selected_control=row['cell'] == selected, closest_attempt=row['cell'] == closest)
    matching = dict(target_density=configs['physical']['density'], history=history, decision=decision,
                    selected_control=selected, closest_attempt=closest, selection_uses_detection=False)
    tables = {'normal_scores.csv': normal, 'channel_mse.csv': channel, 'normal_mse.csv': mse,
              'long_probe_cases.csv': probe, 'edge_density.csv': pd.DataFrame(densities),
              'density_by_patch.csv': pd.DataFrame(patches), 'density_by_query.csv': pd.DataFrame(queries),
              'generic_attempts.csv': pd.DataFrame(attempts), 'training_assets.csv': pd.DataFrame(assets),
              'training_history.csv': pd.concat(training, ignore_index=True)}
    controls, comparison = [cell for cell in cells if cell != 'physical'], []
    for name, strata, count in (('all', [], 240), ('by_target', ['target'], 16),
                                 ('by_background', ['window'], 30), ('by_sign', ['sign'], 120)):
        keys = ['scoring', 'length'] + strata
        aggregate = probe.groupby(['cell'] + keys, as_index=False).agg(
            cases=('hit', 'size'), **{field: (field, 'mean') for field in PROBE})
        assert aggregate.cases.eq(count).all()
        tables[f'probe_{name}.csv'] = aggregate
        comparison.extend(contrasts(aggregate, keys, PROBE, controls, name))
    tables['probe_contrasts.csv'] = pd.DataFrame(comparison)
    tables['density_contrasts.csv'] = pd.DataFrame(contrasts(tables['edge_density.csv'], ['period'],
        ['known_expected', 'known_sampled', 'common_physical_expected'], controls, 'normal_density'))
    result = gate(normal.set_index(['cell', 'period', 'scoring']).sort_index(), mse.set_index(['cell', 'period']).sort_index(),
                  tables['probe_all.csv'].set_index(['cell', 'scoring', 'length']).sort_index(), decision, generic_names)
    tables['gate_checks.csv'] = pd.DataFrame(result['checks'])
    for name, table in tables.items():
        table.to_csv(out / name, index=False)
    write_json(out / 'gate.json', result); write_json(out / 'generic_matching.json', matching)
    report(out, result, tables, design, cells)
    source_names = ('loop_summary.py', 'loop_prior.py', 'run_loop_family.py', 'loop_family.sbatch',
                    'run.sh', 'LOOP_PROTOCOL.md', 'LOOP_DESIGN.md', 'LOOP_PREFLIGHT.md')
    (out / 'source').mkdir()
    for name in source_names:
        shutil.copyfile(HERE / name, out / 'source' / name)
    for name in ('LOOP_FREEZE.json', 'LOOP_PREFLIGHT_FREEZE.json'):
        path = root / 'experiments/completion' / name
        files.read(path); shutil.copyfile(path, out / 'source' / name)
    for relative, expected in files.hashes.items():
        assert sha(root / relative) == expected, relative
    outputs = list(tables) + ['gate.json', 'generic_matching.json', 'RESULTS.md']
    manifest = dict(completed_utc=datetime.now(timezone.utc).isoformat(), cells=cells,
        candidate='physical', scoring_for_gate='time', training_seed=2021, decision=result['decision'],
        source_sha256={name: sha(HERE / name) for name in source_names}, input_sha256=files.hashes,
        output_sha256={name: sha(out / name) for name in outputs}, rows={name: len(table) for name, table in tables.items()},
        model_weights_loaded=False, residual_arrays_loaded=False, training_updates=0, threshold_updates=0,
        attack_data_used=False, train4_used=False, unique_probes_per_cell=480, probe_forwards_per_cell=720,
        uncertainty='One training seed and eight dependent backgrounds; no significance/equivalence claim.',
        density_scope='Pooled validation known342; not per-frequency/per-query equality.',
        incomplete_control='RUN means remaining matching is unresolved; only observed gate failures justify STOP before it resolves.')
    write_json(out / 'manifest.json', manifest)
    return manifest


def report(out, result, tables, design, cells):
    normal = tables['normal_scores.csv'].query("scoring == 'time' and period in @TRANSFER")
    compact = normal.pivot(index='cell', columns='period', values='normal_fpr').reindex(cells)
    compact.columns = [f'{period} FPR' for period in compact.columns]
    density = tables['edge_density.csv'].query("period == 'validation_pooled'").set_index('cell').reindex(cells)
    time_probes = tables['probe_all.csv'].query("scoring == 'time'")
    failed = pd.DataFrame(result['checks']).query('passed != True')
    lines = ['# CATCH soft-loop normal/probe screen', '', f"Decision: **{result['decision']}**. The sole candidate is physical-main/TIME.",
        f"Matched generic: **{result['matched_generic'] or 'none'}**. Weak-prior and frequency/joint results cannot replace this candidate.", '',
        f"Density control: {result['density_control_note']}", '',
        'Implementation/replay checks passed for every included completed cell. A matching limitation is not evidence that all physical priors fail.', '',
        '## Fixed gate', '', markdown(pd.DataFrame(result['checks'])), '',
        'Any STOP retains the failed conditions below; an unresolved matching controller alone gives INCOMPLETE, not a scientific negative.', '',
        markdown(failed) if len(failed) else 'All frozen conditions passed; this permits consideration of a separately frozen paired confirmation only.', '',
        '## Normal transfer', '', 'TIME false-positive fractions; all five periods and all scores are preserved in normal_scores.csv.', '',
        markdown(compact.reset_index()), '', 'Target15 normal MSE (unweighted across targets):', '', markdown(tables['normal_mse.csv']), '',
        '## Digital probes', '',
        'Eight backgrounds ×15 targets ×two signs ×two lengths give480 unique interventions per cell. These are dependent digital edits, including valve-range violations.',
        'Coverage is unconditional; new coverage removes pre-existing alarms. Interior trims32 points per end; post128 measures alarms after the edited interval.', '',
        markdown(time_probes[['cell', 'length', 'cases', 'coverage', 'interior_new_coverage', 'post128_new_coverage', 'hit', 'joint_hit1']]), '',
        'All three forms, every case, and paired per-target/per-background/per-sign contrasts are retained. Hits do not substitute for internal coverage.', '',
        '## Semantics versus density', '',
        markdown(density[['known_expected', 'known_sampled', 'common_physical_expected', 'global_expected']].reset_index()), '',
        markdown(tables['generic_attempts.csv']), '',
        'The generic choice uses only pooled normal-validation density with absolute tolerance0.005. All tried models remain in every table; an unmatched closest model is not a matched control.',
        'common_physical_expected always uses the same correct260 edges. known_expected uses342 nonself edges among19 documented nodes. Per-patch and per-query tables expose differences hidden by the pooled match.',
        f"The full-role permutation changes{design['shuffled_changed_penalty_entries']} matrix entries and preserves260 penalized edges plus degree multisets; it does not make every edge wrong.", '',
        '## Cost and interpretation', '', markdown(tables['training_assets.csv'][['cell', 'strength', 'new_training', 'fit_seconds', 'elapsed_seconds', 'best_epoch']]), '',
        'The reused evaluator executes240 historical step128 forwards plus480 extended forwards per selected model, totaling720 forwards for480 unique cases.',
        'This is one seed and one fixed wrong map, with no significance or equivalence claim. The prior preserves CATCH own-content/RevIN and cannot resolve its whole-window translation invariance.',
        'The contribution under test is the usefulness of documented semantics versus wrong knowledge and matched generic sparsity at the CATCH frequency interface. Soft graph priors themselves are prior art (see LOOP_DESIGN.md).',
        'No attack labels or train4 were read. No threshold, score, weak strength or seed was selected from detection results. A passing screen does not establish unseen-attack generalization.', '',
        'Input/output hashes, source copies, the controller decision, and individual gate values accompany this report. The summary reads only saved CSV/JSON and performs no model fitting or inference.', '']
    (out / 'RESULTS.md').write_text('\n'.join(lines))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=ROOT)
    parser.add_argument('--out', type=Path)
    args = parser.parse_args()
    root = args.root.resolve()
    out = args.out.resolve() if args.out else root / 'results/completion/loop-summary-v1'
    out.mkdir(parents=True, exist_ok=False)
    write_json(out / 'status.json', {'status': 'RUNNING'})
    try:
        manifest = summarize(root, out)
        write_json(out / 'status.json', {'status': 'COMPLETED', 'decision': manifest['decision']})
        print(manifest['decision'])
    except Exception:
        write_json(out / 'status.json', {'status': 'FAILED', 'traceback': traceback.format_exc()})
        raise


if __name__ == '__main__':
    main()
