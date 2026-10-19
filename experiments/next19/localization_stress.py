"""Prospective development stress of five frozen readouts; the LOO detector is fixed."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import resource
import shutil
import signal
import subprocess
import time
import traceback

os.environ['CUDA_VISIBLE_DEVICES'] = ''
for key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[key] = '4'
import numpy as np
import pandas as pd
import localization_pilot as lp

ROOT = Path(__file__).resolve().parents[2]
PILOT = 'results/next19/localization-pilot-v1'
OUT = 'results/next19/localization-stress-v1'
FREEZE = 'experiments/next19/LOCALIZATION_STRESS_FREEZE.json'
SOURCE = [f'experiments/next19/{name}' for name in
          ('localization_stress.py', 'LOCALIZATION_STRESS_PROTOCOL.md', 'localization_stress.sbatch')]
WIDTH, HISTORY, BUDGET = 2048, 132, 240
SINGLE = ('single_bias', 'flatline', 'dropout')
PHASE_WINDOWS = (1, 9, 17, 25, 34, 42, 50, 59)


def required_paths(root):
    prior = lp.read(root / PILOT / 'manifest.json')
    sources = set(SOURCE) | set(prior['source_sha256'])
    inputs = set(prior['input_sha256']) | {f'{PILOT}/{n}' for n in prior['output_sha256']}
    inputs |= {f'{PILOT}/status.json', f'{PILOT}/manifest.json'}
    return dict(source_sha256=sorted(sources), input_sha256=sorted(inputs))


def verify(root, frozen):
    for kind, names in required_paths(root).items():
        assert set(frozen[kind]) == set(names), kind
        for name in names:
            path = (root / name).resolve()
            assert path.is_relative_to(root) and lp.sha(path) == frozen[kind][name], name
    assert lp.sha(Path(__file__)) == frozen['source_sha256']['experiments/next19/localization_stress.py']


def specifications(old_specs, targets, names):
    old = sorted({int(s['window']) for s in old_specs})
    assert old == [1, 20, 40, 60]
    eligible = [w for w in range(1, 61) if w not in set(old) | set(PHASE_WINDOWS)]
    windows = [eligible[k] for k in np.linspace(0, len(eligible) - 1, 4, dtype=int)]
    assert len(eligible) == 49 and windows == [2, 21, 39, 58]
    rows = []
    def add(w, family, channels, duration, amplitude=None, signs=None):
        rows.append(dict(case_id=len(rows), record=3, window=w, absolute_start=w * WIDTH,
                         family=family, duration=duration, amplitude=amplitude, signs=signs,
                         nominal_support=channels, input_names=[names[j] for j in channels],
                         target=targets[channels[0]] if family in SINGLE else None))
    for w in windows:
        for j in range(15):
            for duration in (128, 512):
                for amplitude in (.5, 1.):
                    for sign in (-1, 1):
                        add(w, 'single_bias', [j], duration, amplitude, [sign])
        for j in range(15):
            add(w, 'flatline', [j], 512)
        for j in range(15):
            add(w, 'dropout', [j], 128)
        for j in range(15):
            for signs in ([1, 1], [1, -1]):
                add(w, 'paired_bias', [j, (j + 1) % 15], 512, 1., signs)
        for j in range(15, 29):
            for sign in (-1, 1):
                add(w, 'context_bias', [j], 512, 1., [sign])
    counts = pd.Series([row['family'] for row in rows]).value_counts().to_dict()
    assert counts == dict(single_bias=480, flatline=60, dropout=60, paired_bias=120, context_bias=112)
    assert [row['case_id'] for row in rows] == list(range(832))
    return rows, dict(old_windows=old, phase_windows=list(PHASE_WINDOWS), eligible_windows=eligible,
                      selected_windows=windows, index_selection='linspace(0,len(eligible)-1,4,dtype=int)',
                      train3_is_development=True, unread_normal_holdout_used=False)


def intervene(clean, spec):
    assert clean.dtype == np.float32 and clean.shape == (WIDTH + HISTORY, 50)
    changed = clean.copy()
    a = HISTORY + (WIDTH - spec['duration']) // 2
    b = a + spec['duration']; columns = spec['nominal_support']
    if spec['family'] in ('single_bias', 'paired_bias', 'context_bias'):
        changed[a:b, columns] += np.asarray(spec['signs'], dtype=np.float32) * np.float32(spec['amplitude'])
    elif spec['family'] == 'flatline':
        changed[a:b, columns[0]] = clean[a - 1, columns[0]]
    elif spec['family'] == 'dropout':
        changed[a:b, columns[0]] = np.float32(0.)
    else:
        raise ValueError(spec['family'])
    untouched = np.ones(50, dtype=bool); untouched[columns] = False
    assert np.array_equal(changed[:, untouched], clean[:, untouched])
    assert np.array_equal(changed[:a], clean[:a]) and np.array_equal(changed[b:], clean[b:])
    assert np.isfinite(changed).all() and np.all(changed[:, 29:] == 0)
    return changed, a, b


def replay_prior(root, real, model, threshold, out, checks):
    """Recompute normal inference; replay old ranks from already saved event means."""
    lr = lp.module(root, 'stress_old_ridge', 'experiments/evidence_paths/path_ridge.py')
    normal, rows = {}, []
    for period, (record, a, b) in lp.PERIODS.items():
        error = np.concatenate([lr.residuals(real[record][s:min(s + 8192, b)], model)
                                for s in range(a, b, 8192)])
        lp.exact(error, np.load(root / lp.LOO / f'{period}_residuals.npy', allow_pickle=False), period+'/residual', out, checks)
        score = np.square(error).mean(1); normal[period] = score
        lp.exact(score, np.load(root / lp.LOO / f'{period}_scores.npy', allow_pickle=False), period+'/score', out, checks)
        rows.append(dict(model=lr.MODEL, period=period, points=len(score), threshold=threshold,
                         mean_score=float(score.mean()), normal_fpr=float((score > threshold).mean())))
    lp.exact(np.asarray(np.quantile(np.r_[normal['calibration1'], normal['calibration2']], .99)),
             np.asarray(threshold), 'frozen_threshold', out, checks)
    lp.exact_table(pd.DataFrame(rows), root / lp.LOO / 'normal.csv', out / 'normal_replay.csv', checks)
    specs = lp.read(root / PILOT / 'case_specs.json')
    targets = lp.read(root / lp.DATA / 'columns.json')['targets']
    with np.load(root / PILOT / 'event_attribution.npz', allow_pickle=False) as z:
        means = z['mean_contributions']; assert list(z['arms']) == list(lp.ARMS)
    with np.load(root / lp.LOO / 'case_curves.npz', allow_pickle=False) as z:
        scores = z['scores']
    assert means.shape == (680, 5, 15)
    ranks = []
    for spec in specs:
        j = spec['channel']
        if j is None:
            continue
        cid = spec['case_id']; hit = bool((scores[cid, :spec['duration']] > threshold).any())
        for ai, arm in enumerate(lp.ARMS):
            order = np.argsort(-means[cid, ai], kind='stable')
            row = dict(spec, arm=arm, detector_hit=hit, support_size=1, support_indices=json.dumps([j]),
                       top1=targets[order[0]], target_rank=int(np.flatnonzero(order == j)[0] + 1))
            for k in (1, 3, 5):
                correct = bool(j in order[:k])
                row.update({f'support_recall{k}': float(correct), f'joint_support_recall{k}': float(hit and correct),
                            f'top{k}_indices': json.dumps(order[:k].tolist()), f'hit{k}': correct,
                            f'joint_hit{k}': hit and correct})
            ranks.append(row)
    table = pd.DataFrame(ranks); expected = lp.csv(root / PILOT / 'case_rankings.csv')
    expected = expected[expected.channel.notna()].reset_index(drop=True)
    assert len(table) == len(expected) == 3000
    pd.testing.assert_frame_equal(table, expected, check_dtype=False, check_exact=True)
    table.to_csv(out / 'coordinate_rankings_replay.csv', index=False)
    checks.append(dict(check='old600_coordinate_ranks_all5_readouts', exact=True, rows=3000,
                       replay_scope='saved_event_means_to_ranks; no geometry refit'))
    return lr, specs


def ranking_rows(spec, means, score, baseline, actual, delta, threshold, targets):
    duration = spec['duration']; alarm = score[:duration] > threshold
    clean_alarm = baseline[:duration] > threshold; hit = bool(alarm.any())
    nonzero = len(actual) > 0; actual_targets = [j for j in actual if j < 15]
    nominal = spec['nominal_support']; single = spec['family'] in SINGLE
    point_changed = np.any(delta != 0, axis=1)
    base = dict(spec, nominal_support=json.dumps(nominal), actual_support=json.dumps(actual),
                actual_target_support=json.dumps(actual_targets), input_names=json.dumps(spec['input_names']),
                signs=json.dumps(spec['signs']), nonzero_dose=nonzero,
                actual_support_size=len(actual), actual_target_support_size=len(actual_targets),
                changed_points=int(point_changed.sum()), realized_total_rms=float(np.sqrt(np.square(delta).sum(1).mean())),
                detector_hit=hit, baseline_hit=bool(clean_alarm.any()), new_point_hit=bool((alarm & ~clean_alarm).any()),
                event_coverage=float(alarm.mean()), baseline_coverage=float(clean_alarm.mean()),
                new_coverage=float((alarm & ~clean_alarm).mean()), threshold=threshold)
    result = []
    for ai, arm in enumerate(lp.ARMS):
        order = np.argsort(-means[ai], kind='stable')
        row = dict(base, arm=arm, top1=targets[order[0]],
                   nominal_target_rank=int(np.flatnonzero(order == nominal[0])[0] + 1) if single else None,
                   localization_defined=bool(single and nonzero))
        for k in (1, 3, 5):
            row[f'top{k}_indices'] = json.dumps(order[:k].tolist())
            correct = bool(nonzero and nominal[0] in order[:k]) if single else None
            row[f'hit{k}'] = correct
            row[f'joint_hit{k}'] = bool(hit and correct) if single else None
            row[f'joint_new_hit{k}'] = bool(base['new_point_hit'] and correct) if single else None
        if spec['family'] == 'paired_bias':
            overlap = len(set(order[:2]) & set(actual_targets))
            actual_recall = overlap / len(actual_targets) if actual_targets else None
            nominal_both = bool(set(nominal) <= set(order[:2]))
            both_actual = len(actual_targets) == 2 and overlap == 2
            row.update(actual_recall2=actual_recall, actual_recall2_allcase0=actual_recall if actual_targets else 0.,
                       joint_actual_recall2=actual_recall if hit and actual_targets else 0.,
                       nominal_both2=nominal_both, both_actual2=both_actual,
                       joint_both_actual2=bool(hit and both_actual),
                       joint_nominal_both2=bool(hit and set(actual_targets) == set(nominal) and nominal_both))
        result.append(row)
    return result


def single_summary(table, keys):
    rows = []
    for values, group in table.groupby(keys, dropna=False, sort=True):
        values = values if isinstance(values, tuple) else (values,)
        n, detected = len(group), int(group.detector_hit.sum())
        eligible = int(group.nonzero_dose.sum()); eligible_detected = int((group.detector_hit & group.nonzero_dose).sum())
        row = dict(zip(keys, values)); row.update(cases=n, nonzero_cases=eligible, zero_dose_cases=n-eligible,
            detected=detected, detected_nonzero=eligible_detected, detection_rate=detected/n,
            baseline_hit_count=int(group.baseline_hit.sum()), new_point_hit_count=int(group.new_point_hit.sum()),
            mean_event_coverage=float(group.event_coverage.mean()), mean_baseline_coverage=float(group.baseline_coverage.mean()),
            mean_new_coverage=float(group.new_coverage.mean()))
        for k in (1, 3, 5):
            successes, joint = int(group[f'hit{k}'].sum()), int(group[f'joint_hit{k}'].sum())
            row.update({f'hit{k}_count': successes, f'joint_hit{k}_count': joint,
                f'hit{k}': successes/n, f'joint_hit{k}': joint/n,
                f'joint_new_hit{k}': int(group[f'joint_new_hit{k}'].sum())/n,
                f'conditional_hit{k}': joint/detected if detected else None,
                f'nonzero_conditional_hit{k}': joint/eligible_detected if eligible_detected else None})
        rows.append(row)
    return pd.DataFrame(rows)


def summaries_and_gate(table, out):
    single = table[table.family.isin(SINGLE)].copy()
    assert single.groupby('arm').size().eq(600).all()
    summaries = {}
    for name, keys in [('overall', ['arm']), ('by_family', ['arm', 'family']), ('by_target', ['arm', 'target']),
                       ('by_background', ['arm', 'window']), ('by_dose', ['arm', 'family', 'amplitude', 'duration']),
                       ('by_sign', ['arm', 'family', 'signs'])]:
        summaries[name] = single_summary(single, keys); summaries[name].to_csv(out/f'{name}.csv', index=False)
    pair = table[table.family == 'paired_bias']; assert pair.groupby('arm').size().eq(120).all()
    for name, keys in [('paired_summary', ['arm']), ('paired_by_sign', ['arm', 'signs']),
                       ('paired_by_background', ['arm', 'window']), ('paired_by_support', ['arm', 'nominal_support'])]:
        pair.groupby(keys, dropna=False).agg(cases=('case_id', 'size'), detected=('detector_hit', 'sum'),
            nonzero_cases=('nonzero_dose', 'sum'), mean_actual_support=('actual_target_support_size', 'mean'),
            baseline_hit_count=('baseline_hit', 'sum'), new_point_hit_count=('new_point_hit', 'sum'),
            event_coverage=('event_coverage', 'mean'), baseline_coverage=('baseline_coverage', 'mean'), new_coverage=('new_coverage', 'mean'),
            actual_recall2_allcase0=('actual_recall2_allcase0', 'mean'), joint_actual_recall2=('joint_actual_recall2', 'mean'),
            nominal_both2=('nominal_both2', 'mean'), both_actual2=('both_actual2', 'mean'),
            joint_both_actual2=('joint_both_actual2', 'mean'), joint_nominal_both2=('joint_nominal_both2', 'mean')
            ).reset_index().to_csv(out/f'{name}.csv', index=False)
    context = table[table.family == 'context_bias']; assert context.groupby('arm').size().eq(112).all()
    context.groupby(['arm', 'input_names', 'signs'], dropna=False).agg(cases=('case_id', 'size'),
        nonzero_cases=('nonzero_dose', 'sum'), detected=('detector_hit', 'sum'),
        baseline_hit_count=('baseline_hit', 'sum'), new_point_hit_count=('new_point_hit', 'sum'),
        event_coverage=('event_coverage', 'mean'), baseline_coverage=('baseline_coverage', 'mean'), new_coverage=('new_coverage', 'mean')
        ).reset_index().to_csv(out/'context_summary.csv', index=False)
    context[context.detector_hit].groupby(['arm', 'top1']).size().rename('detected_context_cases').reset_index().to_csv(
        out/'context_target_recommendations.csv', index=False)
    overall = summaries['overall'].set_index('arm'); by_target = summaries['by_target'].pivot(index='target', columns='arm', values='joint_hit1_count')
    family = summaries['by_family'].pivot(index='family', columns='arm', values='joint_hit1_count')
    delta = int(overall.loc['glrt', 'joint_hit1_count'] - overall.loc['raw', 'joint_hit1_count'])
    vs_rms = int(overall.loc['glrt', 'joint_hit1_count'] - overall.loc['rms', 'joint_hit1_count'])
    n_targets = int((by_target.glrt >= by_target.raw).sum())
    gates = [dict(check='joint_hit1_gain_over_raw_at_least_5pp', cases=600, count_difference=delta, passed=delta >= 30),
             dict(check='joint_hit1_not_below_RMS', count_difference=vs_rms, passed=vs_rms >= 0),
             dict(check='at_least10_targets_nonworse_than_raw', targets=n_targets, passed=n_targets >= 10)]
    for name, n in [('single_bias', 480), ('flatline', 60), ('dropout', 60)]:
        difference = int(family.loc[name, 'glrt'] - family.loc[name, 'raw'])
        gates.append(dict(check=f'{name}_no_loss_over5pp', cases=n, count_difference=difference,
                          passed=100*difference >= -5*n))
    gates.append(dict(check='frozen_detector_and_replay_checks', passed=True))
    passed = all(g['passed'] for g in gates)
    gate = dict(candidate='glrt', decision='PASS_DEVELOPMENT_STRESS' if passed else 'STOP', passed=passed,
        single_cases=600, paired_cases=120, context_cases=112, checks=gates, alternative_arm_promotion=False,
        glrt_minus_rms_joint_hit1_cases=vs_rms, observed_positive_joint_difference_over_rms=bool(vs_rms > 0),
        train3_is_development=True, unseen_holdout_success=False, causal_localization_claim=False)
    lp.write(out/'gate.json', gate)
    return gate


def main(root):
    out = root / OUT; out.mkdir(parents=True, exist_ok=False)
    started, phase, case_id = time.perf_counter(), 'freeze', None
    checks, rows, certificates, last = [], [], [], {}
    lp.write(out/'status.json', dict(status='RUNNING', slurm_job_id=os.environ.get('SLURM_JOB_ID')))
    def stop(signum, _):
        raise TimeoutError(f'Signal {signum}; fixed {BUDGET}s budget, no automatic continuation.')
    for sig in (signal.SIGALRM, signal.SIGTERM, signal.SIGINT):
        signal.signal(sig, stop)
    signal.setitimer(signal.ITIMER_REAL, BUDGET)
    try:
        frozen = lp.read(root/FREEZE); freeze_sha = lp.sha(root/FREEZE); verify(root, frozen)
        shutil.copy2(root/FREEZE, out/'input_source_freeze.json')
        for name, digest in frozen['source_sha256'].items():
            dest = out/'source'/name; dest.parent.mkdir(parents=True, exist_ok=True); shutil.copy2(root/name, dest)
            assert lp.sha(dest) == digest
        prior = lp.read(root/PILOT/'manifest.json'); prior_freeze = lp.read(root/PILOT/'input_source_freeze.json')
        assert lp.read(root/PILOT/'status.json')['status'] == prior['status'] == 'COMPLETED'
        assert prior['source_sha256'] == prior_freeze['source_sha256'] and prior['input_sha256'] == prior_freeze['input_sha256']
        assert prior['freeze_sha256'] == lp.sha(root/PILOT/'input_source_freeze.json')
        lp.verify(root, prior_freeze)
        for name, digest in prior['source_sha256'].items():
            assert frozen['source_sha256'][name] == digest
        for name, digest in prior['input_sha256'].items():
            assert frozen['input_sha256'][name] == digest
        for name, digest in prior['output_sha256'].items():
            assert frozen['input_sha256'][f'{PILOT}/{name}'] == digest
        gate = lp.read(root/PILOT/'gate.json')
        assert gate['candidate'] == 'glrt' and gate['passed'] and gate['decision'] == 'FREEZE_NEW_STRESS'
        assert all(x['passed'] for x in gate['checks']) and prior['detector_unchanged'] and not prior['predictor_refit']
        for check in lp.read(root/PILOT/'checks.json'):
            assert all(check[key] for key in ('exact', 'algebra_pass', 'table_fields_exact') if key in check)
        columns = lp.read(root/lp.DATA/'columns.json'); names, targets = columns['base'], columns['targets']
        assert len(names) == 29 and len(targets) == 15 and names[:15] == targets
        with np.load(root/lp.LOO/'model.npz', allow_pickle=False) as z:
            model = dict(z)
        with np.load(root/PILOT/'geometry.npz', allow_pickle=False) as z:
            geo = dict(h=z['H'], inverse=z['H_inverse'], rms2=z['fit_rms2'], whitened=z['G_inverse_H_transpose'],
                       denominator=z['signature_denominator'], norm2=np.square(z['H']).sum(1))
        assert model['coefficient'].shape == (29, 15) and model['intercept'].shape == (15,)
        assert np.array_equal(np.diag(model['coefficient'][:15]), np.zeros(15))
        lp.exact(geo['h'], np.eye(15)-model['coefficient'][:15], 'loaded_H_matches_fixed_predictor', out, checks)
        assert all(np.isfinite(v).all() for v in geo.values()) and (geo['rms2'] > 0).all() and (geo['denominator'] > 0).all()
        threshold = lp.read(root/lp.LOO/'thresholds.json')['time']; assert threshold == prior['frozen_threshold']
        real = {r: np.load(root/lp.DATA/f'train{r}_real.npy', mmap_mode='r', allow_pickle=False) for r in (1, 2, 3)}
        assert all(x.dtype == np.float32 and x.ndim == 2 and x.shape[1] == 50 for x in real.values())
        phase = 'unchanged_normal_and_old_rank_replay'
        lr, old_specs = replay_prior(root, real, model, threshold, out, checks)
        specs, background = specifications(old_specs, targets, names)
        lp.write(out/'case_specs.json', specs); lp.write(out/'background_selection.json', background)
        cache = {}; max_length = 512 + HISTORY
        residuals = np.lib.format.open_memmap(out/'case_residuals.npy', mode='w+', dtype=np.float64, shape=(832, max_length, 15))
        scores, baseline_scores = np.zeros((832, max_length)), np.zeros((832, max_length))
        lengths = np.zeros(832, dtype=np.int64); means = np.zeros((832, 5, 15))
        response = np.vstack((np.eye(15), np.zeros((14, 15)))) - model['coefficient']
        phase = 'new_fixed_stress'
        for spec in specs:
            case_id = spec['case_id']; start, duration = spec['absolute_start'], spec['duration']
            if spec['window'] not in cache:
                clean = np.array(real[3][start-HISTORY:start+WIDTH], dtype=np.float32, order='C'); clean[:, 29:] = 0
                cache[spec['window']] = clean, lr.residuals(clean, model)
            clean, clean_error = cache[spec['window']]
            last = dict(clean=clean, case_id=case_id)
            changed, a, b = intervene(clean, spec)
            last['changed'] = changed
            full_error = lr.residuals(changed, model)
            full_delta = changed[:, :29].astype(np.float64)-clean[:, :29].astype(np.float64)
            lp.close(full_error-clean_error, full_delta@response, f'case{case_id}/fixed_linear_response', out, checks)
            error, clean_slice = full_error[a:b+HISTORY], clean_error[a:b+HISTORY]
            delta = full_delta[a:b]; actual = np.flatnonzero(np.any(delta != 0, axis=0)).tolist()
            assert set(actual) <= set(spec['nominal_support'])
            values = lp.contributions(error, geo)
            score, baseline = np.square(error).mean(1), np.square(clean_slice).mean(1)
            lp.exact(values['raw'].mean(1), score, f'case{case_id}/raw_detector_unchanged', out, checks)
            length = duration+HISTORY; lengths[case_id] = length
            residuals[case_id, :length] = error; residuals[case_id, length:] = 0
            scores[case_id, :length], baseline_scores[case_id, :length] = score, baseline
            for ai, arm in enumerate(lp.ARMS):
                means[case_id, ai] = values[arm][:duration].mean(0)
            rows.extend(ranking_rows(spec, means[case_id], score, baseline, actual, delta, threshold, targets))
            certificates.append(dict(case_id=case_id, nominal_support=json.dumps(spec['nominal_support']), actual_support=json.dumps(actual),
                realized_total_rms=float(np.sqrt(np.square(delta).sum(1).mean())),
                full_response_max_abs_error=float(np.abs(full_error-clean_error-full_delta@response).max())))
        residuals.flush(); del residuals
        np.savez(out/'case_curves.npz', scores=scores, baseline_scores=baseline_scores, valid_lengths=lengths,
                 alarms=scores>threshold, threshold=np.asarray(threshold))
        np.savez(out/'event_attribution.npz', arms=np.asarray(lp.ARMS), mean_contributions=means)
        table = pd.DataFrame(rows); assert len(table) == 4160 and not table.duplicated(['case_id', 'arm']).any()
        assert table.groupby('case_id').detector_hit.nunique().eq(1).all()
        assert np.isfinite(means).all() and np.isfinite(scores).all() and np.isfinite(baseline_scores).all()
        table.to_csv(out/'case_rankings.csv', index=False); pd.DataFrame(certificates).to_csv(out/'response_certificate.csv', index=False)
        checks.append(dict(check='all832_cases_readout_invariant_detector', exact=True, arms=5))
        lp.write(out/'checks.json', checks); phase = 'summary_and_integrity'
        gate = summaries_and_gate(table, out)
        verify(root, frozen); assert lp.sha(root/FREEZE) == freeze_sha
        (out/'RESULTS.md').write_text('# Frozen-detector localization stress\n\n'+gate['decision']+'; train3 development only.\n\n'
            'All 600 single, 120 paired and 112 context cases remain. Zero-dose cases cannot count as localization successes. '
            'GLRT is the sole candidate; RMS and all other controls remain reported. Fixed scores/thresholds are unchanged. '
            'Context perturbations have no T15 root-cause label; target-only recommendations cannot identify their physical origin. '
            'Event-mean ranking uses known evaluation intervals, not an online event segmentation method. No refitting, attacks, train4 or GPU.\n')
        lp.write(out/'manifest.json', dict(status='COMPLETED', source_commit=subprocess.check_output(['git','-C',str(root),'rev-parse','HEAD'], text=True).strip(),
            source_sha256=frozen['source_sha256'], input_sha256=frozen['input_sha256'], freeze_sha256=freeze_sha,
            prior_manifest_sha256=lp.sha(root/PILOT/'manifest.json'), geometry_sha256=lp.sha(root/PILOT/'geometry.npz'),
            model_sha256=lp.sha(root/lp.LOO/'model.npz'), cases=832, single_cases=600, paired_cases=120, context_cases=112,
            rows=4160, arms=list(lp.ARMS), background_windows=background['selected_windows'], decision=gate['decision'],
            detector_unchanged=True, frozen_threshold=threshold, predictor_refit=False, geometry_refit=False, scaler_refit=False,
            threshold_updates=0, normal_replayed_periods=5, old_coordinate_rank_replay_cases=600, actual_neural_forward_calls=0,
            gpu_used=False, attack_data_used=False, train4_used=False, train3_is_development=True,
            slurm_job_id=os.environ.get('SLURM_JOB_ID'), hostname=os.uname().nodename,
            elapsed_seconds=time.perf_counter()-started, internal_limit_seconds=BUDGET,
            maxrss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss, numpy=np.__version__, pandas=pd.__version__,
            output_sha256={str(p.relative_to(out)):lp.sha(p) for p in out.rglob('*') if p.is_file() and p.name not in ('status.json','manifest.json')}))
        lp.write(out/'status.json', dict(status='COMPLETED', decision=gate['decision'], elapsed_seconds=time.perf_counter()-started))
        signal.setitimer(signal.ITIMER_REAL, 0)
    except BaseException:
        signal.setitimer(signal.ITIMER_REAL, 0)
        if last:
            np.savez(out/'failure_case.npz', **last)
        lp.write(out/'checks.json', checks)
        if rows:
            pd.DataFrame(rows).to_csv(out/'partial_case_rankings.csv', index=False)
        lp.write(out/'status.json', dict(status='FAILED', phase=phase, case_id=case_id, traceback=traceback.format_exc(), automatic_retry=False))
        raise


if __name__ == '__main__':
    assert __debug__, 'Integrity assertions must remain enabled.'
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=ROOT)
    parser.add_argument('--list-freeze-paths', action='store_true')
    args = parser.parse_args(); root = args.root.resolve()
    if args.list_freeze_paths:
        print(json.dumps(required_paths(root), indent=2))
    else:
        main(root)
