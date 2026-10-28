"""CPU-only frozen-model triage evaluation; no fitting or threshold selection."""
import os
os.environ['CUDA_VISIBLE_DEVICES'] = ''
import pickle
import shutil
import signal
import sys
import time
import traceback

import numpy as np
import pandas as pd
from triage_core import *

sys.path.insert(0, str(ROOT / 'experiments/next19'))
sys.path.insert(0, str(ROOT / 'experiments/evidence_paths'))
import localization_stress as stress
import path_ridge as ridge


def stop(signum, frame):
    raise TimeoutError('Fixed 540s CPU budget reached; retain partial results.')


def actual_attacks(root, geo, targets, checks):
    eligibility = pd.read_csv(root / 'results/context/attack-eligibility/event_eligibility.csv', keep_default_na=False)
    assert len(eligibility) == 52 and eligibility.direct_eligible.sum() == 13
    event_rows, normal_rows, overlap = [], [], []
    methods = [('loo', LOO)] + [(f'catch-{s}', f'results/evidence_paths/reference-{s}-v1') for s in (2021, 3021, 4021)]
    for method, base in methods:
        rms = calibration_rms(root, base)
        threshold = read(root / base / 'thresholds.json')['time']
        for period in PERIODS:
            error = np.load(root / base / f'{period}_residuals.npy')
            score = error2(error).mean(1)
            old = np.load(root / base / f'{period}_{"scores" if method == "loo" else "time_scores"}.npy')
            assert np.array_equal(score, old), (method, period)
            checks.append(f'exact_normal_score/{method}/{period}')
            normal_rows.append(dict(model=method, period=period, **burden(score > threshold)))
        for record in (1, 2):
            folder = root / ('results/evidence_paths/ridge-attacks-v1' if method == 'loo' else 'results/evidence_paths/reference-attacks-v1')
            prefix = 'loo29-ridge' if method == 'loo' else method.replace('catch', 'reference')
            error = np.load(folder / f'{prefix}_test{record}_residuals.npy').reshape(-1, 15)
            score = error2(error).mean(1)
            old_prefix = prefix if method == 'loo' else prefix+'-time'
            old_score = np.load(folder / f'{old_prefix}_test{record}_scores.npy')
            assert np.array_equal(score, old_score)
            checks.append(f'exact_attack_score/{method}/{record}')
            labels = np.load(root / f'results/evidence_paths/ridge-attacks-v1/test{record}_labels.npy')
            labels = labels.astype(bool)
            assert len(score) == len(labels) == {1: 53248, 2: 229376}[record]
            selected = eligibility[eligibility.record == record]
            rebuilt = np.zeros(len(labels), dtype=bool)
            alarm = score > threshold
            normal = ~labels; normal[:8] = False
            normal_rows.append(dict(model=method, period=f'test{record}-normal', **burden(alarm, normal)))
            arms = loo_readouts(error, geo, rms) if method == 'loo' else dict(raw=error2(error), calibration_rms=error2(error)/rms)
            rankings = {arm: orders(energy) for arm, energy in arms.items()}
            for event in selected.itertuples(index=False):
                a, b = int(event.start_index), int(event.end_exclusive)
                assert not rebuilt[a:b].any(); rebuilt[a:b] = True
                support = [targets.index(t) for t in event.direct_scored_targets.split(';') if t]
                assert bool(support) == event.direct_eligible
                for arm, energy in arms.items():
                    row = event_metrics(alarm, energy, a, b, support, ranking=rankings[arm])
                    row.update(model=method, arm=arm, record=record, attack_id=event.attack_id,
                               truth=event.direct_scored_targets, annotation='partial-direct-target',
                               score_access='offline-window' if method.startswith('catch') else 'contemporary-observations')
                    event_rows.append(row)
                overlap.append(dict(model=method, record=record, attack_id=event.attack_id,
                                    detected=bool(alarm[a:b].any()), coverage=float(alarm[a:b].mean())))
            assert np.array_equal(rebuilt, labels)
    return pd.DataFrame(event_rows), pd.DataFrame(normal_rows), pd.DataFrame(overlap)


def stress_cases(root, out, data, specs, model, geo, rms, threshold, dataset, checks, replay=False):
    rows, doses, cache = [], [], {}
    if replay:
        old = np.load(root / STRESS / 'case_residuals.npy', mmap_mode='r')
        old_scores = np.load(root / STRESS / 'case_curves.npz')['scores']
        old_ranks = pd.read_csv(root / STRESS / 'case_rankings.csv')
    for spec in specs:
        start, cid = spec['absolute_start'], spec['case_id']
        if start not in cache:
            clean = np.array(data[start-HISTORY:start+WIDTH], dtype=np.float32, order='C'); clean[:, 29:] = 0
            cache[start] = clean, ridge.residuals(clean, model)
        clean, clean_error = cache[start]
        changed, a, b = stress.intervene(clean, spec)
        error = ridge.residuals(changed, model)
        score = error2(error).mean(1); baseline = error2(clean_error).mean(1) > threshold
        delta = changed[a:b, :29].astype(np.float64)-clean[a:b, :29].astype(np.float64)
        actual = np.flatnonzero(np.any(delta != 0, axis=0)).tolist()
        support = [j for j in spec['nominal_support'] if j < 15]
        # Count zero-dose nominal cases as failures, retaining the full denominator.
        valid_support = support if set(support) <= set(actual) else []
        doses.append(dict(dataset=dataset, case_id=cid, support=actual,
                          total_rms=float(np.sqrt(np.square(delta).sum(1).mean()))))
        if replay:
            n = b-a+HISTORY
            assert np.array_equal(error[a:b+HISTORY], old[cid, :n]), cid
            assert np.array_equal(score[a:b+HISTORY], old_scores[cid, :n]), cid
            checks.append(f'old_stress_exact/{cid}')
        for arm, energy in loo_readouts(error, geo, rms).items():
            row = event_metrics(score > threshold, energy, a, b, valid_support, baseline)
            row.update(dataset=dataset, model='loo', arm=arm, case_id=cid,
                       family=spec['family'], window=spec['window'], target=spec.get('target'),
                       nominal_support=json.dumps(spec['nominal_support']), actual_support=json.dumps(actual))
            if support and not valid_support:
                for k in (1, 2, 3, 5):
                    for p in ('joint_first', 'joint_first_all', 'joint_coverage', 'joint_all_coverage', 'oracle_joint', 'oracle_joint_all'):
                        row[f'{p}{k}'] = 0.0
            if replay and spec['family'] in stress.SINGLE and arm in ('raw', 'fit_rms', 'glrt'):
                old_arm = 'rms' if arm == 'fit_rms' else arm
                expected = old_ranks[(old_ranks.case_id == cid) & (old_ranks.arm == old_arm)].iloc[0]
                assert row['detected'] == expected.detector_hit
                for k in (1, 3, 5):
                    assert row[f'oracle_joint{k}'] == expected[f'joint_hit{k}'], (cid, arm, k)
            rows.append(row)
    write(out / f'{dataset}_realized_doses.json', doses)
    return pd.DataFrame(rows)


def main():
    out = ROOT / CPU; out.mkdir(parents=True, exist_ok=False)
    began = time.perf_counter(); checks = []; phase = 'freeze'
    write(out/'status.json', dict(status='RUNNING', job_id=os.environ.get('SLURM_JOB_ID')))
    signal.signal(signal.SIGALRM, stop); signal.signal(signal.SIGTERM, stop); signal.alarm(540)
    try:
        frozen = read(ROOT/'experiments/triage/FREEZE.json'); verify(ROOT, frozen)
        shutil.copyfile(ROOT/'experiments/triage/FREEZE.json', out/'freeze.json')
        with np.load(ROOT/LOO/'model.npz') as z: model = dict(z)
        with np.load(ROOT/PILOT/'geometry.npz') as z: geo = dict(z)
        targets = read(ROOT/DATA/'columns.json')['targets']
        rms = calibration_rms(ROOT, LOO); threshold = read(ROOT/LOO/'thresholds.json')['time']
        assert threshold == 0.6765190008313298
        # Old normal forward replay, preserving original BLAS call dimensions.
        for name, (record,a,b) in ridge.PERIODS.items():
            values = np.load(ROOT/DATA/f'train{record}_real.npy', mmap_mode='r')
            error = np.concatenate([ridge.residuals(values[s:min(s+8192,b)], model) for s in range(a,b,8192)])
            assert np.array_equal(error, np.load(ROOT/LOO/f'{name}_residuals.npy'))
            checks.append('exact_loo_forward/'+name)
        phase = 'real_attacks'
        events, normal, overlap = actual_attacks(ROOT, geo, targets, checks)
        events.to_csv(out/'real_events.csv', index=False)
        normal.to_csv(out/'normal_burden.csv', index=False)
        overlap.to_csv(out/'real_detection_overlap.csv', index=False)
        eligible = events[events.eligible]
        assert eligible.groupby(['model','arm']).size().eq(13).all()
        summarize(eligible, ['model','arm']).to_csv(out/'real_localization_summary.csv', index=False)
        summarize(events, ['model','arm','record']).to_csv(out/'real_detection_summary.csv', index=False)
        specs = read(ROOT/STRESS/'case_specs.json')
        data3 = np.load(ROOT/DATA/'train3_real.npy', mmap_mode='r')
        phase = 'development_replay'
        old = stress_cases(ROOT,out,data3,specs,model,geo,rms,threshold,'train3',checks,replay=True)
        old.to_csv(out/'train3_cases.csv',index=False)
        phase = 'first_train4_parse'
        assert sha(ROOT/RAW) == RAW_SHA and (ROOT/RAW).stat().st_size == 114494940
        frame = pd.read_csv(ROOT/RAW)
        assert frame.shape[1] == 87 and frame.columns.is_unique and frame.columns[0].lower() == 'timestamp'
        stamp = pd.to_datetime(frame.pop(frame.columns[0]))
        assert stamp.is_unique and stamp.diff().dropna().eq(pd.Timedelta(seconds=1)).all()
        assert str(stamp.iloc[0]) > read(ROOT/DATA/'manifest.json')['records'][-1]['end']
        with (ROOT/DATA/'scaler.pkl').open('rb') as stream: scaler=pickle.load(stream)
        names = read(ROOT/DATA/'columns.json')['base']
        assert list(scaler.feature_names_in_[:29]) == names and int(scaler.n_samples_seen_) == 393216
        values = frame[names].to_numpy(dtype=np.float64)
        assert np.isfinite(values).all()
        n = len(values)//WIDTH*WIDTH; assert n//WIDTH >= 5
        data4 = np.zeros((n,50),dtype=np.float32)
        data4[:,:29] = ((values[:n]-scaler.mean_[:29])/scaler.scale_[:29]).astype(np.float32)
        np.save(out/'train4_inputs.npy',data4)
        write(out/'train4_metadata.json',dict(raw_rows=len(values),evaluated_rows=n,excluded_tail=len(values)-n,
            start=str(stamp.iloc[0]),end=str(stamp.iloc[n-1]),raw_sha256=RAW_SHA,scaler_refit=False,
            base_columns=names,extra_slots='21 zeros',first_access_purpose='frozen confirmation'))
        windows = np.linspace(1,n//WIDTH-1,4,dtype=int).tolist()
        old_windows=sorted({s['window'] for s in specs}); assert old_windows==[2,21,39,58]
        replacements=dict(zip(old_windows,windows)); new_specs=[]
        for spec in specs:
            row=dict(spec,record=4,window=replacements[spec['window']])
            row['absolute_start']=row['window']*WIDTH; new_specs.append(row)
        write(out/'train4_case_specs.json',new_specs)
        error=np.concatenate([ridge.residuals(data4[a:a+8192],model) for a in range(0,n,8192)])
        score=error2(error).mean(1)
        np.save(out/'train4_loo_residuals.npy',error); np.save(out/'train4_loo_scores.npy',score)
        nb=burden(score>threshold)
        write(out/'train4_loo_normal.json',nb)
        phase='train4_stress'
        new=stress_cases(ROOT,out,data4,new_specs,model,geo,rms,threshold,'train4',checks)
        new.to_csv(out/'train4_cases.csv',index=False)
        both=pd.concat([old,new],ignore_index=True)
        for dataset, rows in both.groupby('dataset'):
            for label, group, keys in (
                ('singles',rows[rows.family.isin(stress.SINGLE)],['arm']),
                ('by_background',rows[rows.family.isin(stress.SINGLE)],['arm','window']),
                ('by_family',rows[rows.family.isin(stress.SINGLE)],['arm','family']),
                ('by_target',rows[rows.family.isin(stress.SINGLE)],['arm','target']),
                ('pairs',rows[rows.family=='paired_bias'],['arm']),
                ('context',rows[rows.family=='context_bias'],['arm'])):
                summarize(group,keys).to_csv(out/f'{dataset}_{label}.csv',index=False)
        singles=new[new.family.isin(stress.SINGLE)]
        grouped=singles.groupby('arm'); raw=grouped.get_group('raw'); candidate=grouped.get_group('fit_rms')
        improvement=int(candidate.joint_first1.sum())-int(raw.joint_first1.sum())
        bg=singles.groupby(['arm','window']).joint_first1.sum().unstack(0)
        conditions=dict(integrity=True,normal_fpr_le_2pct=nb['normal_fpr']<=.02,
                        first_hit_gain_ge_30=improvement>=30,
                        joint_coverage_nondecreased=bool(candidate.joint_coverage1.mean()>=raw.joint_coverage1.mean()),
                        at_least3_backgrounds_nondecreased=int((bg.fit_rms>=bg.raw).sum())>=3)
        write(out/'confirmation.json',dict(candidate='frozen LOO fit-RMS readout',conditions=conditions,
             passed=all(conditions.values()),joint_first_hit_gain=improvement,
             scope='normal-record and synthetic-background transfer; no new real attack holdout'))
        # The first execution completed every computation but failed to serialize
        # a NumPy bool in confirmation.json. Preserve and exactly replay its files.
        failed=ROOT/'results/triage/cpu-v1'
        assert read(failed/'status.json')['status']=='FAILED'
        assert 'not JSON serializable' in read(failed/'status.json')['traceback']
        for prior in sorted(failed.iterdir()):
            if prior.is_file() and prior.name not in ('status.json','freeze.json'):
                assert sha(prior)==sha(out/prior.name),f'Retry changed computed product: {prior.name}'
                checks.append('retry_byte_exact/'+prior.name)
        verify(ROOT,frozen)
        write(out/'checks.json',checks)
        products={p.name:sha(p) for p in out.iterdir() if p.is_file() and p.name!='status.json'}
        write(out/'manifest.json',dict(status='COMPLETED',freeze_sha256=sha(ROOT/'experiments/triage/FREEZE.json'),
            output_sha256=products,checks=len(checks),seconds=time.perf_counter()-began,
            gpu_used=False,training=False,train4_used=True,old_results_unchanged=True))
        write(out/'status.json',dict(status='COMPLETED',job_id=os.environ.get('SLURM_JOB_ID')))
        print('CPU triage complete; all fixed-model checks passed.',flush=True)
    except Exception:
        write(out/'status.json',dict(status='FAILED',phase=phase,traceback=traceback.format_exc(),checks_passed=checks))
        raise


if __name__=='__main__':
    main()
