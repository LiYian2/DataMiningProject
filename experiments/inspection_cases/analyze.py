"""Saved-output inspection analysis. No training, model calls or recalibration."""
import argparse
import io
import os
os.environ['CUDA_VISIBLE_DEVICES'] = ''
import shutil
import signal
import subprocess
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'experiments/triage'))
from triage_core import error2, event_metrics, orders, burden, read, write, sha
from figures import render

HERE = Path(__file__).resolve().parent
SEEDS = (2021, 3021, 4021)
CPU = 'results/triage/cpu-v2'
DIAG = 'results/triage/diagnosis-v1'
REF = 'results/evidence_paths'
ELIGIBILITY = 'results/context/attack-eligibility/event_eligibility.csv'
DATA = 'results/relations/normal-data-2021'


def csv(path, **kwargs):
    return pd.read_csv(path, float_precision='round_trip', **kwargs)


def verify(frozen, checks, stage):
    for group in ('source_sha256', 'input_sha256'):
        for name, digest in frozen[group].items():
            assert sha(ROOT/name) == digest, f'{stage}: changed {name}'
    checks.append(f'{stage}/all_source_input_hashes')


def exact_frame(actual, expected, name, checks):
    assert list(actual.columns) == list(expected.columns), name
    pd.testing.assert_frame_equal(actual.reset_index(drop=True), expected.reset_index(drop=True),
                                  check_dtype=False, check_exact=True)
    checks.append(f'exact/{name}/{len(expected)}rows')


def thresholds():
    return {'loo': read(ROOT/REF/'path-ridge-v1/thresholds.json')['time'],
            **{f'catch-{s}': read(ROOT/REF/f'reference-{s}-v1/thresholds.json')['time'] for s in SEEDS}}


def historical_anchor(eligibility, targets, geometry, cutoff, checks):
    """Reconstruct the complete historical520-row event table before new results."""
    all_rows, cache = [], {}
    for method in ('loo',) + tuple(f'catch-{s}' for s in SEEDS):
        base = ROOT/REF/('path-ridge-v1' if method == 'loo' else method.replace('catch','reference')+'-v1')
        cal = np.concatenate([error2(np.load(base/f'calibration{r}_residuals.npy')) for r in (1,2)]).mean(0)
        assert np.isfinite(cal).all() and (cal > 0).all()
        for record in (1,2):
            folder = ROOT/REF/('ridge-attacks-v1' if method == 'loo' else 'reference-attacks-v1')
            prefix = 'loo29-ridge' if method == 'loo' else method.replace('catch','reference')
            error = np.load(folder/f'{prefix}_test{record}_residuals.npy').reshape(-1,15)
            raw = error2(error)
            score_prefix = prefix if method == 'loo' else prefix+'-time'
            score = np.load(folder/f'{score_prefix}_test{record}_scores.npy')
            assert np.array_equal(raw.mean(1), score), (method,record)
            labels = np.load(ROOT/REF/f'ridge-attacks-v1/test{record}_labels.npy').astype(bool)
            assert len(score) == len(labels) == {1:53248,2:229376}[record]
            assert np.isfinite(error).all() and np.isfinite(score).all()
            checks.append(f'exact/attack_score/{method}/{record}')
            arms = {'raw':raw}
            if method == 'loo':
                arms['fit_rms'] = raw/geometry['fit_rms2']
            arms['calibration_rms'] = raw/cal
            if method == 'loo':
                arms['glrt'] = np.square(error @ geometry['G_inverse_H_transpose'])/geometry['signature_denominator']
            ranking = {name:orders(value) for name,value in arms.items()}
            rebuilt = np.zeros(len(labels),dtype=bool)
            alarm = score > cutoff[method]
            for event in eligibility[eligibility.record == record].itertuples(index=False):
                a,b=int(event.start_index),int(event.end_exclusive)
                assert not rebuilt[a:b].any()
                rebuilt[a:b]=True
                support=[targets.index(name) for name in event.direct_scored_targets.split(';') if name]
                assert bool(support) == bool(event.direct_eligible)
                for arm,energy in arms.items():
                    row=event_metrics(alarm,energy,a,b,support,ranking=ranking[arm])
                    row.update(model=method,arm=arm,record=record,attack_id=event.attack_id,
                               truth=event.direct_scored_targets,annotation='partial-direct-target',
                               score_access='contemporary-observations' if method == 'loo' else 'offline-window')
                    all_rows.append(row)
            assert np.array_equal(rebuilt,labels)
            cache[(method,record)] = {'error':error,'score':score,'alarm':alarm,
                                     'raw':ranking['raw']}
            if method == 'loo': cache[(method,record)]['fit_rms']=ranking['fit_rms']
    old=csv(ROOT/CPU/'real_events.csv')
    actual=pd.DataFrame(all_rows)
    assert len(old)==len(actual)==520
    # The historical CSV encodes an empty truth/first-rank field as missing.
    # Round-trip the regenerated table with the same parser before an EXACT
    # field comparison; this changes no numeric tolerance or missing-event rule.
    parsed=pd.read_csv(io.StringIO(actual[old.columns].to_csv(index=False)),float_precision='round_trip')
    exact_frame(parsed,old,'historical_real_events',checks)
    assert actual.groupby(['model','arm']).size().eq(52).all()
    assert actual[actual.eligible].groupby(['model','arm']).size().eq(13).all()
    return cache


def evaluate(eligibility, targets, cache, out, checks):
    rows, detection = [], []
    for seed in SEEDS:
        for record in (1,2):
            catch=cache[(f'catch-{seed}',record)];loo=cache[('loo',record)]
            n=len(catch['score']); report=(np.arange(n)//2048)*2048+2047
            assert report[-1]==n-1 and (report>=np.arange(n)).all()
            rankers={'catch_raw':catch['raw'],'loo_raw':loo['raw'],'loo_fit_rms':loo['fit_rms']}
            for event in eligibility[eligibility.record==record].itertuples(index=False):
                a,b=int(event.start_index),int(event.end_exclusive)
                hits=np.flatnonzero(catch['alarm'][a:b]);first=a+int(hits[0]) if len(hits) else None
                available=int(report[first]) if first is not None else None
                support=[targets.index(t) for t in event.direct_scored_targets.split(';') if t]
                before=bool(available is not None and available<b)
                shared=dict(seed=seed,record=record,attack_id=event.attack_id,start_index=a,end_exclusive=b,
                            eligible=bool(support),direct_targets=event.direct_scored_targets,
                            detected=bool(len(hits)),first_positive_sample_index=first,
                            score_available_index=available,available_before_event_end=before,
                            score_wait_seconds=available-first if first is not None else None,
                            event_coverage=float(catch['alarm'][a:b].mean()))
                detection.append(shared)
                for clock in ('sample_t','report_q'):
                    rank_index=first if clock=='sample_t' else available
                    point_indices=np.arange(a,b) if clock=='sample_t' else report[a:b]
                    for arm,rank in rankers.items():
                        row=dict(shared,clock=clock,readout=arm,readout_index=rank_index,
                                 first_ranked_target=targets[int(rank[rank_index,0])] if rank_index is not None else None)
                        if support:
                            for k in (1,3,5):
                                hit_count=len(set(rank[rank_index,:k]) & set(support)) if rank_index is not None else 0
                                correct=np.isin(rank[point_indices,:k],support).any(1)
                                row.update({f'joint_first_top{k}':bool(hit_count),
                                    f'joint_first_recall{k}':hit_count/len(support),
                                    f'joint_before_end_top{k}':bool(before and hit_count),
                                    f'joint_before_end_recall{k}':hit_count/len(support) if before else 0.,
                                    f'joint_point_coverage{k}':float((catch['alarm'][a:b]&correct).mean()),
                                    f'joint_before_end_point_coverage{k}':float((catch['alarm'][a:b]&correct&(report[a:b]<b)).mean())})
                        rows.append(row)
    events=pd.DataFrame(rows); detections=pd.DataFrame(detection)
    assert len(events)==3*52*2*3 and len(detections)==3*52
    assert events.groupby(['seed','clock','readout']).size().eq(52).all()
    eligible=events[events.eligible]
    assert eligible.groupby(['seed','clock','readout']).size().eq(13).all()
    # Readouts never change an alarm: summaries duplicate exactly across clocks/arms.
    assert events.groupby(['seed','record','attack_id']).detected.nunique().eq(1).all()
    assert events.groupby(['seed','record','attack_id']).event_coverage.nunique().eq(1).all()
    old=csv(ROOT/CPU/'real_events.csv')
    for seed in SEEDS:
        left=detections[detections.seed==seed]
        right=old[(old.model==f'catch-{seed}')&(old.arm=='raw')]
        assert np.array_equal(left.detected.to_numpy(),right.detected.to_numpy())
        assert np.array_equal(left.event_coverage.to_numpy(),right.event_coverage.to_numpy())
        assert np.array_equal(left.first_positive_sample_index.to_numpy(),right.first_alarm_index.to_numpy(),equal_nan=True)
    events.to_csv(out/'inspection_events.csv',index=False)
    detections.to_csv(out/'fixed_detector_events.csv',index=False)
    detections.groupby('seed').agg(events=('attack_id','size'),detected=('detected','sum'),
        available_before_end=('available_before_event_end','sum'),macro_coverage=('event_coverage','mean')).reset_index().to_csv(out/'detection_summary.csv',index=False)
    aggregation={'eligible_events':('attack_id','size'),'detected':('detected','sum'),
                 'available_before_end':('available_before_event_end','sum'),'macro_coverage':('event_coverage','mean')}
    for k in (1,3,5):
        for key in (f'joint_first_top{k}',f'joint_before_end_top{k}'):
            aggregation[key]=(key,'sum')
        for key in (f'joint_first_recall{k}',f'joint_before_end_recall{k}',f'joint_point_coverage{k}',f'joint_before_end_point_coverage{k}'):
            aggregation[key]=(key,'mean')
    eligible.groupby(['seed','clock','readout']).agg(**aggregation).reset_index().to_csv(out/'localization_summary.csv',index=False)
    checks.append('all52_all13_denominators_and_fixed_alarms')
    return detections


def case_tables(eligibility, targets, cache, cutoff, detections, out, checks):
    eligible=eligibility[eligibility.direct_eligible].copy()
    earliest=eligible.sort_values(['record','start_index']).iloc[0]
    longest=eligible.sort_values(['label_duration_points','record','start_index'],ascending=[False,True,True]).iloc[0]
    assert earliest.attack_id=='A102' and longest.attack_id=='A233'
    cases=[]
    for case,rule in ((earliest,'earliest eligible'),(longest,'longest eligible')):
        record,a,b=int(case.record),int(case.start_index),int(case.end_exclusive)
        support=[targets.index(t) for t in case.direct_scored_targets.split(';') if t]
        assert len(support)==1, 'Chosen case needs an explicit multi-target figure design.'
        j=support[0]; n=len(cache[('loo',record)]['score'])
        selected=detections[(detections.record==record)&(detections.attack_id==case.attack_id)]
        latest=int(selected.score_available_index.dropna().max()) if selected.detected.any() else b-1
        lo,hi=max(0,a-256),min(n,max(b+256,latest+129))
        observed=np.load(ROOT/f'results/relations/attack-data-2021/test{record}_real.npy',mmap_mode='r')
        assert len(observed)>=n and observed.shape[1]==50
        sample=np.arange(lo,hi);report=(sample//2048)*2048+2047
        loo=cache[('loo',record)]
        for seed in SEEDS:
            catch=cache[(f'catch-{seed}',record)]
            row=selected[selected.seed==seed].iloc[0]
            columns=dict(sample_index=sample,seconds_from_event_start=sample-a,
                annotated_event=(sample>=a)&(sample<b),report_index=report,
                observed_fit_sd=observed[lo:hi,j].astype(np.float64),
                catch_prediction_fit_sd=observed[lo:hi,j].astype(np.float64)-catch['error'][lo:hi,j],
                loo_prediction_fit_sd=observed[lo:hi,j].astype(np.float64)-loo['error'][lo:hi,j],
                catch_score=catch['score'][lo:hi],catch_threshold=np.full(hi-lo,cutoff[f'catch-{seed}']),
                loo_score=loo['score'][lo:hi],loo_threshold=np.full(hi-lo,cutoff['loo']),
                catch_alarm=catch['alarm'][lo:hi],loo_alarm=loo['alarm'][lo:hi])
            for name,rank in [('catch_raw',catch['raw']),('loo_raw',loo['raw']),('loo_fit_rms',loo['fit_rms'])]:
                inverse=np.argsort(rank,axis=1)[:,j]+1
                columns[name+'_rank']=inverse[lo:hi]
                columns[name+'_rank_at_report']=inverse[report]
            pd.DataFrame(columns).to_csv(out/f'case-{case.attack_id}-seed{seed}.csv',index=False)
        first=selected[selected.seed==2021].iloc[0]
        cases.append(dict(attack_id=case.attack_id,record=record,selection_rule=rule,
            target=targets[j],target_index=j,start_index=a,end_exclusive=b,
            plot_start=lo,plot_end=hi,feature_start_time=case.feature_start_time,
            seed2021_first_positive_index=int(first.first_positive_sample_index) if first.detected else None,
            seed2021_available_index=int(first.score_available_index) if first.detected else None,
            prediction_definition='fixed-fit-standardized observation minus saved residual',
            case_is_additional_independent_evidence=False))
    write(out/'case_selection.json',dict(cases=cases,selection_uses_outcomes=False,figure_seed=2021,
        attacks_are_evaluation_annotations=True,retrospective_sample_ranks_are_not_online_alarms=True))
    checks.append('case_selection_metadata_only_A102_A233')


def normal_case(cutoff, out, checks):
    error=np.load(ROOT/CPU/'train4_loo_residuals.npy',mmap_mode='r')
    inputs=np.load(ROOT/CPU/'train4_inputs.npy',mmap_mode='r')
    scores={'loo':np.load(ROOT/CPU/'train4_loo_scores.npy'),
            'catch-2021':np.load(ROOT/'results/triage/catch-v1/train4_scores.npy')}
    assert len(inputs)==len(error)==196608
    assert np.array_equal(error2(error).mean(1),scores['loo'])
    columns=csv(ROOT/DIAG/'all_target_drift.csv')
    edges=np.linspace(0,len(error),9,dtype=int)
    rows,burdens=[],[]
    for block,(a,b) in enumerate(zip(edges[:-1],edges[1:])):
        for j,column in columns.iterrows():
            e=error[a:b,j]
            observed=inputs[a:b,j].astype(np.float64)*column.fit_scale_original_units+column.fit_mean_original_units
            predicted=observed-e*column.fit_scale_original_units
            mse=float(np.square(e).mean());assert mse>0
            rows.append(dict(block=block,target=column.target,start=int(a),end=int(b),
                observed_mean=float(observed.mean()),predicted_mean=float(predicted.mean()),
                bias_original_units=float(e.mean()*column.fit_scale_original_units),mse_fit_sd=mse,
                bias2_fraction=float(e.mean()**2/mse)))
        for method,score in scores.items():
            burdens.append(dict(block=block,start=int(a),end=int(b),model=method,
                                **burden(score[a:b]>cutoff[method])))
    all_targets=pd.DataFrame(rows);all_burden=pd.DataFrame(burdens)
    exact_frame(all_targets,csv(ROOT/'experiments/triage/evidence/drift-companion/all_targets_eight_blocks.csv'),
                'normal_all120_target_blocks',checks)
    exact_frame(all_burden,csv(ROOT/DIAG/'normal_eight_blocks.csv'),'normal_all16_burden_blocks',checks)
    j=columns.target.tolist().index('P1_PCV02Z');col=columns.iloc[j]
    selected=all_targets[all_targets.target==col.target].copy()
    for method,key in [('loo','loo_fpr'),('catch-2021','catch_fpr')]:
        selected[key]=all_burden[all_burden.model==method].normal_fpr.to_numpy()
    selected.to_csv(out/'train4-pcv02-blocks.csv',index=False)
    all_targets.to_csv(out/'train4-all-target-blocks.csv',index=False)
    all_burden.to_csv(out/'train4-all-burden-blocks.csv',index=False)
    observed=inputs[:,j].astype(np.float64)*col.fit_scale_original_units+col.fit_mean_original_units
    predicted=observed-error[:,j]*col.fit_scale_original_units
    display=[]
    for start in range(0,len(error),60):
        end=min(start+60,len(error))
        display.append(dict(start=start,end=end,points=end-start,observed_mean=float(observed[start:end].mean()),
            observed_min=float(observed[start:end].min()),observed_max=float(observed[start:end].max()),
            predicted_mean=float(predicted[start:end].mean()),
            loo_fpr=float((scores['loo'][start:end]>cutoff['loo']).mean()),
            catch_fpr=float((scores['catch-2021'][start:end]>cutoff['catch-2021']).mean())))
    pd.DataFrame(display).to_csv(out/'train4-pcv02-display60.csv',index=False)
    write(out/'normal_metadata.json',dict(points=len(error),hours=len(error)/3600,target=col.target,
        fit_mean_original_units=float(col.fit_mean_original_units),fit_scale_original_units=float(col.fit_scale_original_units),
        units='valve position percent; signed differences in percentage points',display_bin_seconds=60,
        display_only_aggregation=True,normal_thresholds_unchanged=True,raw_data_reread=False))


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--out',type=Path,default=Path('results/inspection_cases/cpu-v1'))
    parser.add_argument('--freeze',type=Path,default=HERE/'FREEZE.json')
    parser.add_argument('--compare-tables',type=Path)
    args=parser.parse_args();out=ROOT/args.out
    out.mkdir(parents=True,exist_ok=False)
    start=time.perf_counter();checks=[];phase='freeze'
    write(out/'status.json',dict(status='RUNNING',job_id=os.environ.get('SLURM_JOB_ID')))
    def stop(*args): raise TimeoutError('Frozen270s CPU budget reached; preserve output.')
    signal.signal(signal.SIGALRM,stop);signal.signal(signal.SIGTERM,stop);signal.alarm(270)
    try:
        frozen=read(args.freeze);verify(frozen,checks,'before')
        shutil.copyfile(args.freeze,out/'freeze.json')
        eligibility=csv(ROOT/ELIGIBILITY,keep_default_na=False)
        assert len(eligibility)==52 and int(eligibility.direct_eligible.sum())==13
        targets=read(ROOT/DATA/'columns.json')['targets'];assert len(targets)==15
        with np.load(ROOT/'results/next19/localization-pilot-v1/geometry.npz') as z:geometry=dict(z)
        cutoff=thresholds();assert all(np.isfinite(v) and v>0 for v in cutoff.values())
        write(out/'thresholds.json',cutoff)
        phase='historical_exact_anchor'
        cache=historical_anchor(eligibility,targets,geometry,cutoff,checks)
        phase='inspection_comparison'
        detections=evaluate(eligibility,targets,cache,out,checks)
        phase='case_tables';case_tables(eligibility,targets,cache,cutoff,detections,out,checks)
        phase='normal_replay';normal_case(cutoff,out,checks)
        if args.compare_tables:
            phase='failed_run_numeric_replay'
            original=ROOT/args.compare_tables
            assert read(original/'status.json')['phase']=='figures'
            saved=[p for p in original.iterdir() if p.suffix=='.csv' or p.name in
                   ('thresholds.json','case_selection.json','normal_metadata.json')]
            assert len(saved)==17, 'Expected every numerical product of failed v1.'
            for prior in saved:
                assert sha(out/prior.name)==sha(prior), f'Changed numerical product: {prior.name}'
                checks.append('byte_exact_failed_run/'+prior.name)
        phase='figures';render(out,out/'figures')
        verify(frozen,checks,'after')
        write(out/'checks.json',dict(passed=checks,model_forwards=0,model_fits=0,threshold_updates=0,
            new_holdout=False,scientific_promotion_gate=False,full_events=52,partial_target_events=13))
        products={str(p.relative_to(out)):sha(p) for p in sorted(out.rglob('*')) if p.is_file() and p.name not in ('status.json','manifest.json')}
        head=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip()
        write(out/'manifest.json',dict(status='COMPLETED',source_commit=head,source_sha256=frozen['source_sha256'],
            input_sha256=frozen['input_sha256'],output_sha256=products,seconds=time.perf_counter()-start,
            model_forwards=0,model_fits=0,gpu_used=False,threshold_updates=0,new_holdout=False,
            evidence_role='development saved-output inspection and explanatory cases'))
        write(out/'status.json',dict(status='COMPLETED',job_id=os.environ.get('SLURM_JOB_ID'),seconds=time.perf_counter()-start))
        signal.alarm(0)
    except BaseException:
        write(out/'checks.json',dict(passed_before_failure=checks,failed_phase=phase))
        write(out/'status.json',dict(status='FAILED',phase=phase,job_id=os.environ.get('SLURM_JOB_ID'),
            seconds=time.perf_counter()-start,traceback=traceback.format_exc()))
        raise


if __name__=='__main__': main()
