"""CPU task validation with learned shared-one/shared-two/dense controls."""
import argparse
import platform
import resource
import signal
import time
import traceback
from pathlib import Path
import numpy as np
import scipy
import sklearn
from support import CONFIG, sha, array_sha, write, table, metrics, summary, verify_source, commit
from partner_data import P, split, alter
from partner_models import Models


def acceptance(rows, selections, reps):
    index={(r['replicate'],r['condition'],r['extra_nuisance'],r['method'],r['family']):r for r in rows}
    result={}; contrasts=[]; g=P['gates']
    for rep in reps:
        for condition in P['conditions']:
            for extra in P['extra_nuisance']:
                prefix=f'{rep}/{condition}/{extra}'
                def get(method,family):return index[(rep,condition,extra,method,family)]
                for method in P['methods']:
                    for family in ['clean',*P['benign_families']]:
                        result[f'{prefix}/{method}/{family}/fpr']=get(method,family)['alarm_fraction']<=g['fpr_max']
                        if family!='clean':result[f'{prefix}/{method}/{family}/new']=get(method,family)['newly_alarming_fraction']<=g['new_benign_max']
                for family in ['flip_A','flip_B']:
                    for method in ['band_top1','shared_top2','band_dense','known_relation']:
                        ap_min=g['known_ap_min'] if method=='known_relation' else g['positive_ap_min']
                        recall_min=g['known_recall_min'] if method=='known_relation' else g['positive_recall_min']
                        result[f'{prefix}/{method}/{family}/ap']=get(method,family)['ap']>=ap_min
                        result[f'{prefix}/{method}/{family}/recall']=get(method,family)['alarm_fraction']>=recall_min
                    for method in ['target_power','pooled_ridge']:
                        result[f'{prefix}/{method}/{family}/chance']=g['chance_ap_range'][0]<=get(method,family)['ap']<=g['chance_ap_range'][1]
                    if condition=='fixed':
                        result[f'{prefix}/shared_top1/{family}/ap']=get('shared_top1',family)['ap']>=g['positive_ap_min']
                        result[f'{prefix}/shared_top1/{family}/recall']=get('shared_top1',family)['alarm_fraction']>=g['positive_recall_min']
                    contrasts.append(dict(replicate=rep,condition=condition,extra_nuisance=extra,family=family,
                        band_minus_shared1_ap=get('band_top1',family)['ap']-get('shared_top1',family)['ap'],
                        band_minus_shared2_ap=get('band_top1',family)['ap']-get('shared_top2',family)['ap'],
                        band_minus_dense_ap=get('band_top1',family)['ap']-get('band_dense',family)['ap']))
                if condition=='switching':
                    values=[get('shared_top1',family)['ap'] for family in ['flip_A','flip_B']]
                    result[f'{prefix}/shared_top1/missed']=min(values)<=g['shared_missed_ap_max']
                    result[f'{prefix}/shared_top1/covered']=max(values)>=g['shared_covered_ap_min']
                matched=[r for r in selections if r['replicate']==rep and r['condition']==condition and r['extra_nuisance']==extra]
                for method in ['band_top1','shared_top2','band_dense']:
                    result[f'{prefix}/{method}/all_partners']=all(r['contains_true'] for r in matched if r['method']==method)
                expected=4 if condition=='fixed' else 2
                result[f'{prefix}/shared_top1/partner_coverage']=sum(r['contains_true'] for r in matched if r['method']=='shared_top1')==expected
    return dict(all_pass=bool(all(result.values())),passed=int(sum(result.values())),total=len(result),conditions=result,
        scope='Target-prediction feature selection; a shared top-two graph is explicitly allowed. No CATCH claim.'),contrasts


def execute(out,phase,development):
    began=time.perf_counter(); frozen=verify_source('partner'); start_commit=commit()
    write(out/'environment.json',dict(python=platform.python_version(),numpy=np.__version__,scipy=scipy.__version__,sklearn=sklearn.__version__,
        threads=CONFIG['threads'],device='cpu',source_commit=start_commit,source_freeze_sha256=frozen,phase=phase))
    if phase=='confirmation':
        assert development is not None
        manifest=__import__('json').loads((development/'manifest.json').read_text())
        assert manifest['phase']=='development' and manifest['status']=='COMPLETED' and manifest['gate_pass']
        assert manifest['source_freeze_sha256']==frozen
        for name,digest in manifest['output_sha256'].items():assert sha(development/name)==digest
        write(out/'confirmation_entrance.json',dict(development_manifest_sha256=sha(development/'manifest.json'),test_generated=False,configuration_unchanged=True))
    reps=P['replicates'][phase]; fits=[]; limits={}; calibrated={}; thresholds=[]; selections=[]; arrays={}
    for rep in reps:
        for condition in P['conditions']:
            for extra in P['extra_nuisance']:
                cell=f'{rep}-{condition}-{extra}'; tick=time.perf_counter()
                fit,calibration=(split(rep,role,condition,extra) for role in ['fit','calibration'])
                for role,values in [('fit',fit),('calibration',calibration)]:arrays[f'{cell}/{role}']=array_sha(values)
                model=Models(fit,condition); model.save(out/f'model-{cell}.npz')
                for row in model.selection_rows():selections.append(dict(replicate=rep,condition=condition,extra_nuisance=extra,**row))
                calibrated[cell]=model.score(calibration)
                limits[cell]={method:float(np.quantile(values,.95,method='linear')) for method,values in calibrated[cell].items()}
                for method,values in calibrated[cell].items():
                    thresholds.append(dict(replicate=rep,condition=condition,extra_nuisance=extra,method=method,
                        threshold=limits[cell][method],calibration_windows=len(values),calibration_fpr=float((values>limits[cell][method]).mean())))
                fits.append(dict(replicate=rep,condition=condition,extra_nuisance=extra,examples=len(fit),
                    model_sha256=sha(out/f'model-{cell}.npz'),seconds=time.perf_counter()-tick))
                print(f'FITTED {cell}',flush=True)
    table(out/'fits.csv',fits);table(out/'thresholds.csv',thresholds);table(out/'selections.csv',selections);write(out/'limits.json',limits)
    write(out/'test_entrance.json',dict(fits_completed=len(fits),expected_fits=12,test_generated=False,thresholds_sha256=sha(out/'thresholds.csv'),
        models={f"model-{r['replicate']}-{r['condition']}-{r['extra_nuisance']}.npz":r['model_sha256'] for r in fits}))
    rows=[];construction=[]
    for rep in reps:
        target_anchor=None
        for condition in P['conditions']:
            core_anchor=None
            for extra in P['extra_nuisance']:
                cell=f'{rep}-{condition}-{extra}'; clean=split(rep,'test',condition,extra)
                if extra==0:core_anchor=clean.copy()
                else:np.testing.assert_array_equal(clean[:,:,:4],core_anchor)
                if condition=='fixed' and extra==0:target_anchor=clean[:,:,0].copy()
                else:np.testing.assert_array_equal(clean[:,:,0],target_anchor)
                model=Models.load(out/f'model-{cell}.npz',condition,4+extra)
                clean_scores=model.score(clean);magnitude=abs(np.fft.rfft(clean,axis=1));raw={f'calibration/{m}':v for m,v in calibrated[cell].items()}
                for family in P['families']:
                    values=alter(clean,family,condition);arrays[f'{cell}/{family}']=array_sha(values)
                    scores=clean_scores if family=='clean' else model.score(values)
                    error=float(np.max(abs(abs(np.fft.rfft(values,axis=1))-magnitude)))
                    assert family=='amplitude2' or error<1e-10
                    known_change=float(np.max(abs(scores['known_relation']-clean_scores['known_relation'])))
                    if family=='clean' or family in P['benign_families']:assert known_change<1e-10
                    construction.append(dict(replicate=rep,condition=condition,extra_nuisance=extra,family=family,
                        max_fft_magnitude_difference=error,known_score_max_change=known_change,input_change_rms=float(np.sqrt(np.square(values-clean).mean()))))
                    for method,score in scores.items():
                        raw[f'{family}/{method}']=score
                        rows.append(dict(replicate=rep,condition=condition,extra_nuisance=extra,method=method,family=family,
                            **metrics(clean_scores[method],score,limits[cell][method],family in ['flip_A','flip_B','amplitude2'])))
                np.savez_compressed(out/f'scores-{cell}.npz',**raw)
                print(f'EVALUATED {cell}',flush=True)
    table(out/'metrics.csv',rows);table(out/'summary.csv',summary(rows,['condition','extra_nuisance','method','family']));table(out/'construction.csv',construction)
    gates,contrasts=acceptance(rows,selections,reps);write(out/'gates.json',gates);table(out/'contrasts.csv',contrasts);write(out/'data_sha256.json',arrays)
    assert frozen==verify_source('partner')
    for row in fits:assert sha(out/f"model-{row['replicate']}-{row['condition']}-{row['extra_nuisance']}.npz")==row['model_sha256']
    products={p.name:sha(p) for p in sorted(out.iterdir()) if p.name!='status.json'}
    write(out/'manifest.json',dict(status='COMPLETED',task='partner',phase=phase,source_commit=start_commit,source_freeze_sha256=frozen,
        seconds=time.perf_counter()-began,fits=len(fits),gate_pass=gates['all_pass'],metric_rows=len(rows),neural_fits=0,gpu_jobs=0,hpc_jobs=0,
        process_peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,output_sha256=products))


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--phase',choices=P['replicates'],required=True);parser.add_argument('--out',type=Path,required=True);parser.add_argument('--development',type=Path)
    args=parser.parse_args();args.out.mkdir(parents=True,exist_ok=False);write(args.out/'status.json',dict(status='RUNNING'))
    def timeout(signum,frame):raise TimeoutError('CPU phase limit exceeded; no GPU fallback')
    signal.signal(signal.SIGALRM,timeout);signal.alarm(P['cpu_phase_limit_seconds'])
    try:execute(args.out.resolve(),args.phase,args.development.resolve() if args.development else None)
    except BaseException:
        write(args.out/'status.json',dict(status='FAILED',traceback=traceback.format_exc()));raise
    finally:signal.alarm(0)
    write(args.out/'status.json',dict(status='COMPLETED'))
