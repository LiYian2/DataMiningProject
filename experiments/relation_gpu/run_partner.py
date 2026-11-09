"""Three frozen privileged-graph fits; target scoring and full controls."""
import argparse
import resource
import time
import traceback
from pathlib import Path
import numpy as np
import torch
from support import sha, array_sha, write, table, metrics, verify_source, commit
from runtime import setup
from neural import predict, scores, state_hash
from partner_adapter import P, DATA, Models, data, build_partner, graph
from partner_train import train


def forms(model,x):
    prediction,all_channel=predict(model,x,P['replicate']+500000)
    target=scores(x[:,:,:1],prediction[:,:,:1])
    return {**{'target_'+k:v for k,v in target.items()},**{'all_'+k:v for k,v in all_channel.items()}}


def assess(rows,training):
    result=[]
    for arm in P['arms']:
        selected=[r for r in rows if r['method']==arm and r['form']=='target_joint']
        primary=[r for r in selected if r['family'] in ['flip_A','flip_B']]
        benign=[r for r in selected if not r['anomalous']]
        fit=next(r for r in training if r['arm']==arm)
        result.append(dict(arm=arm,lower_family_ap=min(r['ap'] for r in primary),
            lower_family_recall=min(r['alarm_fraction'] for r in primary),
            normal_benign_fpr_max=max(r['alarm_fraction'] for r in benign),
            plateau=fit['stop_reason']=='validation_plateau',
            detectable=all(r['ap']>=P['detectable_ap_min'] and r['alarm_fraction']>=P['detectable_recall_min'] for r in primary)
                       and all(r['alarm_fraction']<=P['fpr_max'] for r in benign) and fit['stop_reason']=='validation_plateau'))
    return result


def execute(out):
    began=time.perf_counter();frozen=verify_source('partner');environment=setup()
    write(out/'environment.json',dict(**environment,source_commit=commit(),source_freeze_sha256=frozen))
    fit,validation=data('fit'),data('validation')
    hashes={'fit':array_sha(fit),'validation':array_sha(validation)}
    training=[]
    for arm in P['arms']:
        training.append(train(out,P['replicate'],P['condition'],arm,fit,validation));table(out/'training.csv',training)
    assert len({r['initial_state_sha256'] for r in training})==1
    write(out/'graphs.json',{arm:graph(arm,'cpu').numpy().tolist() for arm in P['arms']})
    calibration=data('calibration');hashes['calibration']=array_sha(calibration)
    baseline=Models(fit.astype(float),P['condition']);baseline.save(out/'baseline.npz')
    models={};cal={method:{'score':value} for method,value in baseline.score(calibration.astype(float)).items()}
    for arm in P['arms']:
        model=build_partner(arm,P['replicate']);model.load_state_dict(torch.load(out/f"fit-{P['replicate']}-{P['condition']}-{arm}/checkpoint.pt",weights_only=True))
        models[arm]=model;cal[arm]=forms(model,calibration)
    limits={};thresholds=[];raw={}
    for method,values in cal.items():
        limits[method]={}
        for form,value in values.items():
            threshold=float(np.quantile(value,.95,method='linear'));limits[method][form]=threshold
            thresholds.append(dict(method=method,form=form,threshold=threshold,calibration_windows=len(value),calibration_fpr=float((value>threshold).mean())))
            raw[f'calibration/{method}/{form}']=value
    write(out/'limits.json',limits);table(out/'thresholds.csv',thresholds)
    write(out/'test_entrance.json',dict(test_generated=False,fits_completed=len(training),threshold_sha256=sha(out/'thresholds.csv'),
        checkpoints={r['arm']:r['checkpoint_sha256'] for r in training}))
    clean=data('test');cases={family:DATA.alter(clean.astype(float),family,P['condition']).astype(np.float32) for family in DATA.P['families']}
    results={};construction=[]
    for family,x in cases.items():
        hashes[family]=array_sha(x)
        error=float(np.max(abs(abs(np.fft.rfft(x.astype(float),axis=1))-abs(np.fft.rfft(clean.astype(float),axis=1)))))
        assert family=='amplitude2' or error<1e-5
        construction.append(dict(family=family,max_fft_magnitude_difference=error))
        for method,value in baseline.score(x.astype(float)).items():results.setdefault(method,{})[family]={'score':value}
    for arm,model in models.items():
        before=state_hash(model);results[arm]={family:forms(model,x) for family,x in cases.items()}
        assert state_hash(model)==before
    rows=[]
    for method,families in results.items():
        for family,values in families.items():
            for form,value in values.items():
                raw[f'{family}/{method}/{form}']=value
                rows.append(dict(replicate=P['replicate'],condition=P['condition'],method=method,form=form,family=family,
                    **metrics(families['clean'][form],value,limits[method][form],family in ['flip_A','flip_B','amplitude2'])))
    np.savez_compressed(out/'scores.npz',**raw);table(out/'metrics.csv',rows);table(out/'construction.csv',construction)
    write(out/'data_sha256.json',hashes);write(out/'assessment.json',assess(rows,training))
    assert frozen==verify_source('partner')
    for r in training:assert sha(out/f"fit-{P['replicate']}-{P['condition']}-{r['arm']}/checkpoint.pt")==r['checkpoint_sha256']
    products={str(p.relative_to(out)):sha(p) for p in sorted(out.rglob('*')) if p.is_file() and p.name!='status.json'}
    write(out/'manifest.json',dict(status='COMPLETED',task='partner_neural',source_commit=commit(),source_freeze_sha256=frozen,
        seconds=time.perf_counter()-began,fits=len(training),updates=sum(r['updates'] for r in training),
        gpu_jobs=1,hpc_jobs=0,process_peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,output_sha256=products))
    print('PARTNER_DIAGNOSTIC_COMPLETED',flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--out',type=Path,required=True);args=parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=False);write(args.out/'status.json',dict(status='RUNNING'))
    try:execute(args.out)
    except BaseException:
        write(args.out/'status.json',dict(status='FAILED',traceback=traceback.format_exc()));raise
    write(args.out/'status.json',dict(status='COMPLETED'))
