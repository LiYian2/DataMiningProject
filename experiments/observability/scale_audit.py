"""A bounded post-atlas diagnostic: change residual scaling/aggregation, no model."""
import json
import os
from pathlib import Path
import pickle
import time
import traceback

import numpy as np
import pandas as pd

from common import ROOT, HERE, HISTORY, dataset, write_json, sha, changed_window, case_metrics


def errors(x, a, b, models):
    target = np.ascontiguousarray(x[a:b], dtype=np.float32)
    pca = models['pca']
    return {'pca-q': np.ascontiguousarray(target-pca.inverse_transform(pca.transform(target)), dtype=np.float32).astype(np.float64),
            'loo': target.astype(np.float64) - (target.astype(np.float64)@models['loo']['coefficient']+models['loo']['intercept'])}


def forms(error, scales):
    energies = {name: value**2 for name, value in error.items()}
    scores = {name: value.mean(1) for name, value in energies.items()}
    for parent in error:
        scaled = energies[parent]/scales[parent]
        for aggregate in ('mean', 'max'):
            name = f'{parent}-rms-{aggregate}'
            scores[name] = getattr(scaled, aggregate)(1)
            energies[name] = scaled
    return scores, energies


def run(name, out):
    out.mkdir(parents=True, exist_ok=False)
    source = ROOT/'results/observability'/f'{name}-cpu-v1'
    assert json.loads((source/'status.json').read_text())['status']=='COMPLETED'
    data = dataset(name)
    with (source/'models.pkl').open('rb') as f: models=pickle.load(f)
    with (source/'scaler.pkl').open('rb') as f: scaler=pickle.load(f)
    assert np.array_equal(data['scaler'].mean_, scaler.mean_) and np.array_equal(data['scaler'].scale_, scaler.scale_)
    normal_errors = {p: errors(data['arrays'][r], a, b, models) for p,(r,a,b) in data['periods'].items()}
    moments = {model: np.square(np.concatenate([value[model] for p,value in normal_errors.items()
                                     if p.startswith('validation')])).mean(0) for model in ('pca-q','loo')}
    scales = {k:np.maximum(v,1e-12) for k,v in moments.items()}
    np.savez(out/'validation_second_moments.npz', **moments)
    normal = {p: forms(e,scales) for p,e in normal_errors.items()}
    thresholds = {m:float(np.quantile(np.concatenate([s[m] for p,(s,_) in normal.items()
                                                      if p.startswith('calibration')]),.99)) for m in normal['validation1'][0]}
    old_limits=json.loads((source/'calibration.json').read_text())['thresholds']
    for m in ('pca-q','loo'): assert thresholds[m]==old_limits[m]
    write_json(out/'calibration.json', dict(thresholds=thresholds,
               floored_channels={k:int((v<1e-12).sum()) for k,v in moments.items()},floor=1e-12))
    normal_rows=[]; replay=[]
    for p,(s,_) in normal.items():
        old=np.load(source/f'{p}_scores.npz')
        for m in ('pca-q','loo'):
            assert np.array_equal(s[m],old[m]),(name,p,m)
            replay.append(dict(period=p,model=m,max_difference=0))
        np.savez_compressed(out/f'{p}_scores.npz',**s)
        for m,values in s.items():
            alarm=values>thresholds[m]
            normal_rows.append(dict(period=p,model=m,points=len(values),mean_score=float(values.mean()),
                                   threshold=thresholds[m],normal_fpr=float(alarm.mean()),
                                   episodes_per_hour=float(np.diff(np.r_[False,alarm].astype(int)).clip(0).sum()/(len(alarm)/3600))))
    pd.DataFrame(normal_rows).to_csv(out/'normal.csv',index=False)
    fit=np.concatenate([data['arrays'][r][a:b] for r,a,b in data['fit']])
    unique=[len(np.unique(fit[:,j])) for j in range(fit.shape[1])]
    audit=[]
    for m in ('pca-q','loo'):
        cal=np.concatenate([e[m] for p,e in normal_errors.items() if p.startswith('calibration')])
        tail=np.square(cal).mean(1)>thresholds[m]
        tail_energy=np.square(cal[tail]).sum(0)
        for j,target in enumerate(data['columns']):
            audit.append(dict(model=m,target=target,channel=j,fit_unique=unique[j],low_cardinality=unique[j]<=4,
                              validation_second_moment=float(moments[m][j]),
                              calibration_tail_energy_fraction=float(tail_energy[j]/tail_energy.sum()),
                              calibration_tail_mean_residual=float(cal[tail,j].mean()),
                              development_second_moment=float(np.square(normal_errors['development'][m][:,j]).mean())))
    pd.DataFrame(audit).to_csv(out/'channel_audit.csv',index=False)
    specs=json.loads((source/'case_specs.json').read_text());vectors=dict(np.load(source/'directions.npz'))
    rows=[];cached={}
    for spec in specs:
        clean,changed,a,b=changed_window(data,spec,vectors)
        key=(spec['window'],spec['pattern'])
        if key not in cached: cached[key]=forms(errors(clean,a,b+HISTORY,models),scales)[0]
        scores,energy=forms(errors(changed,a,b+HISTORY,models),scales)
        rows.extend(case_metrics(scores,energy,cached[key],thresholds,spec,b-a))
    table=pd.DataFrame(rows);table.to_csv(out/'cases.csv',index=False)
    old=pd.read_csv(source/'cases.csv').query("model in ['pca-q','loo']")
    joined=table.merge(old,on=['case_id','model'],suffixes=('_new','_old'))
    assert len(joined)==len(specs)*2
    for metric in ('new_coverage','coverage','preexisting_coverage'):
        # CSV round-trip values can differ below1ulp: compare identical canonical
        # decimal roundtrip by reading the just-saved file, not loosening replay.
        saved=pd.read_csv(out/'cases.csv').merge(old,on=['case_id','model'],suffixes=('_new','_old'))
        assert np.array_equal(saved[f'{metric}_new'],saved[f'{metric}_old']),metric
    write_json(out/'replay.json',dict(normal=replay,case_metrics_exact=True,cases_per_parent=len(specs)))
    write_json(out/'manifest.json',dict(dataset=name,models_refitted=False,attack_data_used=False,train4_used=False,
               original_models_sha256=sha(source/'models.pkl'),case_specs_sha256=sha(source/'case_specs.json'),
               raw_parent_cases_replayed=2*len(specs),candidate_count=4))
    print(dict(dataset=name,status='COMPLETED',cases=len(specs)),flush=True)


def main():
    out=ROOT/'results/observability/scale-audit-v1'
    out.mkdir(parents=True,exist_ok=False)
    for f in ('scale_audit.py','scale_audit.sbatch','SCALE_ADDENDUM.md','common.py'):
        (out/f).write_bytes((HERE/f).read_bytes())
    write_json(out/'status.json',dict(status='RUNNING',job_id=os.environ.get('SLURM_JOB_ID')))
    started=time.perf_counter()
    try:
        for name in ('hai','swat'):run(name,out/name)
        write_json(out/'status.json',dict(status='COMPLETED',job_id=os.environ.get('SLURM_JOB_ID'),
                   elapsed_seconds=time.perf_counter()-started))
    except Exception:
        write_json(out/'status.json',dict(status='FAILED',job_id=os.environ.get('SLURM_JOB_ID'),traceback=traceback.format_exc()))
        raise


if __name__=='__main__':main()
