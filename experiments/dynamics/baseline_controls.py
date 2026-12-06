"""Replay frozen PCA/IF on the pilot's exact intervention table; no fitting."""
import json
import os
from pathlib import Path
import pickle
import sys
import traceback

import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'experiments/relations'))
from common import DATA, WIDTH, load_arrays, period_segments, sha, write_json


def score(models, target):
    target=np.ascontiguousarray(target,dtype=np.float32)
    residual=np.ascontiguousarray(target-models['pca'].inverse_transform(models['pca'].transform(target)))
    energy=np.square(residual.astype(float))
    return {'pca-time':energy.mean(1),'if':-models['if'].score_samples(target)},energy,residual


def metrics(scores, energy, baseline, limits, meta, localizable):
    rank=np.argsort(-energy.mean(0),kind='stable');channel=int(meta['channel'])
    rows=[]
    for model,values in scores.items():
        alarm=values>limits[model];old=baseline[model]>limits[model];new=alarm&~old
        rows.append(dict(meta,model=model,coverage=float(alarm.mean()),baseline_coverage=float(old.mean()),
            new_alarm_coverage=float(new.mean()),onset5_new_coverage=float(new[:5].mean()),
            interior_new_coverage=float(new[5:].mean()),hit=bool(alarm.any()),
            target_hit1=bool(rank[0]==channel) if model=='pca-time' and localizable else None,
            target_hit3=bool(channel in rank[:3]) if model=='pca-time' and localizable else None,
            joint_hit1=bool(alarm.any() and rank[0]==channel) if model=='pca-time' and localizable else None))
    return rows


def main():
    simple=ROOT/'results/relations/baselines-2021'
    pilot=ROOT/'results/dynamics/self-cross-v2-2021'
    out=ROOT/'results/dynamics/baseline-controls-2021'
    out.mkdir(parents=True,exist_ok=False)
    for name in ('baseline_controls.py','BASELINE_ADDENDUM.md','baseline_controls.sbatch'):
        (out/name).write_bytes((Path(__file__).parent/name).read_bytes())
    try:
        with (simple/'models.pkl').open('rb') as f:models=pickle.load(f)
        limits=json.loads((simple/'thresholds.json').read_text())
        real,_=load_arrays()
        columns=json.loads((DATA/'columns.json').read_text())['all']
        with (DATA/'scaler.pkl').open('rb') as f:scaler=pickle.load(f)
        replay=[];normal=[]
        for role,r,a,b in period_segments(real):
            scores,energy,error=score(models,real[r][a:b,:15])
            assert np.array_equal(error,np.load(simple/f'pca_{role}_residuals.npy'))
            for model,values in scores.items():
                assert np.array_equal(values,np.load(simple/f'{model}_{role}_scores.npy'))
                replay.append(dict(period=role,model=model,max_difference=0))
                values=values[5:] if role=='train3' else values
                alarm=values>limits[model]
                normal.append(dict(model=model,period=role,points=len(values),normal_fpr=float(alarm.mean()),
                    mean_score=float(values.mean()),threshold=limits[model],
                    alarm_episodes_per_hour=float(np.diff(np.r_[False,alarm].astype(int)).clip(0).sum()/(len(alarm)/3600))))
        pd.DataFrame(normal).to_csv(out/'normal_scores.csv',index=False)
        write_json(out/'normal_replay.json',replay)
        keys=['window','channel','sign','duration']
        specs=pd.read_csv(pilot/'target_shift_cases.csv').drop_duplicates(keys)
        cases=[]
        for _,s in specs.iterrows():
            length=int(s.duration);channel=int(s.channel);sign=int(s.sign)
            lo=int(s.window*WIDTH+(WIDTH-length)//2)
            clean=np.array(real[3][lo:lo+length,:15],order='C')
            baseline,_,_=score(models,clean)
            changed=clean.copy();changed[:,channel]+=sign*3
            scores,energy,_=score(models,changed)
            meta=dict(window=int(s.window),channel=channel,sign=sign,duration=length,target=columns[channel],
                out_of_valve_bounds_fraction=s.out_of_valve_bounds_fraction)
            cases.extend(metrics(scores,energy,baseline,limits,meta,True))
        table=pd.DataFrame(cases)
        table.to_csv(out/'target_shift_cases.csv',index=False)
        previous=pd.read_csv(simple/'partial_shift_cases.csv')
        joined=table.query('duration==128').merge(previous,on=['model','window','target','sign'],suffixes=('_new','_old'))
        assert len(joined)==480
        for key in ('coverage','new_alarm_coverage','hit'):
            assert np.array_equal(joined[f'{key}_new'],joined[f'{key}_old'])
        write_json(out/'previous128_replay.json',dict(cases_per_model=240,models=2,metrics=['coverage','new_alarm_coverage','hit'],max_difference=0))
        semantic=pd.read_csv(pilot/'valve_semantic_cases.csv').drop_duplicates(['window','channel','sign','kind'])
        cases=[]
        for _,s in semantic.iterrows():
            channel=int(s.channel);length=128;lo=int(s.window*WIDTH+(WIDTH-length)//2)
            clean=np.array(real[3][lo:lo+length,:15],order='C')
            baseline,_,_=score(models,clean)
            changed=clean.copy()
            if s.kind!='command_only':changed[:,channel]+=s.raw_delta/scaler.scale_[channel]
            scores,energy,_=score(models,changed)
            if s.kind=='command_only':assert all(np.array_equal(scores[k],baseline[k]) for k in scores)
            meta=dict(window=int(s.window),channel=channel,sign=int(s.sign),duration=length,target=columns[channel],
                      kind=s.kind,raw_delta=s.raw_delta,changed=bool(s.changed),range_valid=bool(s.range_valid))
            cases.extend(metrics(scores,energy,baseline,limits,meta,s.kind=='position_only'))
        pd.DataFrame(cases).to_csv(out/'valve_semantic_cases.csv',index=False)
        write_json(out/'status.json',dict(status='COMPLETED',job_id=os.environ.get('SLURM_JOB_ID'),training=False,
            attack_data_used=False,train4_used=False,models_sha256=sha(simple/'models.pkl'),
            thresholds_sha256=sha(simple/'thresholds.json'),pilot_manifest_sha256=sha(pilot/'manifest.json')))
    except Exception:
        write_json(out/'status.json',dict(status='FAILED',job_id=os.environ.get('SLURM_JOB_ID'),traceback=traceback.format_exc()))
        raise


if __name__=='__main__':main()
