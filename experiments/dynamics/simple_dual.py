"""Fixed self+PCA comparator; inference and empirical calibration only."""
import json
import os
from pathlib import Path
import pickle
import traceback

import numpy as np
import pandas as pd
import torch

from run import (ROOT, SELF, DATA, WIDTH, load_arrays, period_segments, SelfOnlyGDN,
                 residuals, score_forms, case_rows, state_hash, sha, write_json)


def pca_error(model,target):
    target=np.ascontiguousarray(target,dtype=np.float32)
    return np.ascontiguousarray(target-model.inverse_transform(model.transform(target)),dtype=np.float32)


def main():
    out=ROOT/'results/dynamics/simple-dual-2021'
    out.mkdir(parents=True,exist_ok=False)
    for name in ('simple_dual.py','SIMPLE_DUAL_PROTOCOL.md','simple_dual.sbatch'):
        (out/name).write_bytes((Path(__file__).parent/name).read_bytes())
    try:
        torch.set_num_threads(4)
        torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
        real,_=load_arrays();device=torch.device('cuda')
        model=SelfOnlyGDN().to(device)
        model.load_state_dict(torch.load(SELF/'checkpoint.pt',map_location=device,weights_only=True));model.eval()
        before=state_hash(model)
        simple=ROOT/'results/relations/baselines-2021'
        with (simple/'models.pkl').open('rb') as f:pca=pickle.load(f)['pca']
        with (DATA/'scaler.pkl').open('rb') as f:scaler=pickle.load(f)
        pilot=ROOT/'results/dynamics/self-cross-v2-2021'
        columns=json.loads((DATA/'columns.json').read_text())['all']
        all_errors={};replays=[]
        for role,r,a,b in period_segments(real):
            values=torch.from_numpy(np.array(real[r],order='C')).to(device)
            own=residuals(model,values,max(5,a),b)
            assert np.array_equal(own,np.load(SELF/f'self-only/{role}_residuals.npy'))
            full=pca_error(pca,real[r][a:b,:15])
            assert np.array_equal(full,np.load(simple/f'pca_{role}_residuals.npy'))
            full=full[5:] if role=='train3' else full
            all_errors[role]={'self':own,'cross':full}
            replays.append(dict(period=role,self_max_difference=0,pca_max_difference=0))
        reference={k:float(np.quantile(np.concatenate([np.square(all_errors[f'validation{r}'][k].astype(float)).mean(1)
                     for r in (1,2)]),.99)) for k in ('self','cross')}
        scored={role:score_forms(err,reference)[0] for role,err in all_errors.items()}
        limits={k:float(np.quantile(np.r_[scored['calibration1'][k],scored['calibration2'][k]],.99))
                for k in ('self','cross','dual')}
        old_limits=json.loads((simple/'thresholds.json').read_text())
        old_self=json.loads((pilot/'dense/calibration.json').read_text())['thresholds']['self']
        assert limits['cross']==old_limits['pca-time'] and limits['self']==old_self
        write_json(out/'calibration.json',dict(reference=reference,thresholds=limits))
        write_json(out/'replay.json',replays)
        rows=[]
        for role,forms in scored.items():
            for form,score in forms.items():
                alarm=score>limits[form]
                rows.append(dict(model='self-pca',period=role,scoring=form,normal_fpr=float(alarm.mean()),
                                 mean_score=float(score.mean()),threshold=limits[form],points=len(score)))
                np.save(out/f'{role}_{form}_scores.npy',score)
        pd.DataFrame(rows).to_csv(out/'normal_scores.csv',index=False)
        for kind,filename,keys in [('shift','target_shift_cases.csv',['window','channel','sign','duration']),
                                   ('semantic','valve_semantic_cases.csv',['window','channel','sign','kind'])]:
            specs=pd.read_csv(pilot/filename).drop_duplicates(keys);rows=[]
            for _,s in specs.iterrows():
                length=int(s.duration);channel=int(s.channel);lo=int(s.window*WIDTH+(WIDTH-length)//2)
                clean=np.array(real[3][lo-5:lo+length],order='C');changed=clean.copy()
                if kind=='shift':changed[5:,channel]+=int(s.sign)*3
                else:
                    if s.kind!='command_only':changed[5:,channel]+=s.raw_delta/scaler.scale_[channel]
                    if s.kind!='position_only':
                        command=columns.index(s.command);changed[5:,command]+=s.raw_delta/scaler.scale_[command]
                errors=[]
                for value in (clean,changed):
                    own=residuals(model,torch.from_numpy(value).to(device),5,len(value))
                    errors.append({'self':own,'cross':pca_error(pca,value[5:,:15])})
                if kind=='semantic' and s.kind=='command_only':
                    assert all(np.array_equal(errors[0][key],errors[1][key]) for key in ('self','cross'))
                meta={k:s[k] for k in (['window','channel','sign','duration','target','out_of_valve_bounds_fraction']
                    if kind=='shift' else ['window','channel','sign','duration','target','kind','raw_delta','changed','range_valid'])}
                rows.extend(case_rows(errors[1],errors[0],reference,limits,meta,channel,'self-pca',
                                      localizable=kind=='shift' or s.kind=='position_only'))
            pd.DataFrame(rows).to_csv(out/filename,index=False)
        assert state_hash(model)==before and all(p.grad is None for p in model.parameters())
        write_json(out/'status.json',dict(status='COMPLETED',job_id=os.environ.get('SLURM_JOB_ID'),training=False,
            self_state_unchanged=True,attack_data_used=False,train4_used=False,
            self_checkpoint_sha256=sha(SELF/'checkpoint.pt'),pca_pickle_sha256=sha(simple/'models.pkl'),
            protocol_sha256=sha(Path(__file__).parent/'SIMPLE_DUAL_PROTOCOL.md')))
    except Exception:
        write_json(out/'status.json',dict(status='FAILED',job_id=os.environ.get('SLURM_JOB_ID'),traceback=traceback.format_exc()))
        raise


if __name__=='__main__':main()
