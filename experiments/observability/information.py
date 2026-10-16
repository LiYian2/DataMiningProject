"""Broaden the paired-view audit to all86 HAI and225 End variables, normal only."""
import json
import os
from pathlib import Path
import pickle
import sys
import time
import traceback

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from common import ROOT, HERE, write_json, sha
sys.path.insert(0, str(ROOT/'experiments/context'))
from tracking_common import normal_record
from audit_normal import read_features

FIT_END=196608
PERIODS={f'{p}{r}':(r,a,b) for p,a,b in [('validation',198656,231424),('calibration',233472,266240)] for r in (1,2)}
PERIODS['development']=(3,4,124928)


def design(x, indices, columns, lags):
    return np.concatenate([x[indices-lag][:,columns] for lag in lags],axis=1)


def fit_model(hai, end, columns, lags):
    d=len(columns)*len(lags);k=end[1].shape[1]
    sx=np.zeros(d);sy=np.zeros(k);xx=np.zeros((d,d));xy=np.zeros((d,k));n=0
    for r in (1,2):
        for a in range(4,FIT_END,8192):
            idx=np.arange(a,min(a+8192,FIT_END));x=design(hai[r],idx,columns,lags);y=end[r][idx]
            sx+=x.sum(0);sy+=y.sum(0);xx+=x.T@x;xy+=x.T@y;n+=len(x)
    xm,ym=sx/n,sy/n
    coefficient=np.linalg.solve(xx/n-np.outer(xm,xm)+.001*np.eye(d),xy/n-np.outer(xm,ym))
    intercept=ym-xm@coefficient
    assert np.isfinite(coefficient).all() and np.isfinite(intercept).all()
    return coefficient,intercept,n


def main():
    out=ROOT/'results/observability/full-context-information-v1';out.mkdir(parents=True,exist_ok=False)
    for f in ('information.py','information.sbatch','INFORMATION_PROTOCOL.md'):(out/f).write_bytes((HERE/f).read_bytes())
    write_json(out/'status.json',dict(status='RUNNING',job_id=os.environ.get('SLURM_JOB_ID')))
    started=time.perf_counter()
    try:
        h,e,alignment,sources={},{},[],{}
        for r in (1,2,3):
            hf=normal_record(r)
            ef=read_features(ROOT/f'dataset/haiend-23.05/end-train{r}.csv',225)
            assert hf.index.isin(ef.index).all()
            ef=ef.loc[hf.index]
            assert hf.index.equals(ef.index) and len(hf)==len(ef)
            if r==1:hc,ec=list(hf.columns),list(ef.columns)
            else:assert hc==list(hf.columns) and ec==list(ef.columns)
            h[r]=hf.to_numpy(dtype=np.float64);e[r]=ef.to_numpy(dtype=np.float64)
            alignment.append(dict(record=r,points=len(hf),start=str(hf.index[0]),end=str(hf.index[-1])))
            for path in (ROOT/f'dataset/hai-23.05/hai-train{r}.csv',ROOT/f'dataset/haiend-23.05/end-train{r}.csv'):
                sources[str(path.relative_to(ROOT))]=sha(path)
            del hf,ef
        assert alignment[0]['end']<alignment[1]['start']<alignment[1]['end']<alignment[2]['start']
        hs,es=StandardScaler(),StandardScaler()
        for r in (1,2):hs.partial_fit(h[r][:FIT_END]);es.partial_fit(e[r][:FIT_END])
        raw_std=np.sqrt(es.var_)
        for r in (1,2,3):h[r]=hs.transform(h[r]);e[r]=es.transform(e[r])
        with (out/'scalers.pkl').open('wb') as f:pickle.dump(dict(hai=hs,end=es),f)
        original=json.loads((ROOT/'results/relations/normal-data-2021/columns.json').read_text())['all']
        selected=[hc.index(c) for c in original[:29]]
        designs={'selected29':(selected,[0]),'full86':(list(range(86)),[0]),'full86_lag014':(list(range(86)),[0,1,4])}
        fixture=np.arange(100*86).reshape(100,86)
        assert np.array_equal(design(fixture,np.array([20]),[2,5],[0,1,4])[0],fixture[[20,19,16]][:,[2,5]].ravel())
        rows=[];fits=[]
        for mode,(columns,lags) in designs.items():
            coefficient,intercept,n=fit_model(h,e,columns,lags)
            assert n==2*(FIT_END-4)
            np.savez(out/f'{mode}_model.npz',coefficient=coefficient,intercept=intercept,columns=columns,lags=lags)
            fits.append(dict(mode=mode,features=coefficient.shape[0],targets=225,parameters=int(coefficient.size+len(intercept)),fit_examples=n))
            for period,(r,a,b) in PERIODS.items():
                residual_sum=np.zeros(225);sse=np.zeros(225);sy=np.zeros(225);sy2=np.zeros(225);count=0
                for start in range(a,b,8192):
                    idx=np.arange(start,min(start+8192,b));target=e[r][idx]
                    predicted=design(h[r],idx,columns,lags)@coefficient+intercept
                    residual=target-predicted;assert np.isfinite(residual).all()
                    residual_sum+=residual.sum(0);sse+=np.square(residual).sum(0);sy+=target.sum(0);sy2+=np.square(target).sum(0);count+=len(idx)
                mse=sse/count;bias=residual_sum/count;variance=np.maximum(sy2/count-np.square(sy/count),0)
                for j,channel in enumerate(ec):
                    rows.append(dict(mode=mode,period=period,channel=channel,fit_std=float(raw_std[j]),
                        fit_constant=bool(raw_std[j]<=1e-12),previous_selected21=channel in original[29:],
                        normalized_mse=float(mse[j]),target_variance_over_fit_scale=float(variance[j]),
                        residual_variance_over_fit_scale=float(max(0,mse[j]-bias[j]**2)),
                        r2=float(1-mse[j]/variance[j]) if variance[j]>1e-12 else None,
                        bias_fraction=float(bias[j]**2/mse[j]) if mse[j]>1e-20 else 0.,
                        activated_after_fit=bool(raw_std[j]<=1e-12 and (variance[j]>1e-12 or abs(sy[j]/count)>1e-8))))
            print(dict(mode=mode,status='COMPLETED',features=len(columns)*len(lags)),flush=True)
        table=pd.DataFrame(rows);table.to_csv(out/'all_channel_periods.csv',index=False)
        summary=table.groupby(['mode','channel']).agg(fit_constant=('fit_constant','first'),previous_selected21=('previous_selected21','first'),
            defined_periods=('r2','count'),minimum_r2=('r2','min'),median_r2=('r2','median'),
            maximum_bias_fraction=('bias_fraction','max'),minimum_residual_variance=('residual_variance_over_fit_scale','min'),
            activated_after_fit=('activated_after_fit','max')).reset_index()
        summary['predictable_all_periods_99']=(summary.defined_periods==5)&(summary.minimum_r2>=.99)&~summary.fit_constant
        summary['predictable_all_periods_90']=(summary.defined_periods==5)&(summary.minimum_r2>=.90)&~summary.fit_constant
        summary['semantics_verified_for_new_context']=False
        summary.to_csv(out/'all_channel_summary.csv',index=False)
        write_json(out/'manifest.json',dict(fits=fits,alignment=alignment,sources=sources,normal_only=True,
            train4_used=False,attack_data_used=False,channels=dict(hai=hc,end=ec),
            elapsed_seconds=time.perf_counter()-started,source_hashes={f:sha(HERE/f) for f in ('information.py','INFORMATION_PROTOCOL.md')},
            note='Unpredictable does not mean independent, physical, safe-to-use, or useful for anomalies.'))
        write_json(out/'status.json',dict(status='COMPLETED',job_id=os.environ.get('SLURM_JOB_ID')))
    except Exception:
        write_json(out/'status.json',dict(status='FAILED',job_id=os.environ.get('SLURM_JOB_ID'),traceback=traceback.format_exc()))
        raise


if __name__=='__main__':main()
