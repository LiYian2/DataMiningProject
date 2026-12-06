"""Explain fixed failures and audit remaining normal context; never modify a detector."""
import json
import os
import pickle
import sys
import time
import traceback

import numpy as np
import pandas as pd

from common import ROOT, HERE, write_json, sha
sys.path.insert(0,str(ROOT/'experiments/context'))
from tracking_common import normal_record
from audit_normal import read_features


def main():
    out=ROOT/'results/observability/post-audit-v1';out.mkdir(parents=True,exist_ok=False)
    for name in ('post_audit.py','post_audit.sbatch','POST_AUDIT.md'):(out/name).write_bytes((HERE/name).read_bytes())
    write_json(out/'status.json',dict(status='RUNNING',job_id=os.environ.get('SLURM_JOB_ID')))
    begin=time.perf_counter()
    try:
        base=ROOT/'results/observability/swat-cpu-v1'
        checked=ROOT/'results/observability/attack-check-v1/swat-1'
        audit=ROOT/'results/observability/scale-audit-v1/swat'
        columns=json.loads((base/'data_contract.json').read_text())['columns']
        moments=np.load(audit/'validation_second_moments.npz')['pca-q'];scale=np.maximum(moments,1e-12)
        residual=np.load(checked/'pca_residuals.npy',mmap_mode='r')[8:].astype(np.float64)
        labels=np.load(checked/'labels.npy')[8:].astype(bool)
        rows=[]
        for name,mask in [('test_normal',~labels),('test_attack',labels)]:
            e=residual[mask];raw=e**2;norm=raw/scale;winner=norm.argmax(1)
            mean=e.mean(0);mse=raw.mean(0)
            for j,target in enumerate(columns):
                rows.append(dict(stratum=name,target=target,channel=j,points=len(e),validation_second_moment=float(moments[j]),
                    floor_used=bool(moments[j]<1e-12),test_second_moment=float(mse[j]),
                    scaled_energy_fraction=float(norm[:,j].sum()/norm.sum()),
                    raw_energy_fraction=float(raw[:,j].sum()/raw.sum()),
                    max_winner_fraction=float((winner==j).mean()),
                    bias_fraction=float(mean[j]**2/mse[j]) if mse[j]>1e-20 else 0.,mean_residual=float(mean[j])))
        pd.DataFrame(rows).to_csv(out/'swat_all_channel_shift.csv',index=False)
        info=ROOT/'results/observability/full-context-information-v1'
        table=pd.read_csv(info/'all_channel_summary.csv')
        candidates=table.query("mode=='full86' and not fit_constant and not predictable_all_periods_99").channel.tolist()
        assert len(candidates)==19
        periods=[('validation1',1,198656,231424),('validation2',2,198656,231424),
                 ('calibration1',1,233472,266240),('calibration2',2,233472,266240),('development',3,4,124928)]
        frames={}
        for r in (1,2,3):
            hai=normal_record(r);end=read_features(ROOT/f'dataset/haiend-23.05/end-train{r}.csv',225)
            frames[r]=end.loc[hai.index,candidates].to_numpy(dtype=np.float64)
        records=[]
        for period,r,a,b in periods:
            x=frames[r][a:b];centered=x-x.mean(0);var=np.square(centered).mean(0)
            t=np.linspace(-1,1,len(x));slope=t@centered/(t@t)
            detrended=centered-t[:,None]*slope
            for j,channel in enumerate(candidates):
                row=dict(period=period,channel=channel,points=len(x),variance=float(var[j]),
                         detrended_variance_fraction=float(np.square(detrended[:,j]).mean()/var[j]) if var[j]>1e-20 else None)
                for lag in (1,4,32,128):
                    u,v=x[:-lag,j],x[lag:,j];u=u-u.mean();v=v-v.mean()
                    denom=np.sqrt(np.square(u).sum()*np.square(v).sum())
                    row[f'autocorrelation_{lag}']=float(u@v/denom) if denom>1e-20 else None
                records.append(row)
        pd.DataFrame(records).to_csv(out/'all19_context_temporal_structure.csv',index=False)
        write_json(out/'manifest.json',dict(normal_context_candidates=19,no_detector_changes=True,train4_used=False,
             attack_labels_used_only_for_descriptive_strata=True,elapsed_seconds=time.perf_counter()-begin,
             sources={str(p.relative_to(ROOT)):sha(p) for p in (checked/'pca_residuals.npy',checked/'labels.npy',
                       audit/'validation_second_moments.npz',info/'all_channel_summary.csv')},source_sha256=sha(HERE/'post_audit.py')))
        write_json(out/'status.json',dict(status='COMPLETED',job_id=os.environ.get('SLURM_JOB_ID')))
    except Exception:
        write_json(out/'status.json',dict(status='FAILED',job_id=os.environ.get('SLURM_JOB_ID'),traceback=traceback.format_exc()))
        raise


if __name__=='__main__':main()
