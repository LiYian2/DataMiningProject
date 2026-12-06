"""Describe saved normal residual level/shape errors; no fitting or new scores."""
import hashlib
import json
from pathlib import Path
import time
import traceback

import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
OUT=ROOT/'results/evidence_paths/path-diagnosis-v1'
PERIODS=('validation1','validation2','calibration1','calibration2','train3')
ARMS=('visible-own','hidden-own','visible-fixed','hidden-fixed')


def sha(path):
    with path.open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()


def write(path,value):
    path.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n')


def main():
    OUT.mkdir(parents=True,exist_ok=False)
    write(OUT/'status.json',dict(status='RUNNING'))
    start=time.perf_counter()
    try:
        freeze=json.loads((HERE/'PATH_DIAGNOSIS_FREEZE.json').read_text())
        for filename,digest in freeze.items():
            assert sha(HERE/filename)==digest
            (OUT/filename).write_bytes((HERE/filename).read_bytes())
        models={arm:ROOT/f'results/evidence_paths/path-{arm}-2021-v1' for arm in ARMS}
        models['loo29-ridge']=ROOT/'results/evidence_paths/path-ridge-v1'
        targets=json.loads((ROOT/'results/relations/normal-data-2021/columns.json').read_text())['targets']
        inputs={};arrays={}
        for model,folder in models.items():
            assert json.loads((folder/'status.json').read_text())['status']=='COMPLETED'
            for filename in ('status.json','manifest.json',*[f'{period}_residuals.npy' for period in PERIODS]):
                path=folder/filename;inputs[str(path.relative_to(ROOT))]=sha(path)
            arrays[model]={period:folder/f'{period}_residuals.npy' for period in PERIODS}
        write(OUT/'input_freeze.json',inputs)
        rows=[];pooled=[];maximum_identity_error=0.
        for model,periods in arrays.items():
            for period,path in periods.items():
                value=np.load(path).reshape(-1,2048,15).astype(np.float64)
                assert np.isfinite(value).all()
                window_mean=value.mean(1)
                mse=np.square(value).mean((0,1))
                level=np.square(window_mean).mean(0)
                dynamic=np.square(value-window_mean[:,None,:]).mean((0,1))
                bias=np.square(window_mean.mean(0))
                varying=np.var(window_mean,axis=0)
                difference=float(np.max(np.abs(mse-level-dynamic)))
                maximum_identity_error=max(maximum_identity_error,difference)
                assert np.allclose(mse,level+dynamic,rtol=1e-12,atol=1e-12)
                assert np.allclose(level,bias+varying,rtol=1e-12,atol=1e-12)
                for j,target in enumerate(targets):
                    rows.append(dict(model=model,period=period,target=target,windows=len(value),
                        mse=float(mse[j]),window_mean_square=float(level[j]),
                        within_window_variance=float(dynamic[j]),global_bias_square=float(bias[j]),
                        between_window_mean_variance=float(varying[j]),
                        window_mean_fraction=float(level[j]/mse[j]) if mse[j]>0 else None))
                pooled.append(dict(model=model,period=period,mse=float(mse.mean()),
                    window_mean_square=float(level.mean()),within_window_variance=float(dynamic.mean()),
                    global_bias_square=float(bias.mean()),between_window_mean_variance=float(varying.mean()),
                    window_mean_fraction=float(level.sum()/mse.sum())))
        pd.DataFrame(rows).to_csv(OUT/'channel_decomposition.csv',index=False)
        pd.DataFrame(pooled).to_csv(OUT/'pooled_decomposition.csv',index=False)
        for path,digest in inputs.items():assert sha(ROOT/path)==digest
        write(OUT/'manifest.json',dict(normal_only=True,attack_data_used=False,train4_used=False,
            training_updates=0,threshold_updates=0,forward_calls=0,
            maximum_decomposition_identity_error=maximum_identity_error,
            source_sha256=freeze,elapsed_seconds=time.perf_counter()-start,
            interpretation='Descriptive error decomposition; level error is consistent with, not proof of, missing context levels.'))
        write(OUT/'status.json',dict(status='COMPLETED'))
        print(pd.DataFrame(pooled).to_string(index=False),flush=True)
    except Exception:
        write(OUT/'status.json',dict(status='FAILED',traceback=traceback.format_exc()))
        raise


if __name__=='__main__':main()
