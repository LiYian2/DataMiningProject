"""One fixed normal-reference channel-tail score on saved CATCH/PCA residuals."""
import json
import os
from pathlib import Path
import pickle
import sys
import time
import traceback
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'experiments/swat'))
from run import metrics, write_json, sha256
from stable_mask import install_stable_mask
from provenance import read_provenance
from ts_benchmark.baselines.catch.models.CATCH_model import CATCHModel
from ts_benchmark.baselines.utils import anomaly_detection_data_provider
from ts_benchmark.utils.random_utils import fix_random_seed
from expanded import read_features
from diagnose_expanded import coverage

SOURCE=ROOT/'results/hai/expanded-2021'
OUT=ROOT/'results/hai/channel-tail-2021'
N=53248
HALF=26624


def read_json(path):
    return json.loads(path.read_text())


def catch_residuals(frame,scaler,model,config):
    scaled=pd.DataFrame(scaler.transform(frame),columns=frame.columns)
    loader=anomaly_detection_data_provider(scaled,config.batch_size,config.seq_len,1,'thre')
    residuals=[];scores=[]
    with torch.no_grad():
        for x,_ in loader:
            x=x.float().cuda()
            prediction,_,_=model(x)
            residual=(x-prediction).square()
            assert torch.isfinite(residual).all()
            residuals.append(residual.cpu().numpy().reshape(-1,frame.shape[1]))
            scores.append(residual.mean(-1).cpu().numpy().reshape(-1))
    return np.concatenate(residuals),np.concatenate(scores)


def pca_residuals(frame,saved):
    x=saved['scaler'].transform(frame)
    estimate=saved['model'].inverse_transform(saved['model'].transform(x))
    return (x-estimate)**2


def channel_tail(reference,values):
    n=len(reference)
    total=np.zeros(len(values),dtype=np.float64)
    for j in range(reference.shape[1]):
        ordered=np.sort(reference[:,j])
        ranks=np.searchsorted(ordered,values[:,j],side='left')
        total-=np.log((n+1-ranks)/(n+1))
    return total/reference.shape[1]


def main():
    OUT.mkdir(exist_ok=False)
    write_json(OUT/'status.json',{'status':'RUNNING','job_id':os.environ.get('SLURM_JOB_ID')})
    try:
        assert torch.cuda.is_available()
        torch.set_num_threads(int(os.environ.get('SLURM_CPUS_PER_TASK',4)))
        fix_random_seed(2021)
        provenance=read_provenance()
        train,_=read_features(ROOT/'dataset/hai-23.05/hai-train1.csv',266240)
        test,_=read_features(ROOT/'dataset/hai-23.05/hai-test1.csv')
        cal=train.iloc[212992:266240]
        config=SimpleNamespace(**read_json(SOURCE/'catch-score/metadata.json')['hyperparameters'])
        assert config.score_lambda==0
        model=CATCHModel(config).cuda().eval()
        install_stable_mask(model.mask_generator)
        model.load_state_dict(torch.load(SOURCE/'catch-score/checkpoint.pt',map_location='cpu',weights_only=True))
        with (SOURCE/'catch-score/scaler.pkl').open('rb') as stream:scaler=pickle.load(stream)
        rng=torch.load(SOURCE/'catch-score/inference_rng.pt',map_location='cpu',weights_only=True)
        torch.set_rng_state(rng['cpu']);torch.cuda.set_rng_state_all(rng['cuda'])
        start=time.perf_counter()
        test_res,test_score=catch_residuals(test,scaler,model,config)
        cal_res,cal_score=catch_residuals(cal,scaler,model,config)
        inference_seconds=time.perf_counter()-start
        replay={}
        for part,score in [('test',test_score),('calibration',cal_score)]:
            expected=np.load(SOURCE/f'catch-score/{part}_scores.npy')
            assert expected.shape==score.shape
            replay[part]={'max_absolute_difference':float(np.abs(expected-score).max()),
                          'mean_absolute_difference':float(np.abs(expected-score).mean()),
                          'close':bool(np.allclose(expected,score,atol=1e-5,rtol=1e-4))}
        write_json(OUT/'replay.json',replay)
        assert all(item['close'] for item in replay.values()), 'Replay mismatch: retain evidence and stop'
        assert len(test_res)==N and len(cal_res)==2*HALF
        residuals={'catch-score':(test_res,cal_res)}
        del model
        with (SOURCE/'pca/model.pkl').open('rb') as stream: saved=pickle.load(stream)
        residuals['pca']=(pca_residuals(test.iloc[:N],saved),pca_residuals(cal,saved))
        score_rows=[]
        for name,(test_res,cal_res) in residuals.items():
            np.save(OUT/f'{name}_test_residuals.npy',test_res)
            np.save(OUT/f'{name}_calibration_residuals.npy',cal_res)
            reference=cal_res[:HALF]
            begin=time.perf_counter()
            transformed_test=channel_tail(reference,test_res)
            transformed_cal=channel_tail(reference,cal_res[HALF:])
            transform_seconds=time.perf_counter()-begin
            original_test=np.load(SOURCE/f'{name}/test_scores.npy')[:N]
            original_cal=np.load(SOURCE/f'{name}/calibration_scores.npy')[HALF:]
            assert np.allclose(test_res.mean(-1),original_test,rtol=1e-4,atol=1e-5)
            for variant,t,c in [('original',original_test,original_cal),('channel-tail',transformed_test,transformed_cal)]:
                assert np.isfinite(t).all() and np.isfinite(c).all()
                threshold=float(np.quantile(c,.99))
                key=name+'-'+variant
                np.save(OUT/f'{key}_test_scores.npy',t)
                np.save(OUT/f'{key}_threshold_scores.npy',c)
                score_rows.append((key,t,c,threshold,transform_seconds if variant=='channel-tail' else 0))
        # All transformations/thresholds are fixed before labels are loaded.
        labels=np.load(SOURCE/'labels.npy')
        rows=[];events=[]
        for name,t,c,threshold,seconds in score_rows:
            pred=t>threshold
            result=metrics(labels,t,pred)
            event=coverage(labels,pred,name)
            result.update(model=name,threshold=threshold,normal_calibration_fpr=float((c>threshold).mean()),
                          macro_event_coverage=float(np.mean([row['coverage'] for row in event])),
                          median_event_coverage=float(np.median([row['coverage'] for row in event])),
                          transform_seconds=seconds)
            rows.append(result);events.extend(event)
        pd.DataFrame(rows).to_csv(OUT/'summary.csv',index=False)
        pd.DataFrame(events).to_csv(OUT/'events.csv',index=False)
        channel_rows=[]
        for name,(t,c) in residuals.items():
            for j,col in enumerate(test.columns):
                channel_rows.append({'model':name,'channel':col,
                    'reference_q99':float(np.quantile(c[:HALF,j],.99)),
                    'mean_reference_residual':float(c[:HALF,j].mean()),
                    'mean_normal_test_residual':float(t[labels==0,j].mean()),
                    'mean_anomaly_test_residual':float(t[labels==1,j].mean())})
        pd.DataFrame(channel_rows).to_csv(OUT/'channel_diagnostics.csv',index=False)
        write_json(OUT/'manifest.json',{'source':str(SOURCE),'seed':2021,'test2_used':False,
             'gpu':torch.cuda.get_device_name(0),'checkpoint_sha256':sha256(SOURCE/'catch-score/checkpoint.pt'),
             'upstream_commit':provenance['commit'],'catch_export_seconds':inference_seconds,
             'reference_points':HALF,'threshold_points':HALF,'evaluation_points':N,
             'note':'One fixed scoring candidate applied to both models. No retraining, label tuning or channel selection.'})
        for p in (Path(__file__),Path(__file__).with_name('RESIDUAL_PROTOCOL.md')):
            (OUT/p.name).write_text(p.read_text())
        write_json(OUT/'status.json',{'status':'COMPLETED','job_id':os.environ.get('SLURM_JOB_ID')})
        print(pd.DataFrame(rows).to_string(index=False),flush=True)
    except Exception:
        write_json(OUT/'status.json',{'status':'FAILED','traceback':traceback.format_exc()})
        raise


if __name__=='__main__':main()
