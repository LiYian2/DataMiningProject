"""Normal-only context provenance, redundancy and expanded split preparation."""
import ast
import json
import os
from pathlib import Path
import pickle
import re
import time
import traceback

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

from common import ROOT,CONTEXT,DATA,SPLITS,paired_normal,sha,write_json

HERE=Path(__file__).parent


def provenance(cfg):
    edges={}
    for path in sorted((CONTEXT/'graph_metadata').glob('dcs_*.json')):
        graph=ast.literal_eval(path.read_text())
        for edge in graph['links']:
            key=(edge['source'],edge['target'],edge['label'])
            edges.setdefault(key,set()).add(path.name)
    rows=[]
    for channel in cfg['extra_context']:
        node=channel.split('-')[0]
        parents=[f'{a}:{label}' for a,b,label in edges if b==node]
        outputs=[f'{b}:{label}' for a,b,label in edges if a==node]
        seen=set(); stack=[node]; boundaries=set(); alarms=set()
        while stack:
            current=stack.pop()
            if current in seen: continue
            seen.add(current)
            for a,b,label in edges:
                if b!=current: continue
                if re.search(r'LSH|LSL|HH|DEV|MIS|^DQ0',label): alarms.add(label)
                if re.fullmatch(r'\d+\.\d+',a): stack.append(a)
                else: boundaries.add(a)
        rows.append({'channel':channel,'node':node,'direct_inputs':';'.join(sorted(parents)),
                     'direct_outputs':';'.join(sorted(outputs)),
                     'upstream_boundaries':';'.join(sorted(boundaries)),
                     'explicit_alarm_or_deviation_upstream':';'.join(sorted(alarms)),
                     'block_formula_or_units_certified':False,
                     'scope':'Data-flow provenance only; boundary traversal stopped, no physical feedback traversal.'})
    frame=pd.DataFrame(rows)
    assert frame.direct_inputs.ne('').all() and len(frame)==21
    frame.to_csv(DATA/'feature_provenance.csv',index=False)
    write_json(DATA/'graph_hashes.json',{p.name:sha(p) for p in (CONTEXT/'graph_metadata').glob('dcs_*.json')})


def predictor_inputs(data,a,b,lags,step=1):
    indices=np.arange(a+32,b,step)
    return np.concatenate([data[indices-lag,:29] for lag in lags],axis=1),data[indices,29:]


def main():
    DATA.mkdir(parents=True,exist_ok=False)
    for name in ['prepare.py','common.py','PROTOCOL.md']:
        (DATA/name).write_bytes((HERE/name).read_bytes())
    write_json(DATA/'status.json',{'status':'RUNNING','job_id':os.environ.get('SLURM_JOB_ID')})
    try:
        start=time.perf_counter()
        cfg=json.loads((CONTEXT/'pilot_config.json').read_text())
        provenance(cfg)
        raw={}; descriptions=[]; hashes={}
        for record in (1,2,3):
            hai,end=paired_normal(record)
            frame=pd.concat([hai[cfg['targets']+cfg['existing_context']],end[cfg['extra_context']]],axis=1)
            assert frame.shape[1]==50 and frame.columns.is_unique
            raw[record]=frame
            descriptions.append({'record':record,'rows':len(frame),'start':str(frame.index[0]),'end':str(frame.index[-1])})
            for view,name in [('hai','hai'),('haiend','end')]:
                path=ROOT/f'dataset/{view}-23.05/{name}-train{record}.csv'
                hashes[str(path.relative_to(ROOT))]=sha(path)
        fit=pd.concat([raw[i].iloc[:SPLITS['fit'][1]] for i in (1,2)])
        scaler=StandardScaler().fit(fit)
        assert np.isfinite(scaler.scale_).all() and (scaler.scale_>0).all()
        with (DATA/'scaler.pkl').open('xb') as stream: pickle.dump(scaler,stream)
        columns=list(fit.columns)
        write_json(DATA/'columns.json',{'all':columns,'targets':cfg['targets'],'base':cfg['targets']+cfg['existing_context'],
                    'extra':cfg['extra_context'],'duplicate_target_indices':(np.arange(21)%15).tolist()})
        scaled={i:scaler.transform(frame) for i,frame in raw.items()}
        for record,x in scaled.items():
            np.save(DATA/f'train{record}_real.npy',x.astype(np.float32))
            noise=np.random.default_rng(2021+record*10000).standard_normal((len(x),21)).astype(np.float32)
            np.save(DATA/f'train{record}_noise.npy',noise)
        stats=[]
        for record,frame in raw.items():
            regions=list(SPLITS.items()) if record in (1,2) else [('train3',(0,len(frame)))]
            for role,(a,b) in regions:
                block=frame.iloc[a:b]
                for j,name in enumerate(columns):
                    stats.append({'record':record,'role':role,'channel':name,'unique_values':int(block[name].nunique()),
                                  'raw_std':float(block[name].std(ddof=0)),'fit_scale':float(scaler.scale_[j]),
                                  'mean_in_fit_sd':float(scaled[record][a:b,j].mean())})
        pd.DataFrame(stats).to_csv(DATA/'normal_feature_stats.csv',index=False)
        results=[]; models={}
        for label,lags in [('current',[0]),('current_and_history',[0,1,8,32])]:
            pieces=[predictor_inputs(scaled[i],*SPLITS['fit'],lags,step=8) for i in (1,2)]
            x=np.concatenate([v[0] for v in pieces]); y=np.concatenate([v[1] for v in pieces])
            estimator=Ridge(alpha=1).fit(x,y); models[label]=estimator
            for record in (1,2,3):
                regions=[('validation',SPLITS['validation']),('calibration',SPLITS['calibration'])] if record in (1,2) else [('train3',(0,len(scaled[3])))]
                for role,(a,b) in regions:
                    ex,ey=predictor_inputs(scaled[record],a,b,lags)
                    prediction=estimator.predict(ex)
                    mse=np.square(prediction-ey).mean(0); variance=ey.var(0)
                    for j,name in enumerate(cfg['extra_context']):
                        results.append({'model':label,'record':record,'role':role,'channel':name,
                            'input_dimensions':len(lags)*29,'fit_sampled_rows':len(y),'evaluation_rows':len(ey),
                            'rmse_in_fit_sd':float(np.sqrt(mse[j])),
                            'r2':float(1-mse[j]/variance[j]) if variance[j]>1e-12 else None})
        pd.DataFrame(results).to_csv(DATA/'context_redundancy.csv',index=False)
        with (DATA/'redundancy_models.pkl').open('xb') as stream: pickle.dump(models,stream)
        write_json(DATA/'manifest.json',{'records':descriptions,'source_sha256':hashes,'splits':SPLITS,
            'fit_points':len(fit),'validation_points':65536,'calibration_points':65536,
            'scaler_sha256':sha(DATA/'scaler.pkl'),'protocol_sha256':sha(HERE/'PROTOCOL.md'),
            'all_inputs':50,'target_count':15,'extra_count':21,'fit_constant_columns':fit.nunique()[fit.nunique()==1].index.tolist(),
            'normal_only':True,'train4_used':False,'elapsed_seconds':time.perf_counter()-start})
        write_json(DATA/'status.json',{'status':'COMPLETED','job_id':os.environ.get('SLURM_JOB_ID')})
        print('Prepared all normal segments and21 context provenance/redundancy rows per comparison.',flush=True)
    except Exception:
        write_json(DATA/'status.json',{'status':'FAILED','traceback':traceback.format_exc()})
        raise


if __name__=='__main__': main()
