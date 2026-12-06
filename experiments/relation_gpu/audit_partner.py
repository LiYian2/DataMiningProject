"""Saved CUDA replay and independent metrics, with no neural retraining."""
import argparse
import json
import time
from pathlib import Path
import numpy as np
import torch
from support import sha, array_sha, read_table, write, verify_source
from runtime import setup
from neural import predict, state_hash
from partner_adapter import P, DATA, Models, data, build_partner, graph
from run_partner import forms, assess
from audit import check_row


def audit(run,out):
    began=time.perf_counter();setup();out.mkdir(parents=True,exist_ok=False)
    manifest=json.loads((run/'manifest.json').read_text())
    assert verify_source('partner')==manifest['source_freeze_sha256']
    for name,digest in manifest['output_sha256'].items():assert sha(run/name)==digest
    hashes=json.loads((run/'data_sha256.json').read_text());limits=json.loads((run/'limits.json').read_text())
    rows=read_table(run/'metrics.csv');training=read_table(run/'training.csv');raw=np.load(run/'scores.npz')
    normal={role:data(role) for role in ['fit','validation','calibration']}
    for role,x in normal.items():assert array_sha(x)==hashes[role]
    clean=data('test');cases={f:DATA.alter(clean.astype(float),f,P['condition']).astype(np.float32) for f in DATA.P['families']}
    for family,x in cases.items():assert array_sha(x)==hashes[family]
    baseline=Models(normal['fit'].astype(float),P['condition']);stored=Models.load(run/'baseline.npz',P['condition'],4)
    for key,value in baseline.state.items():np.testing.assert_array_equal(value,stored.state[key])
    results={}
    for family,x in {'calibration':normal['calibration'],**cases}.items():
        for method,value in baseline.score(x.astype(float)).items():results[family,method,'score']=value
    graphs=json.loads((run/'graphs.json').read_text())
    for arm in P['arms']:
        model=build_partner(arm,P['replicate']);fit=next(r for r in training if r['arm']==arm)
        assert state_hash(model)==fit['initial_state_sha256']
        folder=run/f"fit-{P['replicate']}-{P['condition']}-{arm}"
        assert sha(folder/'checkpoint.pt')==fit['checkpoint_sha256']
        history=read_table(folder/'history.csv');assert len(history)==int(fit['epochs'])
        assert min(history,key=lambda r:float(r['validation_mse']))['epoch']==fit['selected_epoch']
        model.load_state_dict(torch.load(folder/'checkpoint.pt',weights_only=True))
        _,value=predict(model,normal['validation'],P['replicate']+500000)
        assert float(value['time'].mean())==float(fit['validation_mse'])
        np.testing.assert_array_equal(graph(arm,'cpu').numpy(),np.array(graphs[arm]))
        for family,x in {'calibration':normal['calibration'],**cases}.items():
            for form,value in forms(model,x).items():results[family,arm,form]=value
    scores=thresholds=metrics=0
    for (family,method,form),value in results.items():
        np.testing.assert_array_equal(value,raw[f'{family}/{method}/{form}']);scores+=1
        if family=='calibration':
            assert float(np.quantile(value,.95,method='linear'))==limits[method][form];thresholds+=1
        else:
            row=next(r for r in rows if r['family']==family and r['method']==method and r['form']==form)
            check_row(row,results['clean',method,form],value,limits[method][form]);metrics+=1
    numeric=[{**r,'anomalous':r['anomalous']=='True','ap':float(r['ap']) if r['ap'] else None,'alarm_fraction':float(r['alarm_fraction'])} for r in rows]
    assert assess(numeric,training)==json.loads((run/'assessment.json').read_text())
    for name,digest in manifest['output_sha256'].items():assert sha(run/name)==digest
    receipt=dict(status='REPLAY_VERIFIED',input_manifest_sha256=sha(run/'manifest.json'),output_files_hash_verified=len(manifest['output_sha256']),
        data_arrays=len(hashes),baseline_parameter_arrays=len(baseline.state),score_arrays=scores,thresholds=thresholds,metric_rows=metrics,
        checkpoint_replays=len(training),seconds=time.perf_counter()-began,new_neural_fits=0,gpu_inference_used=True,hpc_jobs=0,
        qualification='Same-environment automated GPU replay and independent metric arithmetic, not independent human replication.')
    write(out/'audit.json',receipt);print(receipt)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--run',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();audit(a.run,a.out)
