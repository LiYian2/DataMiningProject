"""Matched 2x2 content/statistics CATCH pilot, normal data only."""
import argparse
import gc
import importlib.util
import json
import os
from pathlib import Path
import resource
import sys
import time
import traceback

import numpy as np
import pandas as pd
import torch

from reference import ROOT, HERE, state_digest
from common import DATA, SPLITS, WIDTH, inputs, load_arrays, period_segments, sha, write_json
from train_catch import backbone_config
from trained_mask import CATCHModel, seed
from trained_mask_model import install_control
from strict_mask_screen import strict_attention
from target_paths import install_target_paths, selected_loss

ARMS = ('visible-own','hidden-own','visible-fixed','hidden-fixed')
spec = importlib.util.spec_from_file_location('observation_common',ROOT/'experiments/observability/common.py')
oc = importlib.util.module_from_spec(spec); spec.loader.exec_module(oc)


def set_selected_targets(model, selected):
    model.revin_layer._target_path_control.set_selected_target(selected)


def build(arm):
    seed(2021)
    model = CATCHModel(backbone_config())
    digest = state_digest(model)
    install_control(model,'frequency')
    model.cuda()
    handles = strict_attention(model)
    content, statistics = arm.split('-')
    install_target_paths(model,content=content,stats=statistics)
    return model, handles, digest


def infer_targets(model, values, rng):
    model.eval(); seed(rng)
    with torch.inference_mode():
        x = torch.from_numpy(np.array(np.broadcast_to(values,(15,)+values.shape),order='C')).cuda()
        selected = torch.arange(15,device='cuda')
        set_selected_targets(model,selected)
        output, frequency, dc = model(x)
        assert torch.isfinite(output).all() and torch.isfinite(frequency).all() and torch.isfinite(dc)
        prediction = output[selected,:,selected].T
        residual = x[0,:,:15]-prediction
        return np.ascontiguousarray(residual.cpu().numpy(),dtype=np.float32)


def infer_period(model, real, noise, r, a, b):
    assert (b-a)%WIDTH==0
    return np.stack([infer_targets(model,inputs(real,noise,'existing',r,slice(s,s+WIDTH)),
                2021+r*100000+s//WIDTH) for s in range(a,b,WIDTH)])


def preflight(out,real,noise):
    rows=[]; initial=None
    x=inputs(real,noise,'existing',1,np.arange(2*WIDTH).reshape(2,WIDTH))
    for arm in ARMS:
        model,handles,digest=build(arm)
        initial=initial or digest; assert digest==initial
        tensor=torch.from_numpy(x).cuda(); js=torch.tensor([0,9],device='cuda')
        set_selected_targets(model,js); model.train(); seed(81021)
        output,frequency,dc=model(tensor)
        loss=selected_loss(output,tensor,js)+.005*dc
        assert torch.isfinite(output).all() and torch.isfinite(loss)
        loss.backward(); norm=torch.nn.utils.clip_grad_norm_(model.parameters(),float('inf'),error_if_nonfinite=True)
        model.zero_grad(set_to_none=True);model.eval()
        with torch.inference_mode():
            seed(81022); set_selected_targets(model,js); clean=model(tensor)[0]
            changed=tensor.clone(); changed[torch.arange(2,device='cuda'),:,js]+=3
            seed(81022); set_selected_targets(model,js); altered=model(changed)[0]
            prediction_delta=(altered-clean)[torch.arange(2,device='cuda'),:,js]
            actual_delta=(changed-tensor)[torch.arange(2,device='cuda'),:,js]
            residual_delta=actual_delta-prediction_delta
            row=dict(arm=arm,parameters=sum(p.numel() for p in model.parameters()),
                gradient_norm=float(norm),loss=float(loss),initial_state_sha256=digest,
                full_shift_prediction_delta_mean=float(prediction_delta.mean()),
                full_shift_residual_delta_max=float(residual_delta.abs().max()))
            if arm.endswith('own'): assert row['full_shift_residual_delta_max']<5e-4
            if arm=='hidden-fixed':
                assert torch.equal(altered,clean)
                assert torch.equal(residual_delta,actual_delta)
            if arm=='visible-own':
                # Remove only this adapter; ordinary CATCH same parameters/RNG.
                adapted=model.revin_layer.forward
                model.revin_layer.forward=model.revin_layer._target_path_control._original_forward
                seed(81022); ordinary=model(tensor)[0]
                assert torch.equal(clean,ordinary)
                model.revin_layer.forward=adapted
                row['ordinary_forward_exact']=True
        rows.append(row);write_json(out/'checks.json',rows)
        for h in handles:h.remove()
        del model,tensor,output,frequency,dc,loss,norm,clean,altered,changed
        gc.collect();torch.cuda.empty_cache()
    assert len({r['parameters'] for r in rows})==1


def evaluate(model,real,noise,out,arm):
    normal={}; rows=[]; channels=[]
    names=json.loads((DATA/'columns.json').read_text())['targets']
    begin=time.perf_counter()
    for role,r,a,b in period_segments(real):
        error=infer_period(model,real,noise,r,a,b)
        np.save(out/f'{role}_residuals.npy',error)
        normal[role]=np.square(error.reshape(-1,15).astype(np.float64)).mean(1)
        for j,name in enumerate(names):
            value=error[:,:,j].astype(np.float64)
            channels.append(dict(period=role,target=name,mse=float(np.square(value).mean()),bias=float(value.mean())))
    threshold=float(np.quantile(np.r_[normal['calibration1'],normal['calibration2']],.99))
    write_json(out/'thresholds.json',dict(time=threshold))
    for role,score in normal.items():
        np.save(out/f'{role}_time_scores.npy',score)
        alarm=score>threshold
        rows.append(dict(arm=arm,period=role,points=len(score),mean_score=float(score.mean()),
            normal_fpr=float(alarm.mean()),threshold=threshold,
            alarm_episodes_per_hour=float(np.diff(np.r_[False,alarm].astype(int)).clip(0).sum()/(len(score)/3600))))
    pd.DataFrame(rows).to_csv(out/'normal_scores.csv',index=False)
    pd.DataFrame(channels).to_csv(out/'channel_mse.csv',index=False)
    write_json(out/'inference_cost.json',dict(normal_seconds=time.perf_counter()-begin,
        input_window_equivalents_per_scored_window=15))
    # Checkpoint reload plus full validation replay uses precisely the same shape/RNG.
    model.load_state_dict(torch.load(out/'checkpoint.pt',map_location='cpu',weights_only=True))
    replay=infer_period(model,real,noise,1,*SPLITS['validation'])
    expected=np.load(out/'validation1_residuals.npy')
    assert np.array_equal(replay,expected)
    write_json(out/'replay.json',dict(validation1_exact=True))
    source=ROOT/'results/observability/hai-cpu-v1'
    specs=json.loads((source/'case_specs.json').read_text())
    vectors=dict(np.load(source/'directions.npz'))
    cases=[];responses=[];cache={}
    for s in specs:
        start=s['absolute_start']; x=inputs(real,noise,'existing',3,slice(start,start+WIDTH))
        rng=2021+300000+start//WIDTH
        if start not in cache:cache[start]=infer_targets(model,x,rng).astype(np.float64)
        clean=cache[start];changed=x.copy()
        a=(WIDTH-s['duration'])//2;b=a+s['duration']
        changed[a:b,:15]+=(s['sign']*3*oc.shape(s['pattern'])[:,None]*vectors[s['direction']]).astype(np.float32)
        actual=infer_targets(model,changed,rng).astype(np.float64)
        energy=np.square(actual[a:b+oc.HISTORY]); clean_energy=np.square(clean[a:b+oc.HISTORY])
        cases.extend(oc.case_metrics({arm:energy.mean(1)},{arm:energy},{arm:clean_energy.mean(1)},
            {arm:threshold},s,s['duration']))
        response=actual[a:b]-clean[a:b]; delta=changed[a:b,:15].astype(np.float64)-x[a:b,:15]
        target=s['channel']; total_delta=float(np.square(delta).sum())
        target_response=float(np.square(response[:,target]).sum()) if target is not None else None
        responses.append(dict(case_id=s['case_id'],arm=arm,
            response_energy_ratio=float(np.square(response).sum()/np.square(delta).sum()),
            selected_target_response_ratio=target_response/total_delta if target is not None else None,
            other_targets_response_ratio=float((np.square(response).sum()-target_response)/total_delta) if target is not None else None,
            interior132_response_energy_ratio=float(np.square(response[132:]).sum()/np.square(delta[132:]).sum()) if s['duration']>132 else None))
        if s['case_id']%200==0:print('ATLAS',arm,s['case_id'],flush=True)
    pd.DataFrame(cases).to_csv(out/'cases.csv',index=False)
    pd.DataFrame(responses).to_csv(out/'responses.csv',index=False)


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--arm',choices=ARMS)
    parser.add_argument('--preflight',action='store_true');args=parser.parse_args()
    assert args.preflight != bool(args.arm)
    out=ROOT/'results/evidence_paths'/('paths-preflight-v1' if args.preflight else f'path-{args.arm}-2021-v1')
    out.mkdir(parents=True,exist_ok=False)
    files=('path_pilot.py','target_paths.py','PATH_PROTOCOL.md','reference.py','run.sh')
    for n in files:(out/n).write_bytes((HERE/n).read_bytes())
    write_json(out/'status.json',dict(status='RUNNING',host=os.uname().nodename))
    model=optimizer=batch=before_rng=None;begin=time.perf_counter()
    try:
        torch.set_num_threads(4);torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
        real,noise=load_arrays()
        if args.preflight:
            preflight(out,real,noise)
            write_json(out/'status.json',dict(status='COMPLETED'));return
        check=ROOT/'results/evidence_paths/paths-preflight-v1'
        assert json.loads((check/'status.json').read_text())['status']=='COMPLETED'
        for n in files:assert sha(check/n)==sha(HERE/n)
        model,handles,digest=build(args.arm)
        main_params=[p for n,p in model.named_parameters() if 'mask_generator' not in n]
        optimizer=torch.optim.Adam([dict(params=main_params,lr=1e-4),dict(params=model.mask_generator.parameters(),lr=1e-5)])
        starts=np.arange(0,SPLITS['fit'][1]-WIDTH+1,128)
        pairs=np.concatenate([np.c_[np.full(len(starts),r),starts] for r in (1,2)])
        np.save(out/'training_windows.npy',pairs)
        history=[];best=float('inf');best_epoch=None;updates=0
        for epoch in range(12):
            tick=time.perf_counter(); order=np.random.default_rng(2021+epoch).permutation(len(pairs))
            selected=np.arange(len(order))%15
            np.savez(out/f'epoch{epoch+1}_order.npz',order=order,selected_targets=selected)
            losses=[]
            for step,offset in enumerate(range(0,len(order),32)):
                model.train(); block=[inputs(real,noise,'existing',int(r),slice(int(a),int(a)+WIDTH)) for r,a in pairs[order[offset:offset+32]]]
                batch=torch.from_numpy(np.stack(block)).cuda();js=torch.as_tensor(selected[offset:offset+32],device='cuda')
                set_selected_targets(model,js);seed(2021+epoch*100000+step)
                before_rng=dict(cpu=torch.get_rng_state(),cuda=torch.cuda.get_rng_state_all(),selected_targets=js)
                optimizer.zero_grad(set_to_none=True);output,frequency,dc=model(batch)
                assert torch.isfinite(output).all() and torch.isfinite(frequency).all() and torch.isfinite(dc)
                rec=selected_loss(output,batch,js);loss=rec+.005*dc
                assert torch.isfinite(loss);loss.backward()
                norm=torch.nn.utils.clip_grad_norm_(model.parameters(),float('inf'),error_if_nonfinite=True)
                optimizer.step();updates+=1
                losses.append([float(loss.detach()),float(rec.detach()),float(dc.detach()),float(norm)])
                del output,frequency,dc,rec,loss,norm
            values=[float(np.square(infer_period(model,real,noise,r,*SPLITS['validation']).astype(np.float64)).mean()) for r in (1,2)]
            validation=float(np.mean(values));assert np.isfinite(validation)
            history.append(dict(epoch=epoch+1,updates=updates,training_loss=float(np.mean(losses,axis=0)[0]),
                target_loss=float(np.mean(losses,axis=0)[1]),contrastive_loss=float(np.mean(losses,axis=0)[2]),
                maximum_gradient_norm=float(np.max(losses,axis=0)[3]),validation1_mse=values[0],validation2_mse=values[1],
                validation_mse=validation,epoch_seconds=time.perf_counter()-tick))
            if validation<best:
                best=validation;best_epoch=epoch+1;torch.save(model.state_dict(),out/'checkpoint.pt')
            write_json(out/'training.json',history);print(args.arm,history[-1],flush=True)
        assert updates==1152
        fit_seconds=time.perf_counter()-begin
        del optimizer;optimizer=None;model.zero_grad(set_to_none=True)
        model.load_state_dict(torch.load(out/'checkpoint.pt',map_location='cpu',weights_only=True))
        evaluate(model,real,noise,out,args.arm)
        write_json(out/'manifest.json',dict(arm=args.arm,seed=2021,initial_state_sha256=digest,
            parameters=sum(p.numel() for p in model.parameters()),updates=updates,best_epoch=best_epoch,
            best_validation_mse=best,fit_seconds=fit_seconds,elapsed_seconds=time.perf_counter()-begin,
            peak_gpu_allocated_bytes=torch.cuda.max_memory_allocated(),max_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            gpu=torch.cuda.get_device_name(0),torch_version=torch.__version__,python_version=sys.version,
            checkpoint_sha256=sha(out/'checkpoint.pt'),source_hashes={n:sha(HERE/n) for n in files},
            case_specs_sha256=sha(ROOT/'results/observability/hai-cpu-v1/case_specs.json'),
            directions_sha256=sha(ROOT/'results/observability/hai-cpu-v1/directions.npz'),
            attack_data_used=False,train4_used=False))
        for h in handles:h.remove()
        write_json(out/'status.json',dict(status='COMPLETED'))
    except Exception:
        write_json(out/'status.json',dict(status='FAILED',traceback=traceback.format_exc()))
        if model is not None:
            torch.save(dict(model=model.state_dict(),optimizer=optimizer.state_dict() if optimizer else None,
                batch=batch,pre_forward_rng=before_rng),out/'failure_state.pt')
        raise


if __name__=='__main__':main()
