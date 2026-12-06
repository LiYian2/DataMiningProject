"""Matched50-input CATCH context controls; training and checks use normal data only."""
import argparse
import gc
import json
import os
from pathlib import Path
import time
import traceback
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch

from common import ROOT,CONTEXT,DATA,MODES,SPLITS,WIDTH,inputs,load_arrays,period_segments,sha,write_json
from trained_mask import initial_model,infer,seed,target_loss
from strict_mask_screen import strict_attention
from scoring_ablation import frequency_energy

HERE=Path(__file__).parent
OUT=ROOT/'results/relations/catch-context-2021'
PREFLIGHT=ROOT/'results/relations/catch-context-preflight-2021'


def backbone_config():
    values=json.loads((ROOT/'results/context/trained-mask-screen-2021/backbone_config.json').read_text())
    values.update(c_in=50,enc_in=50,dec_in=50,c_out=50,num_epochs=12,batch_size=32)
    return SimpleNamespace(**values)


def checks(config,real,noise,out):
    model,digest=initial_model(config,'frequency')
    handles=strict_attention(model)
    masses=[]
    for attention,_ in model.frequency_transformer.transformer.layers:
        handles.append(attention.fn.register_forward_hook(lambda module,args,result:
            masses.append(float((result[1]*(model.mask_generator.last_mask[:,None]==0)).sum(-1).max().detach()))))
    checks=[]; post_rng=None
    indices=np.arange(2*WIDTH).reshape(2,WIDTH)
    for mode in MODES:
        x=inputs(real,noise,mode,1,indices)
        if mode=='existing': assert np.all(x[:,:,29:]==0)
        if mode=='duplicate': assert np.array_equal(x[:,:,29:],x[:,:,np.arange(21)%15])
        tensor=torch.from_numpy(x).cuda();model.train();model.zero_grad(set_to_none=True);seed(2021)
        output,frequency,dc=model(tensor)
        assert torch.isfinite(output).all() and torch.isfinite(frequency).all() and torch.isfinite(dc)
        changed=output.detach().clone();changed[:,:,15:]+=100
        assert torch.equal(target_loss(output.detach(),tensor),target_loss(changed,tensor))
        state=torch.cuda.get_rng_state()
        if post_rng is None: post_rng=state
        else: assert torch.equal(state,post_rng)
        loss=target_loss(output,tensor)+config.dc_lambda*dc;loss.backward()
        norm=torch.nn.utils.clip_grad_norm_(model.parameters(),float('inf'),error_if_nonfinite=True)
        assert max(masses)==0
        checks.append({'mode':mode,'loss':float(loss.detach()),'gradient_norm':float(norm),
            'blocked_attention_mass_max':max(masses),'parameters':sum(p.numel() for p in model.parameters())})
    write_json(out/'checks.json',{'variants':checks,'initial_state_sha256':digest,'matching_rng':True,
        'gpu':torch.cuda.get_device_name(0),'peak_gpu_allocated_bytes':torch.cuda.max_memory_allocated()})
    for handle in handles: handle.remove()
    del model,tensor,output,frequency,dc,loss,norm;gc.collect();torch.cuda.empty_cache()
    return digest


def residuals_for(model,real,noise,mode,record,a,b):
    blocks=[]
    assert (b-a)%WIDTH==0
    for start in range(a,b,WIDTH):
        x=inputs(real,noise,mode,record,slice(start,start+WIDTH))
        error,_,_=infer(model,x,2021+record*100000+start//WIDTH)
        blocks.append(error)
    return np.ascontiguousarray(np.stack(blocks),dtype=np.float32)


def energies(residual):
    value=residual.astype(np.float64).reshape(-1,15)
    time_energy=np.square(value)
    freq,_=frequency_energy(value)
    return {'time':time_energy,'frequency':freq,'joint':time_energy+.05*freq}


def evaluate(model,real,noise,mode,folder):
    errors={}
    for role,record,a,b in period_segments(real):
        errors[role]=residuals_for(model,real,noise,mode,record,a,b)
        np.save(folder/f'{role}_residuals.npy',errors[role])
    scores={role:{form:energy.mean(1) for form,energy in energies(error).items()} for role,error in errors.items()}
    limits={form:float(np.quantile(np.r_[scores['calibration1'][form],scores['calibration2'][form]],.99))
            for form in ('time','frequency','joint')}
    rows=[]
    for role,forms in scores.items():
        for form,score in forms.items():
            alarm=score>limits[form]
            rows.append({'model':mode,'period':role,'scoring':form,'points':len(score),'threshold':limits[form],
                'normal_fpr':float(alarm.mean()),'mean_score':float(score.mean()),
                'alarm_episodes_per_hour':int(np.maximum(np.diff(np.r_[False,alarm].astype(int)),0).sum())/(len(score)/3600)})
            np.save(folder/f'{role}_{form}_scores.npy',score)
    pd.DataFrame(rows).to_csv(folder/'normal_scores.csv',index=False)
    write_json(folder/'thresholds.json',limits)
    targets=json.loads((DATA/'columns.json').read_text())['targets']
    pd.DataFrame([{'period':role,'target':name,'mse':float(np.square(error.astype(np.float64)).mean((0,1))[j])}
                  for role,error in errors.items() for j,name in enumerate(targets)]).to_csv(folder/'channel_mse.csv',index=False)
    # Predetermined partial shifts use the identical background window and RNG.
    selected=np.linspace(0,len(errors['train3'])-1,8,dtype=int)
    cases=[]; mismatch=[]
    import pickle
    with (DATA/'scaler.pkl').open('rb') as stream: scaler=pickle.load(stream)
    for k,window in enumerate(selected):
        a=int(window*WIDTH); x=inputs(real,noise,mode,3,slice(a,a+WIDTH))
        baseline=errors['train3'][window].astype(np.float64)
        lo=(WIDTH-128)//2; hi=lo+128
        clean_alarm=np.square(baseline[lo:hi]).mean(1)>limits['time']
        for channel,name in enumerate(targets):
            for sign in (-1,1):
                changed=x.copy();changed[lo:hi,channel]+=sign*3
                if mode=='duplicate':changed[:,29:]=changed[:,np.arange(21)%15]
                shifted,_,_=infer(model,changed,2021+300000+int(window))
                energy=np.square(shifted[lo:hi]);alarm=energy.mean(1)>limits['time']
                rank=np.argsort(-energy.mean(0),kind='stable')
                raw=changed[lo:hi,channel]*scaler.scale_[channel]+scaler.mean_[channel]
                cases.append({'mode':mode,'window':int(window),'target':name,'sign':sign,
                    'coverage':float(alarm.mean()),'preexisting_alarm_coverage':float(clean_alarm.mean()),
                    'new_alarm_coverage':float((alarm&~clean_alarm).mean()),'hit':bool(alarm.any()),
                    'target_hit1':bool(rank[0]==channel),'target_hit3':bool(channel in rank[:3]),
                    'joint_hit1':bool(alarm.any() and rank[0]==channel),'joint_hit3':bool(alarm.any() and channel in rank[:3]),
                    'out_of_valve_bounds_fraction':float(((raw<0)|(raw>100)).mean()) if name.endswith('Z') and 'CV' in name else None})
        if mode=='real':
            other=int(selected[(k+1)%len(selected)])
            changed=x.copy();changed[:,29:]=real[3][other*WIDTH:(other+1)*WIDTH,29:]
            shifted,_,_=infer(model,changed,2021+300000+int(window))
            mismatch.append({'window':int(window),'replacement_window':other,
                'normal_alarm_fraction':float((np.square(baseline).mean(1)>limits['time']).mean()),
                'context_swap_alarm_fraction':float((np.square(shifted).mean(1)>limits['time']).mean()),
                'residual_rms_change':float(np.sqrt(np.square(shifted-baseline).mean()))})
    table=pd.DataFrame(cases);table.to_csv(folder/'partial_shift_cases.csv',index=False)
    table.groupby('mode').agg(cases=('hit','size'),coverage=('coverage','mean'),new_coverage=('new_alarm_coverage','mean'),
        hit1=('target_hit1','mean'),joint1=('joint_hit1','mean')).to_csv(folder/'partial_shift_summary.csv')
    if mismatch:pd.DataFrame(mismatch).to_csv(folder/'context_mismatch.csv',index=False)
    return rows


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--preflight',action='store_true');args=parser.parse_args()
    out=PREFLIGHT if args.preflight else OUT
    out.mkdir(parents=True,exist_ok=False)
    for name in ['train_catch.py','common.py','PROTOCOL.md']:(out/name).write_bytes((HERE/name).read_bytes())
    write_json(out/'status.json',{'status':'RUNNING','job_id':os.environ.get('SLURM_JOB_ID')})
    model=optimizer=batch=before_rng=None
    try:
        torch.set_num_threads(4);torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
        config=backbone_config();real,noise=load_arrays()
        write_json(out/'backbone_config.json',vars(config))
        if args.preflight:
            checks(config,real,noise,out)
            write_json(out/'status.json',{'status':'COMPLETED','job_id':os.environ.get('SLURM_JOB_ID')});return
        assert json.loads((PREFLIGHT/'status.json').read_text())['status']=='COMPLETED'
        expected=json.loads((PREFLIGHT/'checks.json').read_text())['initial_state_sha256']
        starts=np.arange(0,SPLITS['fit'][1]-WIDTH+1,128)
        pairs=np.concatenate([np.c_[np.full(len(starts),r),starts] for r in (1,2)])
        np.save(out/'training_windows.npy',pairs)
        for epoch in range(12):
            np.save(out/f'epoch{epoch+1}_order.npy',np.random.default_rng(2021+epoch).permutation(len(pairs)))
        all_rows=[]
        for mode in MODES:
            folder=out/mode;folder.mkdir();begin=time.perf_counter();torch.cuda.reset_peak_memory_stats()
            model,digest=initial_model(config,'frequency');assert digest==expected
            handles=strict_attention(model)
            main_params=[p for n,p in model.named_parameters() if 'mask_generator' not in n]
            optimizer=torch.optim.Adam([{'params':main_params,'lr':1e-4},{'params':model.mask_generator.parameters(),'lr':1e-5}])
            best=float('inf');best_epoch=None;history=[];updates=0
            for epoch in range(12):
                order=np.load(out/f'epoch{epoch+1}_order.npy');losses=[]
                for step,offset in enumerate(range(0,len(order),32)):
                    model.train()
                    block=[inputs(real,noise,mode,int(r),slice(int(a),int(a)+WIDTH)) for r,a in pairs[order[offset:offset+32]]]
                    batch=torch.from_numpy(np.stack(block)).cuda();seed(2021+epoch*100000+step)
                    before_rng={'cpu':torch.get_rng_state(),'cuda':torch.cuda.get_rng_state_all()}
                    optimizer.zero_grad(set_to_none=True)
                    output,frequency,dc=model(batch)
                    assert torch.isfinite(output).all() and torch.isfinite(frequency).all() and torch.isfinite(dc)
                    reconstruction=target_loss(output,batch);loss=reconstruction+config.dc_lambda*dc
                    assert torch.isfinite(loss);loss.backward()
                    norm=torch.nn.utils.clip_grad_norm_(model.parameters(),float('inf'),error_if_nonfinite=True)
                    optimizer.step();updates+=1
                    losses.append([float(loss.detach()),float(reconstruction.detach()),float(dc.detach()),float(norm)])
                    del output,frequency,dc,reconstruction,loss,norm
                values=[]
                for record in (1,2):
                    error=residuals_for(model,real,noise,mode,record,*SPLITS['validation'])
                    values.append(float(np.square(error.astype(np.float64)).mean()))
                validation=float(np.mean(values));assert np.isfinite(validation)
                history.append({'epoch':epoch+1,'updates':updates,'training_loss':float(np.mean(losses,axis=0)[0]),
                    'target_loss':float(np.mean(losses,axis=0)[1]),'contrastive_loss':float(np.mean(losses,axis=0)[2]),
                    'maximum_gradient_norm':float(np.max(losses,axis=0)[3]),'validation1_mse':values[0],
                    'validation2_mse':values[1],'validation_mse':validation})
                if validation<best:
                    best=validation;best_epoch=epoch+1;torch.save(model.state_dict(),folder/'checkpoint.pt')
                write_json(folder/'training.json',history);print(mode,history[-1],flush=True)
            fit_seconds=time.perf_counter()-begin
            del optimizer;optimizer=None;model.zero_grad(set_to_none=True)
            state=torch.load(folder/'checkpoint.pt',map_location='cpu',weights_only=True);model.load_state_dict(state);del state
            all_rows.extend(evaluate(model,real,noise,mode,folder))
            write_json(folder/'manifest.json',{'initial_state_sha256':digest,'mode':mode,'best_epoch':best_epoch,
                'best_validation_mse':best,'parameters':sum(p.numel() for p in model.parameters()),'updates':updates,
                'fit_seconds':fit_seconds,'total_seconds':time.perf_counter()-begin,'checkpoint_sha256':sha(folder/'checkpoint.pt'),
                'peak_gpu_allocated_bytes':torch.cuda.max_memory_allocated(),'gpu':torch.cuda.get_device_name(0)})
            write_json(folder/'status.json',{'status':'COMPLETED'})
            pd.DataFrame(all_rows).to_csv(out/'normal_scores.csv',index=False)
            for handle in handles:handle.remove()
            del model,batch;model=batch=None;gc.collect();torch.cuda.empty_cache()
        write_json(out/'manifest.json',{'normal_only':True,'train4_used':False,'modes':MODES,
            'data_manifest_sha256':sha(DATA/'manifest.json'),'protocol_sha256':sha(HERE/'PROTOCOL.md'),
            'window_count_per_epoch':len(pairs),'epochs':12,'maximum_updates_per_model':int(np.ceil(len(pairs)/32))*12,
            'source_sha256':{p.name:sha(p) for p in [HERE/'train_catch.py',HERE/'common.py',CONTEXT/'trained_mask.py',
                CONTEXT/'trained_mask_model.py',CONTEXT/'strict_mask_screen.py',CONTEXT/'scoring_ablation.py']}})
        write_json(out/'status.json',{'status':'COMPLETED','job_id':os.environ.get('SLURM_JOB_ID')})
    except Exception:
        write_json(out/'status.json',{'status':'FAILED','traceback':traceback.format_exc()})
        if model is not None:
            torch.save({'model':model.state_dict(),'optimizer':optimizer.state_dict() if optimizer else None,
                'batch':batch,'pre_forward_rng':before_rng},out/'failure_state.pt')
        raise


if __name__=='__main__':main()
