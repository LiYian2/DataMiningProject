"""Causal GDN training and fixed normal scoring; no attack-label access."""
from __future__ import annotations
import hashlib
import platform
from pathlib import Path
import shutil
import time
import numpy as np
import torch
from experiments.relations.gdn_model import GDN
from experiments.redesign20261118.data import COLUMNS_BY_VIEW, split_segments
from experiments.redesign20261118.evaluate import calibration_diagnostics,choose_primary_quantile,report_schedule,quantile
from .gdn_common import SPEC,authenticate,read,require,sha,write


def support(segments,length=256,warmup=8):
    return np.concatenate([np.arange(a+warmup,b,dtype=np.int64) for a,b in segments if b-a>=length]) if any(b-a>=length for a,b in segments) else np.empty(0,dtype=np.int64)


def eligible(segments,width=5):
    return np.concatenate([np.arange(a+width,b,dtype=np.int64) for a,b in segments if b-a>width]) if any(b-a>width for a,b in segments) else np.empty(0,dtype=np.int64)


def histories(values,indices,width=5):
    require(torch.all(indices>=width).item(),'History underflow')
    return values[indices[:,None]+torch.arange(-width,0,device=values.device)].transpose(1,2).contiguous()


def load_record(data_dir,manifest,record,view,device='cpu'):
    value=np.load(authenticate(data_dir,manifest,f'{record}/{view}.npy'),mmap_mode='r',allow_pickle=False)
    timestamps=np.load(authenticate(data_dir,manifest,f'{record}/timestamps.npy'),mmap_mode='r',allow_pickle=False)
    require(value.shape==(len(timestamps),len(COLUMNS_BY_VIEW[view])) and np.isfinite(value).all(),'Invalid GDN prepared input')
    require(manifest['columns_by_view'][view]==COLUMNS_BY_VIEW[view],'Prepared node identities differ')
    return torch.from_numpy(np.array(value,dtype=np.float32,order='C',copy=True)).to(device),timestamps


def predict_errors(model,values,segments,spec=SPEC):
    model.eval();output=np.full((len(values),15),np.nan,dtype=np.float32)
    with torch.inference_mode():
        for a,b in segments:
            if b-a<spec['length']:continue
            for left in range(a+spec['history'],b,spec['inference_batch']):
                indices=torch.arange(left,min(left+spec['inference_batch'],b),device=values.device)
                predicted=model(histories(values,indices,spec['history']))[:,:15]
                error=values[indices,:15]-predicted
                require(torch.isfinite(error).all().item(),'Nonfinite GDN residual')
                output[indices.cpu().numpy()]=error.cpu().numpy()
    return output


def robust_parameters(errors,segments_by_record,spec=SPEC):
    values=np.concatenate([np.abs(errors[r][support(segments_by_record[r],spec['length'],spec['common_warmup'])]).astype(np.float64) for r in ('train1','train2')])
    require(len(values)>0 and np.isfinite(values).all(),'No finite validation residual statistics')
    return dict(median=np.median(values,axis=0).tolist(),iqr=(np.quantile(values,.75,axis=0)-np.quantile(values,.25,axis=0)).tolist(),
                source='normal validation only, after selected checkpoint',smoothing_width=4,denominator_offset=.01)


def score_arrays(error,segments,parameters,spec=SPEC):
    energy=np.square(error.astype(np.float64)); time_score=energy.mean(1)
    transformed=(np.abs(error.astype(np.float64))-np.asarray(parameters['median']))/(np.asarray(parameters['iqr'])+.01)
    robust=np.full_like(transformed,np.nan)
    for a,b in segments:
        if b-a<spec['length']:continue
        left=a+spec['history']
        if b-left>=4:robust[left+3:b]=(transformed[left:b-3]+transformed[left+1:b-2]+transformed[left+2:b-1]+transformed[left+3:b])/4
    indices=support(segments,spec['length'],spec['common_warmup'])
    valid=np.zeros(len(error),bool);valid[indices]=True
    time_score[~valid]=np.nan; robust[~valid]=np.nan;energy[~valid]=np.nan
    result=dict(TIME=time_score,ROBUST=robust.max(1),energy=energy,robust_channels=robust,row_index=indices)
    require(len(indices)>0 and all(np.isfinite(result[k][indices]).all() for k in ('TIME','ROBUST','energy','robust_channels')),'Unavailable GDN score on common support')
    return result


def releases(scores,segments,cadence,spec=SPEC):
    schedule=report_schedule(segments,spec['length'],cadence);require(schedule,'No GDN reports')
    result={name:np.asarray([r[name] for r in schedule]) for name in ('segment_id','window_start','window_end_exclusive','emit_start','emit_end_exclusive','complete_report','partial_kind')}
    result['q']=np.asarray([r['available_at'] for r in schedule],dtype=np.int64)
    for score in ('TIME','ROBUST'):
        result['score_'+score]=np.asarray([np.max(scores[score][r['emit_start']:r['emit_end_exclusive']]) for r in schedule])
        require(np.isfinite(result['score_'+score]).all(),'Report contains unavailable point scores')
    result['rank_energy']=np.stack([scores['energy'][r['available_at']-63:r['available_at']+1].mean(0) for r in schedule])
    result['rank_robust']=np.stack([scores['robust_channels'][r['available_at']-63:r['available_at']+1].mean(0) for r in schedule])
    return result


def persist(folder,record,split,error,segments,parameters,timestamps,spec=SPEC):
    scores=score_arrays(error,segments,parameters,spec);indices=scores['row_index']
    np.savez(Path(folder)/f'{record}_{split}_points.npz',row_index=indices,available_at=indices,
             time_ns=np.asarray(timestamps[indices],dtype='datetime64[ns]').astype(np.int64),energy=scores['energy'][indices],
             robust_channels=scores['robust_channels'][indices],score_TIME=scores['TIME'][indices],score_ROBUST=scores['ROBUST'][indices])
    reports={}
    for cadence in spec['cadences']:
        value=releases(scores,segments,cadence,spec);np.savez(Path(folder)/f'{record}_{split}_R{cadence}.npz',**value);reports[cadence]=value
    return scores,reports


def calibrate(normal,segments_by_record,spec=SPEC):
    result={}
    for score in ('TIME','ROBUST'):
        values=np.concatenate([normal[r][0][score][normal[r][0]['row_index']] for r in ('train1','train2')])
        reports={str(c):calibration_diagnostics({r:dict(normal[r][1][c],score=normal[r][1][c]['score_'+score]) for r in ('train1','train2')},segments_by_record) for c in spec['cadences']}
        result[score]=dict(point_threshold=quantile(values,.99),point_quantile=.99,calibration_points=len(values),reports=reports,
            primary=choose_primary_quantile([x['complete_reports'] for x in reports.values()]),comparison='strict >',attack_performance_read=False)
    return result


def tensor_digest(model):
    h=hashlib.sha256()
    for name,value in model.state_dict().items():h.update(name.encode());h.update(value.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def train_model(arrays,manifest,cell,folder,device='cpu',spec=SPEC):
    """Fixed update budget. All randomness/order are explicit and normal-only."""
    folder=Path(folder);folder.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(spec['threads']);torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
    torch.manual_seed(cell['seed'])
    if str(device).startswith('cuda'):torch.cuda.manual_seed_all(cell['seed']);torch.cuda.reset_peak_memory_stats()
    model=GDN(nodes=arrays['train1'].shape[1],width=spec['history'],dim=spec['dim'],topk=spec['topk']).to(device)
    initial=tensor_digest(model);optimizer=torch.optim.Adam(model.parameters(),lr=spec['lr'],weight_decay=spec['weight_decay'])
    records=('train1','train2');offsets={};parts=[];legal=[];offset=0
    for record in records:
        offsets[record]=offset;parts.append(arrays[record]);legal.append(eligible(split_segments(manifest,record,'fit'),spec['history'])+offset);offset+=len(arrays[record])
    values=torch.cat(parts);indices=np.concatenate(legal);require(len(indices)>=spec['batch_size'],'Too few GDN fit examples')
    legal_hash=hashlib.sha256(indices.astype('<i8').tobytes()).hexdigest();order_hash=hashlib.sha256();best=float('inf');history=[];epoch=0;update=0
    batch=None;before_rng=None;started=time.perf_counter();loss_sum=0.;seen=0
    try:
        while update<spec['updates']:
            generator=torch.Generator().manual_seed(cell['seed']+epoch)
            order=torch.as_tensor(indices)[torch.randperm(len(indices),generator=generator)]
            torch.manual_seed(cell['seed']+epoch)
            if str(device).startswith('cuda'):torch.cuda.manual_seed_all(cell['seed']+epoch)
            for left in range(0,len(order),spec['batch_size']):
                current=order[left:left+spec['batch_size']];order_hash.update(current.numpy().astype('<i8').tobytes());current=current.to(device)
                model.train();batch=histories(values,current,spec['history']);before_rng=torch.get_rng_state();optimizer.zero_grad(set_to_none=True)
                loss=(model(batch)[:,:15]-values[current,:15]).square().mean();require(torch.isfinite(loss).item(),'Nonfinite GDN training loss')
                loss.backward();grad=torch.nn.utils.clip_grad_norm_(model.parameters(),float('inf'),error_if_nonfinite=True);optimizer.step()
                update+=1;loss_sum+=float(loss.detach())*len(current);seen+=len(current)
                if update%spec['validation_every']==0 or update==spec['updates']:
                    checkpoint={}; validation_started=time.perf_counter()
                    for record in records:
                        segments=split_segments(manifest,record,'validation');error=predict_errors(model,arrays[record],segments,spec)
                        selected=support(segments,spec['length'],spec['common_warmup']);checkpoint[record]=float(np.square(error[selected].astype(np.float64)).mean())
                    value=float(np.mean(list(checkpoint.values())));require(np.isfinite(value),'Nonfinite normal validation')
                    if value<best:
                        best=value;best_update=update;torch.save({'model':model.state_dict(),'cell':cell,'spec':spec,'update':update},folder/'best.pt')
                    history.append(dict(update=update,epoch=epoch,train_mse=loss_sum/seen,validation_mse=value,validation_by_record=checkpoint,
                        validation_seconds=time.perf_counter()-validation_started,gradient_norm=float(grad),seconds=time.perf_counter()-started,order_sha256=order_hash.hexdigest()))
                    write(folder/'history.json',history);print(history[-1],flush=True);loss_sum=0.;seen=0
                if update==spec['updates']:break
            epoch+=1
        if best_update==update:shutil.copyfile(folder/'best.pt',folder/'terminal.pt')
        else:torch.save({'model':model.state_dict(),'cell':cell,'spec':spec,'update':update},folder/'terminal.pt')
    except BaseException:
        torch.save({'model':model.state_dict(),'optimizer':optimizer.state_dict(),'batch':batch,'pre_forward_cpu_rng':before_rng,'update':update},folder/'failure_state.pt');raise
    result=dict(cell=cell,fixture=bool(spec.get('fixture',False)),updates=update,validation_points=len(history),best_update=best_update,best_validation_mse=best,terminal_validation_mse=history[-1]['validation_mse'],
        spec=spec,software=dict(python=platform.python_version(),torch=torch.__version__,numpy=np.__version__,cuda=torch.version.cuda,hip=torch.version.hip),
        initial_state_sha256=initial,eligible_sha256=legal_hash,order_sha256=order_hash.hexdigest(),fit_examples=len(indices),parameters=sum(x.numel() for x in model.parameters()),
        fit_seconds=time.perf_counter()-started,peak_gpu_bytes=torch.cuda.max_memory_allocated() if str(device).startswith('cuda') else None,
        gpu=torch.cuda.get_device_name(0) if str(device).startswith('cuda') else None,normal_only=True,attack_features_read=False,attack_labels_read=False,
        checkpoints={choice:dict(path=choice+'.pt',sha256=sha(folder/(choice+'.pt'))) for choice in ('best','terminal')})
    write(folder/'fit.json',result);return result


def load_model(path,device):
    saved=torch.load(path,map_location=device,weights_only=False);s=saved['spec'];model=GDN(nodes=len(COLUMNS_BY_VIEW[saved['cell']['input']]),width=s['history'],dim=s['dim'],topk=s['topk']).to(device)
    model.load_state_dict(saved['model'],strict=True);model.eval();return model
