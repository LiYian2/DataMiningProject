"""Matched retraining with strict blocked-edge attention; original runs stay intact."""
import gc
import json
import os
from pathlib import Path
import pickle
import time
import traceback
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch

from audit_normal import write_json
from tracking_common import ROOT, COMMANDS, normal_record, sha
from trained_mask import initial_model, infer, evaluate, seed, target_loss

HERE = Path(__file__).parent
SOURCE = ROOT / 'results/context/trained-mask-screen-2021'
OUT = ROOT / 'results/context/strict-mask-screen-2021'
MODES = ['frequency', 'shared', 'independent']


def strict_attention(model):
    """Apply exclusion immediately before softmax, after the upstream scaling."""
    handles = []
    for attention, _ in model.frequency_transformer.transformer.layers:
        handles.append(attention.fn.attend.register_forward_pre_hook(
            lambda module, args: (args[0].masked_fill(model.mask_generator.last_mask[:, None] == 0, float('-inf')),)))
    return handles


def preflight(config, x):
    checks = []
    for mode in MODES:
        model, digest = initial_model(config, mode)
        handles = strict_attention(model)
        blocked = []
        def capture(module, args, output):
            blocked.append(float((output[1]*(model.mask_generator.last_mask[:, None] == 0)).sum(-1).max().detach()))
        for attention, _ in model.frequency_transformer.transformer.layers:
            handles.append(attention.fn.register_forward_hook(capture))
        model.train()
        batch = torch.from_numpy(np.stack([x[:2048], x[64:2112]])).cuda()
        seed(2021)
        output, _, dc = model(batch)
        loss = target_loss(output, batch)+config.dc_lambda*dc
        assert torch.isfinite(loss)
        loss.backward()
        grad = torch.nn.utils.clip_grad_norm_(model.parameters(), float('inf'), error_if_nonfinite=True)
        assert max(blocked) == 0
        row = {'mode': mode, 'initial_state_sha256': digest, 'blocked_mass_max': max(blocked),
               'gradient_norm': float(grad), 'loss': float(loss.detach())}
        if mode == 'independent':
            clean = np.ascontiguousarray(x[:2048])
            changed = clean.copy(); changed[:, 15:] = x[2048:4096, 15:]
            first, _, _ = infer(model, clean, 2021)
            second, _, _ = infer(model, changed, 2021)
            row['equal_contiguous_layout_output_max_change'] = float(np.max(np.abs(first-second)))
        checks.append(row)
        for h in handles: h.remove()
        del model, batch, output, dc, loss, grad
        gc.collect(); torch.cuda.empty_cache()
    write_json(OUT / 'preflight.json', checks)


def main():
    OUT.mkdir(parents=True, exist_ok=False)
    for name in ['strict_mask_screen.py','STRICT_MASK_PROTOCOL.md','trained_mask.py','trained_mask_model.py','pilot_config.json']:
        (OUT / name).write_bytes((HERE / name).read_bytes())
    write_json(OUT / 'status.json', {'status': 'RUNNING', 'job_id': os.environ.get('SLURM_JOB_ID')})
    model, optimizer, batch, before_rng = None, None, None, None
    try:
        torch.set_num_threads(4)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        assert json.loads((SOURCE / 'status.json').read_text())['status'] == 'COMPLETED'
        for name in ['trained_mask.py', 'trained_mask_model.py']:
            assert sha(SOURCE / name) == sha(HERE / name), 'Do not change the screening implementation'
        cfg = json.loads((SOURCE / 'pilot_config.json').read_text())
        config = SimpleNamespace(**json.loads((SOURCE / 'backbone_config.json').read_text()))
        with (SOURCE / 'scaler.pkl').open('rb') as stream:
            scaler = pickle.load(stream)
        data = {i: scaler.transform(normal_record(i)[cfg['targets']+COMMANDS]).astype(np.float32) for i in (1,2,3)}
        preflight(config, data[1])
        validation = data[1][cfg['fit_end']:cfg['validation_end']]
        summaries = []
        for mode in MODES:
            folder = OUT / mode; folder.mkdir()
            begin = time.perf_counter()
            torch.cuda.reset_peak_memory_stats()
            model, digest = initial_model(config, mode)
            previous = json.loads((SOURCE / mode / 'manifest.json').read_text())
            assert digest == previous['initial_state_sha256']
            handles = strict_attention(model)
            main_params = [p for name,p in model.named_parameters() if 'mask_generator' not in name]
            optimizer = torch.optim.Adam([{'params':main_params,'lr':1e-4},
                {'params':model.mask_generator.parameters(),'lr':1e-5}])
            best, history, updates = float('inf'), [], 0
            for epoch in range(3):
                order = np.load(SOURCE / mode / f'epoch{epoch+1}_window_order.npy')
                assert np.array_equal(order, np.load(SOURCE / 'frequency' / f'epoch{epoch+1}_window_order.npy'))
                losses = []
                for step, first in enumerate(range(0,len(order),32)):
                    model.train()
                    idx = order[first:first+32,None]+np.arange(2048)[None,:]
                    batch = torch.from_numpy(data[1][idx]).cuda()
                    seed(2021+epoch*100000+step)
                    before_rng = {'cpu':torch.get_rng_state(),'cuda':torch.cuda.get_rng_state_all()}
                    optimizer.zero_grad(set_to_none=True)
                    output, frequency, dc = model(batch)
                    assert torch.isfinite(output).all() and torch.isfinite(frequency).all() and torch.isfinite(dc)
                    rec = target_loss(output,batch); loss = rec+config.dc_lambda*dc
                    assert torch.isfinite(loss)
                    loss.backward()
                    grad = torch.nn.utils.clip_grad_norm_(model.parameters(),float('inf'),error_if_nonfinite=True)
                    active = sum(p.numel() for p in model.parameters() if p.grad is not None)
                    optimizer.step()
                    losses.append([float(loss.detach()),float(rec.detach()),float(dc.detach()),float(grad)])
                    updates += 1
                    del output,frequency,dc,rec,loss,grad
                val = []
                for w in range(len(validation)//2048):
                    error,_,_ = infer(model,validation[w*2048:(w+1)*2048],902021+w)
                    val.append(float(np.square(error).mean()))
                value = float(np.mean(val)); assert np.isfinite(value)
                history.append({'epoch':epoch+1,'updates':updates,'mean_loss':float(np.mean(losses,axis=0)[0]),
                    'mean_target_loss':float(np.mean(losses,axis=0)[1]),'mean_contrastive_loss':float(np.mean(losses,axis=0)[2]),
                    'maximum_gradient_norm':float(np.max(losses,axis=0)[3]),'validation_mse':value})
                if value < best:
                    best = value; torch.save(model.state_dict(),folder/'checkpoint.pt')
                write_json(folder/'training.json',history)
                print('strict',mode,history[-1],flush=True)
            assert updates == previous['updates'] == 249
            fit_seconds = time.perf_counter()-begin
            del optimizer; optimizer = None
            model.zero_grad(set_to_none=True)
            state = torch.load(folder/'checkpoint.pt',map_location='cpu',weights_only=True)
            model.load_state_dict(state); del state
            inference_start = time.perf_counter()
            summaries.extend(evaluate(model,mode,folder,data,cfg,scaler))
            write_json(folder/'manifest.json',{'mode':mode,'attention_semantics':'strict blocked-edge exclusion',
                'initial_state_sha256':digest,'parameters':sum(p.numel() for p in model.parameters()),
                'parameters_with_gradient':active,'updates':updates,'fit_seconds':fit_seconds,
                'evaluation_seconds':time.perf_counter()-inference_start,'best_validation_mse':best,
                'peak_gpu_allocated_bytes':torch.cuda.max_memory_allocated(),'gpu':torch.cuda.get_device_name(0),
                'checkpoint_sha256':sha(folder/'checkpoint.pt')})
            write_json(folder/'status.json',{'status':'COMPLETED'})
            pd.DataFrame(summaries).to_csv(OUT/'normal_transfer.csv',index=False)
            for handle in handles: handle.remove()
            del model,batch; model,batch = None,None
            gc.collect(); torch.cuda.empty_cache()
        write_json(OUT/'manifest.json',{'normal_only':True,'train4_used':False,'modes':MODES,
            'protocol_sha256':sha(HERE/'STRICT_MASK_PROTOCOL.md'),
            'unchanged_dependent_comparator':str(SOURCE/'dependent'),
            'source_scaler_sha256':sha(SOURCE/'scaler.pkl'),'updates_per_model':249,
            'interpretation':'Matched stricter attention control; screening budget, not converged full reproduction.'})
        write_json(OUT/'status.json',{'status':'COMPLETED','job_id':os.environ.get('SLURM_JOB_ID')})
    except Exception:
        write_json(OUT/'status.json',{'status':'FAILED','traceback':traceback.format_exc()})
        if model is not None:
            torch.save({'model':model.state_dict(),'optimizer':optimizer.state_dict() if optimizer is not None else None,
                        'batch':batch,'pre_forward_rng':before_rng},OUT/'failure_state.pt')
        raise


if __name__ == '__main__':
    main()
