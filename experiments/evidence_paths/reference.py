"""Three A40 seeds of the unchanged existing-context CATCH reference."""
import argparse
import gc
import hashlib
import json
import os
from pathlib import Path
import resource
import sys
import time
import traceback

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT/'experiments/relations'))
from common import DATA, SPLITS, WIDTH, inputs, load_arrays, sha, write_json
from train_catch import backbone_config, evaluate, residuals_for
from trained_mask import CATCHModel, seed, target_loss
from trained_mask_model import install_control
from strict_mask_screen import strict_attention


def state_digest(model):
    digest = hashlib.sha256()
    for key, value in model.state_dict().items():
        digest.update(key.encode())
        digest.update(memoryview(value.detach().cpu().numpy()).cast('B'))
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--seed', type=int, required=True, choices=(2021,3021,4021))
    args = parser.parse_args()
    out = ROOT/f'results/evidence_paths/reference-{args.seed}-v1'
    out.mkdir(parents=True, exist_ok=False)
    for name in ('reference.py','PROTOCOL.md','run.sh'):
        (out/name).write_bytes((HERE/name).read_bytes())
    write_json(out/'status.json', dict(status='RUNNING', seed=args.seed, host=os.uname().nodename))
    model = optimizer = batch = before_rng = None
    begin = time.perf_counter()
    try:
        torch.set_num_threads(4)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        config = backbone_config()
        write_json(out/'backbone_config.json', vars(config))
        real, noise = load_arrays()
        starts = np.arange(0, SPLITS['fit'][1]-WIDTH+1, 128)
        pairs = np.concatenate([np.c_[np.full(len(starts), r), starts] for r in (1,2)])
        np.save(out/'training_windows.npy', pairs)
        seed(args.seed)
        model = CATCHModel(config)
        digest = state_digest(model)
        if args.seed == 2021:
            assert digest == json.loads((ROOT/'results/relations/catch-context-2021/existing/manifest.json').read_text())['initial_state_sha256']
        install_control(model, 'frequency')
        model.cuda()
        handles = strict_attention(model)
        main_params = [p for n,p in model.named_parameters() if 'mask_generator' not in n]
        optimizer = torch.optim.Adam([dict(params=main_params,lr=1e-4),
                                      dict(params=model.mask_generator.parameters(),lr=1e-5)])
        best = float('inf'); best_epoch = None; history = []; updates = 0; times = []
        cpu_start = time.process_time()
        for epoch in range(12):
            order = np.random.default_rng(args.seed+epoch).permutation(len(pairs))
            np.save(out/f'epoch{epoch+1}_order.npy', order)
            losses = []; epoch_start = time.perf_counter()
            for step, offset in enumerate(range(0,len(order),32)):
                tick = time.perf_counter(); model.train()
                block = [inputs(real,noise,'existing',int(r),slice(int(a),int(a)+WIDTH))
                         for r,a in pairs[order[offset:offset+32]]]
                batch = torch.from_numpy(np.stack(block)).cuda()
                seed(args.seed+epoch*100000+step)
                before_rng = dict(cpu=torch.get_rng_state(),cuda=torch.cuda.get_rng_state_all())
                optimizer.zero_grad(set_to_none=True)
                output, frequency, dc = model(batch)
                assert torch.isfinite(output).all() and torch.isfinite(frequency).all() and torch.isfinite(dc)
                rec = target_loss(output,batch); loss = rec+config.dc_lambda*dc
                assert torch.isfinite(loss)
                loss.backward()
                norm = torch.nn.utils.clip_grad_norm_(model.parameters(),float('inf'),error_if_nonfinite=True)
                optimizer.step(); updates += 1
                losses.append([float(loss.detach()),float(rec.detach()),float(dc.detach()),float(norm)])
                times.append(time.perf_counter()-tick)
                del output,frequency,dc,rec,loss,norm
                if updates == 20:
                    profile = dict(updates=updates,median_step_seconds=float(np.median(times[3:])),
                        projected_training_seconds=float(np.median(times[3:])*1152),
                        peak_gpu_allocated_bytes=torch.cuda.max_memory_allocated(),
                        peak_gpu_reserved_bytes=torch.cuda.max_memory_reserved(),
                        cpu_seconds=time.process_time()-cpu_start,wall_seconds=time.perf_counter()-epoch_start,
                        max_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
                    write_json(out/'profile.json',profile); print('PROFILE',profile,flush=True)
            values = [float(np.square(residuals_for(model,real,noise,'existing',r,*SPLITS['validation']).astype(np.float64)).mean()) for r in (1,2)]
            validation = float(np.mean(values)); assert np.isfinite(validation)
            history.append(dict(epoch=epoch+1,updates=updates,training_loss=float(np.mean(losses,axis=0)[0]),
                target_loss=float(np.mean(losses,axis=0)[1]),contrastive_loss=float(np.mean(losses,axis=0)[2]),
                maximum_gradient_norm=float(np.max(losses,axis=0)[3]),validation1_mse=values[0],
                validation2_mse=values[1],validation_mse=validation,epoch_seconds=time.perf_counter()-epoch_start))
            if validation < best:
                best=validation; best_epoch=epoch+1; torch.save(model.state_dict(),out/'checkpoint.pt')
            write_json(out/'training.json',history); print(history[-1],flush=True)
        assert updates == 1152
        fit_seconds = time.perf_counter()-begin
        del optimizer; optimizer=None; model.zero_grad(set_to_none=True)
        model.load_state_dict(torch.load(out/'checkpoint.pt',map_location='cpu',weights_only=True))
        evaluate(model,real,noise,'existing',out)
        write_json(out/'manifest.json',dict(seed=args.seed,evaluation_rng_base=2021,initial_state_sha256=digest,
            parameters=sum(p.numel() for p in model.parameters()),updates=updates,best_epoch=best_epoch,
            best_validation_mse=best,fit_seconds=fit_seconds,elapsed_seconds=time.perf_counter()-begin,
            peak_gpu_allocated_bytes=torch.cuda.max_memory_allocated(),max_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            gpu=torch.cuda.get_device_name(0),torch_version=torch.__version__,python_version=sys.version,
            checkpoint_sha256=sha(out/'checkpoint.pt'),data_manifest_sha256=sha(DATA/'manifest.json'),
            source_hashes={n:sha(HERE/n) for n in ('reference.py','PROTOCOL.md','run.sh')},
            attack_data_used=False,train4_used=False))
        for h in handles:h.remove()
        write_json(out/'status.json',dict(status='COMPLETED',seed=args.seed))
    except Exception:
        write_json(out/'status.json',dict(status='FAILED',traceback=traceback.format_exc()))
        if model is not None:
            torch.save(dict(model=model.state_dict(),optimizer=optimizer.state_dict() if optimizer else None,
                batch=batch,pre_forward_rng=before_rng),out/'failure_state.pt')
        raise


if __name__ == '__main__': main()
