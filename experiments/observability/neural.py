"""Actual frozen CATCH/self forward responses on the same HAI atlas, no training."""
import gc
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys
import time
import traceback
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch

# Prior experiments also have a module named common; keep their original import
# contract intact instead of silently substituting this study's data contract.
HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location('observation_common', HERE/'common.py')
oc = importlib.util.module_from_spec(spec)
spec.loader.exec_module(oc)
ROOT = oc.ROOT
sys.path.insert(0, str(ROOT/'experiments/relations'))
from common import load_arrays, period_segments, SPLITS
from train_catch import residuals_for
from trained_mask import CATCHModel, infer
from trained_mask_model import install_control
from strict_mask_screen import strict_attention
from diagnose_gdn import SelfOnlyGDN
from train_gdn import residuals


def model_hash(model):
    digest = hashlib.sha256()
    for name, value in model.state_dict().items():
        digest.update(name.encode()); digest.update(value.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def main():
    out = ROOT/'results/observability/hai-neural-v1'
    out.mkdir(parents=True, exist_ok=False)
    for filename in ('neural.py', 'neural.sbatch', 'common.py', 'PROTOCOL.md'):
        (out/filename).write_bytes((HERE/filename).read_bytes())
    oc.write_json(out/'status.json', dict(status='RUNNING', job_id=os.environ.get('SLURM_JOB_ID')))
    begin = time.perf_counter()
    try:
        torch.set_num_threads(4)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        assert torch.cuda.is_available()
        cpu = ROOT/'results/observability/hai-cpu-v1'
        assert json.loads((cpu/'status.json').read_text())['status'] == 'COMPLETED'
        specs = json.loads((cpu/'case_specs.json').read_text())
        vectors = dict(np.load(cpu/'directions.npz'))
        data = oc.dataset('hai')
        real, noise = load_arrays()
        replay = []; normal = []; cases = []; responses = []; sources = {}
        for kind in ('catch', 'self'):
            if kind == 'catch':
                source = ROOT/'results/relations/catch-context-2021'
                folder = source/'existing'
                config = SimpleNamespace(**json.loads((source/'backbone_config.json').read_text()))
                model = CATCHModel(config).cuda().eval()
                install_control(model, 'frequency')
                handles = strict_attention(model)
            else:
                source = ROOT/'results/relations/gdn-diagnosis-2021'
                folder = source/'self-only'
                model = SelfOnlyGDN().cuda().eval()
                handles = []
            checkpoint = (folder if kind == 'catch' else source)/'checkpoint.pt'
            model.load_state_dict(torch.load(checkpoint, map_location='cuda', weights_only=True))
            state_before = model_hash(model)
            assert all(p.requires_grad for p in model.parameters())  # historical replay flags
            sources[str(checkpoint.relative_to(ROOT))] = oc.sha(checkpoint)
            threshold = json.loads((folder/'thresholds.json').read_text())['time']
            name = f'{kind}-time'
            # Fail before interventions if any complete normal-period replay differs.
            for role, r, a, b in period_segments(real):
                if kind == 'catch':
                    actual = residuals_for(model, real, noise, 'existing', r, a, b)
                else:
                    values = torch.from_numpy(np.array(real[r], order='C')).cuda()
                    actual = residuals(model, values, max(5, a), b)
                    del values
                saved = np.load(folder/f'{role}_residuals.npy')
                difference = float(np.max(np.abs(actual-saved)))
                replay.append(dict(model=kind, period=role, max_difference=difference))
                oc.write_json(out/'replay.json', replay)
                assert np.array_equal(actual, saved), (kind, role, difference)
                score = np.square(actual.reshape(-1, 15).astype(np.float64)).mean(1)
                if role == 'train3':
                    score = score[oc.HISTORY-(5 if kind == 'self' else 0):]
                normal.append(dict(model=name, period='development' if role=='train3' else role,
                                   points=len(score), threshold=threshold, mean_score=float(score.mean()),
                                   normal_fpr=float((score>threshold).mean())))
            cached = {}
            for s in specs:
                clean15, changed15, a, b = oc.changed_window(data, s, vectors)
                start = s['absolute_start']
                clean = np.array(real[3][start-oc.HISTORY:start+oc.WIDTH], dtype=np.float32, order='C')
                assert np.array_equal(clean[:, :15], clean15)
                changed = clean.copy(); changed[:, :15] = changed15
                key = (s['window'], s['pattern']) if kind == 'self' else s['window']
                if kind == 'catch':
                    clean[:, 29:] = 0; changed[:, 29:] = 0
                    rng = 2021+300000+start//oc.WIDTH
                    if key not in cached:
                        cached[key] = infer(model, np.ascontiguousarray(clean[oc.HISTORY:]), rng)[0]
                    error = infer(model, np.ascontiguousarray(changed[oc.HISTORY:]), rng)[0]
                    baseline = cached[key][a-oc.HISTORY:b]
                    error = error[a-oc.HISTORY:b]  # includes132-point post-event tail
                else:
                    if key not in cached:
                        cached[key] = residuals(model, torch.from_numpy(clean).cuda(), a, b+oc.HISTORY).astype(np.float64)
                    baseline = cached[key]
                    error = residuals(model, torch.from_numpy(changed).cuda(), a, b+oc.HISTORY).astype(np.float64)
                assert len(error) == s['duration']+oc.HISTORY and baseline.shape == error.shape
                energy = np.square(error)
                scores = {name: energy.mean(1)}
                clean_scores = {name: np.square(baseline).mean(1)}
                cases.extend(oc.case_metrics(scores, {name:energy}, clean_scores, {name:threshold}, s, s['duration']))
                response = error[:s['duration']]-baseline[:s['duration']]
                delta = changed15[a:b].astype(np.float64)-clean15[a:b]
                responses.append(dict(case_id=s['case_id'], model=name,
                    event_response_energy_ratio=float(np.square(response).sum()/np.square(delta).sum()),
                    interior132_response_energy_ratio=float(np.square(response[oc.HISTORY:]).sum()/np.square(delta[oc.HISTORY:]).sum())
                    if s['duration']>oc.HISTORY else None))
                if s['case_id']%100 == 0:
                    print(dict(model=kind, case=s['case_id'], total=len(specs)), flush=True)
            assert model_hash(model) == state_before
            assert all(p.grad is None for p in model.parameters())
            for handle in handles: handle.remove()
            del model; gc.collect(); torch.cuda.empty_cache()
            pd.DataFrame(cases).to_csv(out/'cases.csv', index=False)
            pd.DataFrame(normal).to_csv(out/'normal.csv', index=False)
            pd.DataFrame(responses).to_csv(out/'actual_response.csv', index=False)
        loaded_sources = {}
        for module in list(sys.modules.values()):
            filename = getattr(module, '__file__', None)
            if filename and filename.endswith('.py'):
                p = Path(filename).resolve()
                if p.is_relative_to(ROOT/'experiments') or p.is_relative_to(ROOT/'CATCH'):
                    rel = p.relative_to(ROOT)
                    destination = out/'source'/rel
                    destination.parent.mkdir(parents=True, exist_ok=True)
                    destination.write_bytes(p.read_bytes())
                    loaded_sources[str(rel)] = oc.sha(p)
        oc.write_json(out/'manifest.json', dict(training=False, attack_data_used=False, train4_used=False,
            checkpoints=sources, loaded_sources=loaded_sources, cases_per_model=len(specs),
            case_specs_sha256=oc.sha(cpu/'case_specs.json'), directions_sha256=oc.sha(cpu/'directions.npz'),
            gpu=torch.cuda.get_device_name(0), peak_gpu_allocated_bytes=torch.cuda.max_memory_allocated(),
            elapsed_seconds=time.perf_counter()-begin, model_states_unchanged=True,
            source_hashes={f:oc.sha(HERE/f) for f in ('neural.py','neural.sbatch','common.py','PROTOCOL.md')}))
        oc.write_json(out/'status.json', dict(status='COMPLETED', job_id=os.environ.get('SLURM_JOB_ID')))
    except Exception:
        oc.write_json(out/'status.json', dict(status='FAILED', job_id=os.environ.get('SLURM_JOB_ID'), traceback=traceback.format_exc()))
        raise


if __name__ == '__main__': main()
