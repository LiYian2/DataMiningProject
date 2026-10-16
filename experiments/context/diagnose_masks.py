"""Checkpoint replay and one-variable attention-mask semantics intervention."""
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
from trained_mask import CATCHModel, infer, seed
from trained_mask_model import MODES, install_control
from ts_benchmark.baselines.catch.layers.cross_channel_Transformer import c_Attention

HERE = Path(__file__).parent
SOURCE = ROOT / 'results/context/trained-mask-screen-2021'
OUT = ROOT / 'results/context/trained-mask-diagnosis-v2-2021'


def fixture():
    seed(2021)
    module = c_Attention(64, 2, 64, dropout=0).cuda().eval()
    x = torch.randn(1, 21, 64, device='cuda', requires_grad=True)
    changed = x.detach().clone(); changed[:, 15:] += torch.randn_like(changed[:, 15:])
    identity = torch.eye(21, device='cuda')[None]
    original, attention, _ = module(x, identity)
    original_changed, _, _ = module(changed, identity)
    off = 1-identity[:, None]
    mass = float((attention*off).sum(-1).mean().detach())
    original_delta = float((original[:, :15]-original_changed[:, :15]).abs().max().detach())
    assert mass > 0 and original_delta > 0
    hook = module.attend.register_forward_pre_hook(
        lambda mod, args: (args[0].masked_fill(identity[:, None] == 0, float('-inf')),))
    strict, attention, _ = module(x, identity)
    strict_changed, _, _ = module(changed, identity)
    strict_mass = float((attention*off).sum(-1).mean().detach())
    strict_delta = float((strict[:, :15]-strict_changed[:, :15]).abs().max().detach())
    assert strict_mass == 0 and strict_delta == 0
    strict.square().mean().backward()
    assert torch.isfinite(x.grad).all()
    assert all(torch.isfinite(p.grad).all() for p in module.parameters() if p.grad is not None)
    hook.remove()
    return {'original_blocked_attention_mass': mass, 'original_target_output_max_change': original_delta,
            'strict_blocked_attention_mass': strict_mass, 'strict_target_output_max_change': strict_delta,
            'strict_backward_finite': True}


def main():
    OUT.mkdir(parents=True, exist_ok=False)
    for name in ['diagnose_masks.py', 'MASK_DIAGNOSIS_PROTOCOL.md']:
        (OUT / name).write_bytes((HERE / name).read_bytes())
    write_json(OUT / 'status.json', {'status': 'RUNNING', 'job_id': os.environ.get('SLURM_JOB_ID')})
    try:
        begin = time.perf_counter()
        torch.set_num_threads(4)
        assert json.loads((SOURCE / 'status.json').read_text())['status'] == 'COMPLETED'
        result = fixture()
        cfg = json.loads((SOURCE / 'pilot_config.json').read_text())
        config = SimpleNamespace(**json.loads((SOURCE / 'backbone_config.json').read_text()))
        with (SOURCE / 'scaler.pkl').open('rb') as stream:
            scaler = pickle.load(stream)
        data = {i: scaler.transform(normal_record(i)[cfg['targets']+COMMANDS]).astype(np.float32) for i in (2, 3)}
        influence, layers, probabilities, precision = [], [], [], []
        replay_max = 0.
        for mode in MODES:
            model = CATCHModel(config).cuda().eval()
            install_control(model, mode)
            model.load_state_dict(torch.load(SOURCE / mode / 'checkpoint.pt', map_location='cpu', weights_only=True))
            context = {}
            hooks = []
            stages = {}
            def capture_stage(label, tensor):
                if mode == 'independent' and context.get('semantics', '').startswith('strict'):
                    stages[label] = tensor.detach().cpu().numpy().copy()
            def revin_probe(module, args, output):
                capture_stage('revin_' + args[1], output[:, :, :15])
            hooks.append(model.revin_layer.register_forward_hook(revin_probe))
            hooks.append(model.head_f1.register_forward_hook(lambda m, a, y: capture_stage('real_spectrum', y[:, :15])))
            hooks.append(model.head_f2.register_forward_hook(lambda m, a, y: capture_stage('imag_spectrum', y[:, :15])))
            hooks.append(model.ircom.register_forward_pre_hook(lambda m, a: capture_stage('inverse_fft_input_to_head', a[0][:, :15])))
            for index, (attn, _) in enumerate(model.frequency_transformer.transformer.layers):
                def capture(module, args, output, index=index):
                    attention = output[1][:, :, :15]
                    mask = model.mask_generator.last_mask[:, None, :15]
                    blocked = (attention*(mask == 0)).sum(-1)
                    diagonal = attention.diagonal(dim1=-2, dim2=-1)
                    layers.append({**context, 'layer': index,
                        'blocked_mass_mean': float(blocked.mean()), 'blocked_mass_max': float(blocked.max()),
                        'self_mass_mean': float(diagonal.mean()), 'context_mass_mean': float(attention[..., 15:].sum(-1).mean())})
                hooks.append(attn.fn.register_forward_hook(capture))
            def logits_probe(module, args, output):
                capture_stage('fft_patches', args[0][:, :15])
                raw = module.generator[0](args[0])
                if mode == 'shared':
                    raw = raw.reshape(-1, module.patch_count, 21, 21).mean(1)
                p = torch.sigmoid(2*raw)
                probabilities.append({**context, 'mean_probability': float(p.mean()),
                    'probability_std': float(p.std()), 'mean_abs_logit': float(raw.abs().mean()),
                    'max_abs_logit': float(raw.abs().max()),
                    'weight_l2': float(module.generator[0].weight.norm())})
            hooks.append(model.mask_generator.register_forward_hook(logits_probe))
            for record, values in data.items():
                earlier = np.linspace(0, len(values)//2048-1, 16, dtype=int)
                chosen = earlier[[0, 5, 10, 15]]
                saved_scores = np.load(SOURCE / mode / f'train{record}_scores.npy')
                for k, w in enumerate(chosen):
                    clean = values[w*2048:(w+1)*2048]
                    replacement = int(chosen[(k+1)%len(chosen)])
                    changed = clean.copy()
                    changed[:, 15:] = values[replacement*2048:(replacement+1)*2048, 15:]
                    for semantics in ['original', 'strict']:
                        strict_hooks = []
                        if semantics == 'strict':
                            for attention, _ in model.frequency_transformer.transformer.layers:
                                strict_hooks.append(attention.fn.attend.register_forward_pre_hook(
                                    lambda mod, args: (args[0].masked_fill(model.mask_generator.last_mask[:, None] == 0, float('-inf')),)))
                        context.update(model=mode, record=record, window=int(w), semantics=semantics, intervention='clean')
                        residual, _, _ = infer(model, clean, 2021+record*100000+int(w))
                        clean_stages = {key: value.copy() for key, value in stages.items()}
                        if semantics == 'original':
                            score = np.square(residual).mean(1)
                            difference = float(np.max(np.abs(score-saved_scores[w*2048:(w+1)*2048])))
                            replay_max = max(replay_max, difference)
                            assert difference == 0, 'Clean checkpoint replay differs'
                        context['intervention'] = 'context_replacement'
                        altered, _, _ = infer(model, changed, 2021+record*100000+int(w))
                        delta = altered-residual
                        maximum = float(np.max(np.abs(delta)))
                        relative = float(np.sqrt(np.square(delta).mean())/max(np.sqrt(np.square(residual).mean()), 1e-12))
                        influence.append({**context, 'replacement_window': replacement,
                            'target_output_max_change': maximum, 'output_change_over_residual_rms': relative})
                        if mode == 'independent' and semantics == 'strict':
                            precision.append({**context, 'output_max_change': maximum,
                                **{key+'_max_change': float(np.max(np.abs(value-clean_stages[key]))) for key, value in stages.items()}})
                        for hook in strict_hooks:
                            hook.remove()
            if mode == 'independent':
                # This is an instrumentation follow-up to the failed bitwise check,
                # not a new detector or a retroactively relaxed pass threshold.
                model.double()
                context.update(model=mode, record=2, window=0, semantics='strict-float64', intervention='clean')
                strict_hooks = [attention.fn.attend.register_forward_pre_hook(
                    lambda mod, args: (args[0].masked_fill(model.mask_generator.last_mask[:, None] == 0, float('-inf')),))
                    for attention, _ in model.frequency_transformer.transformer.layers]
                first = data[2][:2048].astype(np.float64)
                other = first.copy(); other[:, 15:] = data[2][2048:4096, 15:]
                residual, _, _ = infer(model, first, 202021)
                before = {key: value.copy() for key, value in stages.items()}
                context['intervention'] = 'context_replacement'
                altered, _, _ = infer(model, other, 202021)
                precision.append({**context, 'output_max_change': float(np.max(np.abs(altered-residual))),
                    **{key+'_max_change': float(np.max(np.abs(value-before[key]))) for key, value in stages.items()}})
                for hook in strict_hooks:
                    hook.remove()
            for hook in hooks:
                hook.remove()
            del model
            gc.collect(); torch.cuda.empty_cache()
        pd.DataFrame(layers).to_csv(OUT / 'attention_mass.csv', index=False)
        pd.DataFrame(probabilities).to_csv(OUT / 'mask_probabilities.csv', index=False)
        pd.DataFrame(influence).to_csv(OUT / 'context_influence.csv', index=False)
        pd.DataFrame(precision).to_csv(OUT / 'precision_stages.csv', index=False)
        write_json(OUT / 'summary.json', {'fixture': result, 'checkpoint_score_replay_max_difference': replay_max,
            'elapsed_seconds': time.perf_counter()-begin, 'protocol_sha256': sha(HERE / 'MASK_DIAGNOSIS_PROTOCOL.md'),
            'training_updates': 0, 'threshold_updates': 0,
            'scope': 'Diagnostic inference intervention only; strict masks have not been retrained.'})
        write_json(OUT / 'status.json', {'status': 'COMPLETED', 'job_id': os.environ.get('SLURM_JOB_ID')})
        print(json.dumps(result, indent=2), flush=True)
        print(pd.DataFrame(influence).groupby(['model','semantics']).output_change_over_residual_rms.mean().to_string(), flush=True)
    except Exception:
        for name, values in [('partial_attention_mass', locals().get('layers')),
                             ('partial_context_influence', locals().get('influence')),
                             ('partial_precision_stages', locals().get('precision'))]:
            if values:
                pd.DataFrame(values).to_csv(OUT / f'{name}.csv', index=False)
        write_json(OUT / 'status.json', {'status': 'FAILED', 'traceback': traceback.format_exc()})
        raise


if __name__ == '__main__':
    main()
