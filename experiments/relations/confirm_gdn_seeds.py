"""Two new paired seeds for the bounded normal-only graph-mixing diagnosis."""
import gc
import hashlib
import json
import os
from pathlib import Path
import time
import traceback

import numpy as np
import pandas as pd
import torch

from common import ROOT, DATA, SPLITS, load_arrays, period_segments, sha, write_json
from gdn_model import GDN
from diagnose_gdn import SelfOnlyGDN, validation
from train_gdn import histories, residuals, summarize_normal, partial_shifts

HERE = Path(__file__).parent
OUT = ROOT / 'results/relations/gdn-seeds-2021-3021-4021'


def state_digest(model):
    digest = hashlib.sha256()
    for name, value in model.state_dict().items():
        digest.update(name.encode())
        digest.update(value.detach().cpu().numpy().tobytes())
    return digest.hexdigest()


def main():
    OUT.mkdir(parents=True, exist_ok=False)
    for name in ('confirm_gdn_seeds.py', 'gdn_model.py', 'diagnose_gdn.py', 'train_gdn.py', 'GDN_SEED_PROTOCOL.md'):
        (OUT / name).write_bytes((HERE / name).read_bytes())
    write_json(OUT / 'status.json', {'status': 'RUNNING', 'job_id': os.environ.get('SLURM_JOB_ID')})
    model = optimizer = batch = before_rng = None
    try:
        torch.set_num_threads(4)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        real, _ = load_arrays()
        device = torch.device('cuda')
        arrays = {r: torch.from_numpy(np.array(real[r], order='C')).to(device) for r in (1, 2, 3)}
        fit_end = SPLITS['fit'][1]
        fit = torch.cat([arrays[1][:fit_end], arrays[2][:fit_end]])
        eligible = torch.cat([torch.arange(5, fit_end), torch.arange(fit_end+5, 2*fit_end)])
        sources = []
        for kind, folder in [('learned', ROOT/'results/relations/gdn-2021'),
                             ('self-only', ROOT/'results/relations/gdn-diagnosis-2021')]:
            assert json.loads((folder/'status.json').read_text())['status'] == 'COMPLETED'
            meta = json.loads((folder/'manifest.json').read_text())
            assert meta['updates'] == 15360
            sources.append({'seed': 2021, 'kind': kind, 'source': str(folder.relative_to(ROOT)),
                            'manifest_sha256': sha(folder/'manifest.json')})
        for run_seed in (3021, 4021):
            paired_digest = None
            for kind, constructor in [('learned', GDN), ('self-only', SelfOnlyGDN)]:
                folder = OUT / f'{run_seed}-{kind}'
                folder.mkdir()
                torch.manual_seed(run_seed)
                torch.cuda.manual_seed_all(run_seed)
                model = constructor().to(device)
                digest = state_digest(model)
                if paired_digest is None:
                    paired_digest = digest
                else:
                    assert digest == paired_digest
                optimizer = torch.optim.Adam(model.parameters(), lr=.001, weight_decay=0)
                history, updates = [], 0
                best, best_epoch = float('inf'), None
                begin = time.perf_counter()
                for epoch in range(10):
                    torch.manual_seed(run_seed+epoch)
                    torch.cuda.manual_seed_all(run_seed+epoch)
                    order = eligible[torch.randperm(len(eligible), generator=torch.Generator().manual_seed(run_seed+epoch))].to(device)
                    model.train()
                    loss_sum, seen, max_gradient = 0., 0, 0.
                    for offset in range(0, len(order), 256):
                        indices = order[offset:offset+256]
                        batch = histories(fit, indices)
                        before_rng = {'cpu': torch.get_rng_state(), 'cuda': torch.cuda.get_rng_state_all()}
                        optimizer.zero_grad(set_to_none=True)
                        output = model(batch)
                        loss = torch.square(output[:, :15]-fit[indices, :15]).mean()
                        assert torch.isfinite(output).all() and torch.isfinite(loss)
                        loss.backward()
                        gradient = torch.nn.utils.clip_grad_norm_(model.parameters(), float('inf'), error_if_nonfinite=True)
                        optimizer.step()
                        loss_sum += float(loss.detach())*len(indices)
                        seen += len(indices)
                        max_gradient = max(max_gradient, float(gradient))
                        updates += 1
                    _, mse = validation(model, arrays)
                    value = float(np.mean(mse))
                    history.append({'epoch': epoch+1, 'updates': updates, 'training_mse': loss_sum/seen,
                                    'validation1_mse': mse[0], 'validation2_mse': mse[1],
                                    'validation_mse': value, 'maximum_gradient_norm': max_gradient})
                    if value < best:
                        best, best_epoch = value, epoch+1
                        torch.save(model.state_dict(), folder/'checkpoint.pt')
                    write_json(folder/'training.json', history)
                    print(run_seed, kind, history[-1], flush=True)
                model.load_state_dict(torch.load(folder/'checkpoint.pt', map_location=device, weights_only=True))
                error = {}
                for role, record, a, b in period_segments(real):
                    error[role] = residuals(model, arrays[record], max(a, 5), b)
                    np.save(folder/f'{role}_residuals.npy', error[role])
                _, limits = summarize_normal(error, folder, f'gdn-{kind}')
                partial_shifts(model, real, limits['time'], folder, f'gdn-{kind}', device)
                write_json(folder/'manifest.json', {'seed': run_seed, 'kind': kind,
                    'initial_state_sha256': digest, 'parameters': sum(p.numel() for p in model.parameters()),
                    'updates': updates, 'best_epoch': best_epoch, 'best_validation_mse': best,
                    'training_and_evaluation_seconds': time.perf_counter()-begin,
                    'checkpoint_sha256': sha(folder/'checkpoint.pt'), 'normal_only': True})
                sources.append({'seed': run_seed, 'kind': kind, 'source': str(folder.relative_to(ROOT)),
                                'manifest_sha256': sha(folder/'manifest.json')})
                del model, optimizer, batch, output, loss, gradient, error
                model = optimizer = batch = None
                gc.collect()
                torch.cuda.empty_cache()
        rows = []
        for entry in sources:
            folder = ROOT / entry['source']
            meta = json.loads((folder/'manifest.json').read_text())
            scoring = folder / ('gdn' if entry['kind'] == 'learned' else 'self-only') if entry['seed'] == 2021 else folder
            normal = pd.read_csv(scoring/'normal_scores.csv')
            normal = normal[(normal.period == 'train3') & (normal.scoring == 'time')].iloc[0]
            cases = pd.read_csv(scoring/'partial_shift_cases.csv')
            rows.append({**entry, 'best_epoch': meta['best_epoch'], 'validation_mse': meta['best_validation_mse'],
                         'normal_train3_fpr': float(normal.normal_fpr),
                         'new_partial_shift_coverage': float(cases.new_alarm_coverage.mean()),
                         'partial_shift_hit1': float(cases.target_hit1.mean()),
                         'partial_shift_joint1': float(cases.joint_hit1.mean())})
        table = pd.DataFrame(rows)
        table.to_csv(OUT/'all_six_results.csv', index=False)
        table.groupby('kind')[['validation_mse', 'normal_train3_fpr', 'new_partial_shift_coverage',
                               'partial_shift_hit1', 'partial_shift_joint1']].agg(['mean', 'std']).to_csv(OUT/'mean_sample_sd.csv')
        paired = table.pivot(index='seed', columns='kind', values='validation_mse')
        paired['learned_minus_self_only'] = paired['learned']-paired['self-only']
        paired['learned_over_self_only'] = paired['learned']/paired['self-only']
        paired.to_csv(OUT/'paired_validation_differences.csv')
        write_json(OUT/'manifest.json', {'seeds': [2021, 3021, 4021], 'new_fits': 4,
            'training_updates_per_fit': 15360, 'normal_only': True, 'attacks_read': False, 'train4_used': False,
            'protocol_sha256': sha(HERE/'GDN_SEED_PROTOCOL.md'), 'data_manifest_sha256': sha(DATA/'manifest.json'),
            'sources': sources, 'gpu': torch.cuda.get_device_name(0)})
        write_json(OUT/'status.json', {'status': 'COMPLETED', 'job_id': os.environ.get('SLURM_JOB_ID')})
    except Exception:
        write_json(OUT/'status.json', {'status': 'FAILED', 'traceback': traceback.format_exc()})
        if model is not None:
            torch.save({'model': model.state_dict(), 'optimizer': optimizer.state_dict() if optimizer else None,
                        'batch': batch, 'pre_forward_rng': before_rng}, OUT/'failure_state.pt')
        raise


if __name__ == '__main__':
    main()
