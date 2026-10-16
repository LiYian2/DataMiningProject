"""Preserve the original GDN; diagnose graph mixing, BatchNorm and replay."""
import copy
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
from train_gdn import histories, residuals, summarize_normal, partial_shifts

HERE = Path(__file__).parent
SOURCE = ROOT / 'results/relations/gdn-2021'
OUT = ROOT / 'results/relations/gdn-diagnosis-2021'


class SelfOnlyGDN(GDN):
    def graph(self):
        own = torch.arange(self.nodes, device=self.embedding.weight.device)[:, None]
        return own, torch.ones_like(own, dtype=torch.bool)


def validation(model, arrays):
    errors = {r: residuals(model, arrays[r], *SPLITS['validation']) for r in (1, 2)}
    return errors, [float(np.square(errors[r].astype(np.float64)).mean()) for r in (1, 2)]


def main():
    OUT.mkdir(parents=True, exist_ok=False)
    for name in ('diagnose_gdn.py', 'GDN_DIAGNOSIS_PROTOCOL.md', 'gdn_model.py', 'train_gdn.py'):
        (OUT / name).write_bytes((HERE / name).read_bytes())
    write_json(OUT / 'status.json', {'status': 'RUNNING', 'job_id': os.environ.get('SLURM_JOB_ID')})
    model = optimizer = batch = before_rng = None
    try:
        torch.set_num_threads(4)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        assert json.loads((SOURCE / 'status.json').read_text())['status'] == 'COMPLETED'
        real, _ = load_arrays()
        device = torch.device('cuda')
        arrays = {r: torch.from_numpy(np.array(real[r], order='C')).to(device) for r in (1, 2, 3)}
        original = GDN().to(device)
        original.load_state_dict(torch.load(SOURCE / 'checkpoint.pt', map_location=device, weights_only=True))
        original.eval()
        errors, original_mse = validation(original, arrays)
        replay = []
        for r in (1, 2):
            saved = np.load(SOURCE / f'gdn/validation{r}_residuals.npy')
            difference = float(np.max(np.abs(errors[r] - saved)))
            replay.append({'record': r, 'maximum_difference': difference})
            write_json(OUT / 'replay.json', replay)
            assert np.array_equal(errors[r], saved)
        attention_rows = []
        targets = json.loads((DATA / 'columns.json').read_text())['targets']
        with torch.inference_mode():
            for r in (1, 2, 3):
                a, b = SPLITS['validation'] if r < 3 else (5, len(real[3]))
                indices = torch.from_numpy(np.linspace(a, b-1, 1024, dtype=int)).to(device)
                prediction, (_, _, attention) = original(histories(arrays[r], indices), return_attention=True)
                actual = arrays[r][indices, :15]
                for j, target in enumerate(targets):
                    attention_rows.append({'record': r, 'target': target,
                                           'mean_self_attention': float(attention[:, j, -1].mean()),
                                           'prediction_sd': float(prediction[:, j].std(correction=0)),
                                           'target_sd': float(actual[:, j].std(correction=0))})
        pd.DataFrame(attention_rows).to_csv(OUT / 'attention_and_variance.csv', index=False)
        fit_end = SPLITS['fit'][1]
        fit = torch.cat([arrays[1][:fit_end], arrays[2][:fit_end]])
        eligible = torch.cat([torch.arange(5, fit_end), torch.arange(fit_end+5, 2*fit_end)])
        recalibrated = copy.deepcopy(original)
        for module in (recalibrated.bn_graph, recalibrated.bn_output):
            module.reset_running_stats()
            module.momentum = None
            module.train()
        with torch.inference_mode():
            sample = eligible[::8].to(device)
            for offset in range(0, len(sample), 256):
                recalibrated(histories(fit, sample[offset:offset+256]))
        for first, second in zip(original.parameters(), recalibrated.parameters()):
            assert torch.equal(first, second)
        _, recalibrated_mse = validation(recalibrated, arrays)
        write_json(OUT / 'batchnorm_probe.json', {'original_validation_mse': original_mse,
                                                'fit_reestimated_validation_mse': recalibrated_mse,
                                                'fit_sampled_rows': len(sample), 'parameters_changed': False})
        del recalibrated
        torch.manual_seed(2021)
        torch.cuda.manual_seed_all(2021)
        model = SelfOnlyGDN().to(device)
        torch.manual_seed(2021)
        torch.cuda.manual_seed_all(2021)
        paired_initial = GDN().to(device)
        assert all(torch.equal(value, paired_initial.state_dict()[name]) for name, value in model.state_dict().items())
        del paired_initial
        optimizer = torch.optim.Adam(model.parameters(), lr=.001, weight_decay=0)
        best, best_epoch, updates, history = float('inf'), None, 0, []
        begin = time.perf_counter()
        for epoch in range(10):
            torch.manual_seed(2021 + epoch)
            torch.cuda.manual_seed_all(2021 + epoch)
            order = eligible[torch.randperm(len(eligible), generator=torch.Generator().manual_seed(2021+epoch))].to(device)
            model.train()
            loss_sum, seen, maximum_gradient = 0., 0, 0.
            for offset in range(0, len(order), 256):
                indices = order[offset:offset+256]
                batch = histories(fit, indices)
                before_rng = {'cpu': torch.get_rng_state(), 'cuda': torch.cuda.get_rng_state_all()}
                optimizer.zero_grad(set_to_none=True)
                output = model(batch)
                loss = torch.square(output[:, :15] - fit[indices, :15]).mean()
                assert torch.isfinite(output).all() and torch.isfinite(loss)
                loss.backward()
                gradient = torch.nn.utils.clip_grad_norm_(model.parameters(), float('inf'), error_if_nonfinite=True)
                optimizer.step()
                loss_sum += float(loss.detach()) * len(indices)
                seen += len(indices)
                maximum_gradient = max(maximum_gradient, float(gradient))
                updates += 1
            _, mse = validation(model, arrays)
            value = float(np.mean(mse))
            history.append({'epoch': epoch+1, 'updates': updates, 'training_mse': loss_sum/seen,
                            'validation1_mse': mse[0], 'validation2_mse': mse[1],
                            'validation_mse': value, 'maximum_gradient_norm': maximum_gradient})
            if value < best:
                best, best_epoch = value, epoch+1
                torch.save(model.state_dict(), OUT / 'checkpoint.pt')
            write_json(OUT / 'training.json', history)
            print(history[-1], flush=True)
        model.load_state_dict(torch.load(OUT / 'checkpoint.pt', map_location=device, weights_only=True))
        folder = OUT / 'self-only'
        folder.mkdir()
        errors = {}
        for role, r, a, b in period_segments(real):
            errors[role] = residuals(model, arrays[r], max(5, a), b)
            np.save(folder / f'{role}_residuals.npy', errors[role])
        summarize_normal(errors, folder, 'gdn-self-only')
        limits = json.loads((folder / 'thresholds.json').read_text())
        partial_shifts(model, real, limits['time'], folder, 'gdn-self-only', device)
        write_json(OUT / 'manifest.json', {'parameters': sum(p.numel() for p in model.parameters()),
            'original_updates': json.loads((SOURCE / 'manifest.json').read_text())['updates'],
            'updates': updates, 'best_epoch': best_epoch, 'best_validation_mse': best,
            'total_training_and_evaluation_seconds': time.perf_counter()-begin,
            'normal_only': True, 'attack_candidate': False, 'train4_used': False,
            'source_checkpoint_sha256': sha(SOURCE / 'checkpoint.pt'),
            'checkpoint_sha256': sha(OUT / 'checkpoint.pt'), 'protocol_sha256': sha(HERE / 'GDN_DIAGNOSIS_PROTOCOL.md')})
        write_json(OUT / 'status.json', {'status': 'COMPLETED', 'job_id': os.environ.get('SLURM_JOB_ID')})
    except Exception:
        write_json(OUT / 'status.json', {'status': 'FAILED', 'traceback': traceback.format_exc()})
        if model is not None:
            torch.save({'model': model.state_dict(), 'optimizer': optimizer.state_dict() if optimizer else None,
                        'batch': batch, 'pre_forward_rng': before_rng}, OUT / 'failure_state.pt')
        raise


if __name__ == '__main__':
    main()
