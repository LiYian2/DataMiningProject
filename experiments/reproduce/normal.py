"""Fresh HAI existing-context CATCH2021, PCA and IF; normal-only train and score."""
import argparse
import os
from pathlib import Path
import pickle
import sys
import time
import traceback
from types import SimpleNamespace
import json

# Match the original four-thread numerical runtime before importing NumPy/Torch.
for name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[name] = '4'
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
import torch

from common import CONTRACT, HERE, ROOT, PERIODS, TARGETS, WIDTH
from common import load_prepared, sha, snapshot, state_digest, versions, write_json


def seed(value):
    torch.manual_seed(value)
    torch.cuda.manual_seed_all(value)


def input_window(arrays, record, start):
    x = np.array(arrays[record][start:start + WIDTH], dtype=np.float32, order='C', copy=True)
    x[:, 29:] = 0
    assert x.shape == (WIDTH, 50) and np.isfinite(x).all()
    return x


def residuals_for(model, arrays, record, first, last):
    assert (last - first) % WIDTH == 0
    errors = []
    for start in range(first, last, WIDTH):
        model.eval()
        seed(2021 + record * 100000 + start // WIDTH)
        with torch.inference_mode():
            x = torch.from_numpy(input_window(arrays, record, start)[None]).cuda()
            output, frequency, dc = model(x)
            assert torch.isfinite(output).all() and torch.isfinite(frequency).all() and torch.isfinite(dc)
            errors.append((x - output)[0, :, :15].cpu().numpy().astype(np.float64))
    return np.ascontiguousarray(np.stack(errors), dtype=np.float32)


def energies(error):
    """Exact geometric-cover frequency score from the frozen scoring_ablation.py."""
    value = error.astype(np.float64).reshape(-1, 15)
    windows = value.reshape(-1, WIDTH, 15)
    freq = np.zeros_like(windows, dtype=np.float64)
    count = np.zeros(WIDTH, dtype=int)
    starts = range(0, WIDTH - 256 + 1, 32)
    for start in starts:
        count[start:start + 256] += 1
    assert (count > 0).all()
    for first in range(0, len(windows), 8):
        block, target = windows[first:first + 8], freq[first:first + 8]
        for start in starts:
            energy = np.abs(np.fft.fft(block[:, start:start + 256], axis=1)).mean(1)
            target[:, start:start + 256] += energy[:, None, :]
        target /= count[None, :, None]
    freq = freq.reshape(value.shape)
    assert np.isfinite(freq).all()
    time_energy = np.square(value)
    return dict(time=time_energy, frequency=freq, joint=time_energy + .05 * freq)


def save_normal(out, errors, forest_scores=None):
    baseline = forest_scores is not None
    scores = {role: {('pca-' if baseline else '') + form: energy.mean(1)
                     for form, energy in energies(error).items()} for role, error in errors.items()}
    if baseline:
        for role in scores:
            scores[role]['if'] = forest_scores[role]
    limits = {form: float(np.quantile(np.r_[scores['calibration1'][form], scores['calibration2'][form]], .99))
              for form in scores['calibration1']}
    rows, channels = [], []
    for role, error in errors.items():
        np.save(out / f'{"pca_" if baseline else ""}{role}_residuals.npy', error)
        mse = np.square(error.astype(np.float64).reshape(-1, 15)).mean(0)
        channels.extend(dict(period=role, target=name, mse=float(mse[j])) for j, name in enumerate(TARGETS))
        for form, score in scores[role].items():
            assert np.isfinite(score).all() and np.isfinite(limits[form])
            alarm = score > limits[form]
            row = dict(model=form if baseline else 'existing', period=role, points=len(score),
                       threshold=limits[form], normal_fpr=float(alarm.mean()), mean_score=float(score.mean()),
                       alarm_episodes_per_hour=float(np.diff(np.r_[False, alarm].astype(int)).clip(0).sum()
                                                     / (len(score) / 3600)))
            if not baseline:
                row['scoring'] = form
            rows.append(row)
            name = f'{form}_{role}_scores.npy' if baseline else f'{role}_{form}_scores.npy'
            np.save(out / name, score)
    pd.DataFrame(rows).to_csv(out / 'normal_scores.csv', index=False)
    pd.DataFrame(channels).to_csv(out / 'channel_mse.csv', index=False)
    write_json(out / 'thresholds.json', limits)


def baselines(arrays, out):
    out.mkdir()
    write_json(out / 'status.json', {'status': 'RUNNING'})
    fit = np.concatenate([arrays[r][:CONTRACT['splits']['fit'][1], :15] for r in (1, 2)])
    assert fit.shape == (393216, 15) and fit.dtype == np.float32
    pca = PCA(n_components=.95, svd_solver='full').fit(fit)
    forest = IsolationForest(n_estimators=100, max_samples=256, random_state=2021, n_jobs=4).fit(fit)
    with (out / 'models.pkl').open('xb') as stream:
        pickle.dump({'pca': pca, 'if': forest}, stream)
    errors, scores = {}, {}
    for role, record, first, last in PERIODS:
        target = np.array(arrays[record][first:last, :15], order='C')
        errors[role] = np.ascontiguousarray(target - pca.inverse_transform(pca.transform(target)), dtype=np.float32)
        scores[role] = -forest.score_samples(target)
    save_normal(out, errors, scores)
    write_json(out / 'manifest.json', dict(fit_points=len(fit), features=15, pca_components=int(pca.n_components_),
        pca_explained_variance=float(pca.explained_variance_ratio_.sum()), models_sha256=sha(out / 'models.pkl'),
        normal_only=True, attack_data_used=False, train4_used=False))
    write_json(out / 'status.json', {'status': 'COMPLETED'})


def catch(arrays, out, root):
    out.mkdir()
    write_json(out / 'status.json', {'status': 'RUNNING'})
    sys.path.insert(0, str(root / 'CATCH'))
    sys.path.insert(0, str(root / 'experiments/context'))
    from ts_benchmark.baselines.catch.models.CATCH_model import CATCHModel
    from trained_mask_model import install_control, target_loss

    torch.set_num_threads(4)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    config = SimpleNamespace(**json.loads((HERE / 'backbone_config.json').read_text()))
    write_json(out / 'backbone_config.json', vars(config))
    starts = np.arange(0, CONTRACT['splits']['fit'][1] - WIDTH + 1, CONTRACT['training_stride'])
    pairs = np.concatenate([np.c_[np.full(len(starts), r), starts] for r in (1, 2)])
    np.save(out / 'training_windows.npy', pairs)
    model = optimizer = batch = before_rng = None
    started = time.perf_counter()
    try:
        seed(2021)
        model = CATCHModel(config)
        initial = state_digest(model.state_dict())
        assert initial == CONTRACT['initial_state_sha256'], 'Initializer differs; stop before training.'
        assert sum(p.numel() for p in model.parameters()) == CONTRACT['parameters']
        install_control(model, 'frequency')
        model.cuda()
        # This is the research strict-attention hook, not unmodified official attention.
        handles = [attention.fn.attend.register_forward_pre_hook(
            lambda module, args: (args[0].masked_fill(model.mask_generator.last_mask[:, None] == 0, float('-inf')),))
            for attention, _ in model.frequency_transformer.transformer.layers]
        main_params = [p for name, p in model.named_parameters() if 'mask_generator' not in name]
        optimizer = torch.optim.Adam([dict(params=main_params, lr=1e-4),
                                      dict(params=model.mask_generator.parameters(), lr=1e-5)])
        best, best_epoch, history, updates, times = float('inf'), None, [], 0, []
        for epoch in range(CONTRACT['epochs']):
            order = np.random.default_rng(2021 + epoch).permutation(len(pairs))
            np.save(out / f'epoch{epoch + 1}_order.npy', order)
            losses = []
            for step, offset in enumerate(range(0, len(order), CONTRACT['batch_size'])):
                tick = time.perf_counter()
                model.train()
                block = [input_window(arrays, int(r), int(a)) for r, a in pairs[order[offset:offset + 32]]]
                batch = torch.from_numpy(np.stack(block)).cuda()
                seed(2021 + epoch * 100000 + step)
                before_rng = dict(cpu=torch.get_rng_state(), cuda=torch.cuda.get_rng_state_all())
                optimizer.zero_grad(set_to_none=True)
                output, frequency, dc = model(batch)
                assert torch.isfinite(output).all() and torch.isfinite(frequency).all() and torch.isfinite(dc)
                rec = target_loss(output, batch)
                loss = rec + config.dc_lambda * dc
                assert torch.isfinite(loss)
                loss.backward()
                norm = torch.nn.utils.clip_grad_norm_(model.parameters(), float('inf'), error_if_nonfinite=True)
                optimizer.step()
                updates += 1
                losses.append([float(loss.detach()), float(rec.detach()), float(dc.detach()), float(norm)])
                times.append(time.perf_counter() - tick)
                del output, frequency, dc, rec, loss, norm
                if updates == 20:
                    profile = dict(median_step_seconds=float(np.median(times[3:])),
                        projected_training_seconds=float(np.median(times[3:]) * CONTRACT['updates']),
                        peak_gpu_allocated_bytes=torch.cuda.max_memory_allocated())
                    write_json(out / 'profile.json', profile)
                    print('PROFILE', profile, flush=True)
            values = [float(np.square(residuals_for(model, arrays, r, *CONTRACT['splits']['validation'])
                                      .astype(np.float64)).mean()) for r in (1, 2)]
            validation = float(np.mean(values))
            assert np.isfinite(validation)
            history.append(dict(epoch=epoch + 1, updates=updates, training_loss=float(np.mean(losses, axis=0)[0]),
                target_loss=float(np.mean(losses, axis=0)[1]), contrastive_loss=float(np.mean(losses, axis=0)[2]),
                maximum_gradient_norm=float(np.max(losses, axis=0)[3]), validation1_mse=values[0],
                validation2_mse=values[1], validation_mse=validation))
            if validation < best:
                best, best_epoch = validation, epoch + 1
                torch.save(model.state_dict(), out / 'checkpoint.pt')
            write_json(out / 'training.json', history)
            print(history[-1], flush=True)
        assert updates == CONTRACT['updates']
        del optimizer
        optimizer = None
        model.zero_grad(set_to_none=True)
        model.load_state_dict(torch.load(out / 'checkpoint.pt', map_location='cpu', weights_only=True))
        errors = {role: residuals_for(model, arrays, r, a, b) for role, r, a, b in PERIODS}
        save_normal(out, errors)
        write_json(out / 'manifest.json', dict(seed=2021, evaluation_rng_base=2021, updates=updates,
            initial_state_sha256=initial, selected_state_sha256=state_digest(model.state_dict()),
            parameters=CONTRACT['parameters'], best_epoch=best_epoch, best_validation_mse=best,
            elapsed_seconds=time.perf_counter() - started, checkpoint_sha256=sha(out / 'checkpoint.pt'),
            gpu=torch.cuda.get_device_name(0), peak_gpu_allocated_bytes=torch.cuda.max_memory_allocated(),
            normal_only=True, attack_data_used=False, train4_used=False))
        for handle in handles:
            handle.remove()
        write_json(out / 'status.json', {'status': 'COMPLETED'})
    except Exception:
        write_json(out / 'status.json', {'status': 'FAILED', 'traceback': traceback.format_exc()})
        if model is not None:
            torch.save(dict(model=model.state_dict(), optimizer=optimizer.state_dict() if optimizer else None,
                            batch=batch, pre_forward_rng=before_rng), out / 'failure_state.pt')
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=ROOT)
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    write_json(out / 'status.json', {'status': 'RUNNING'})
    try:
        assert torch.cuda.is_available(), 'Run this recipe in the allocated GPU container.'
        snapshot(out, args.root.resolve())
        arrays = load_prepared(args.data.resolve())
        baselines(arrays, out / 'baselines')
        catch(arrays, out / 'catch', args.root.resolve())
        write_json(out / 'manifest.json', dict(versions=versions(), data_manifest_sha256=sha(args.data / 'manifest.json'),
            contract_sha256=sha(HERE / 'contract.json'), historical_results_read=False,
            normal_only=True, attack_data_used=False, train4_used=False,
            scope='Fresh normal training and scoring; no synthetic or attack evaluation.'))
        write_json(out / 'status.json', {'status': 'COMPLETED'})
    except Exception:
        write_json(out / 'status.json', {'status': 'FAILED', 'traceback': traceback.format_exc()})
        raise


if __name__ == '__main__':
    main()
