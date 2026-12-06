"""Bounded local-CPU construction, training and blind-test evaluation for Extension A."""
import argparse
import csv
import hashlib
import json
import os
import platform
import resource
import signal
import subprocess
import sys
import time
import traceback
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import average_precision_score

from data import CONFIG, HERE, split, alter, known_score, truth_masks
from backbone import build, train_losses, predict
from baselines import Baselines

ROOT = HERE.parents[1]


def sha(path):
    with Path(path).open('rb') as handle:
        return hashlib.file_digest(handle, 'sha256').hexdigest()


def write(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False)+'\n')


def table(path, rows):
    keys = list(dict.fromkeys(k for row in rows for k in row))
    with Path(path).open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=keys, lineterminator='\n')
        writer.writeheader(); writer.writerows(rows)


def state_hash(model):
    digest = hashlib.sha256()
    for name, value in model.state_dict().items():
        digest.update(name.encode()); digest.update(value.detach().cpu().numpy().tobytes())
    return digest.hexdigest()


def verify_source():
    frozen = json.loads((HERE/'FREEZE.json').read_text())
    for name, digest in frozen['sha256'].items():
        assert sha(ROOT/name) == digest, f'Frozen source changed: {name}'
    return sha(HERE/'FREEZE.json')


def train_one(out, arm, replicate, fit, validation):
    start_time = time.perf_counter()
    target = out/f'fit-{replicate}-{arm}'
    target.mkdir(exist_ok=False)
    model = build(arm, replicate)
    initial_hash = state_hash(model)
    mask_params = list(model.mask_generator.parameters())
    main_params = [p for name, p in model.named_parameters() if not name.startswith('mask_generator.')]
    optimizer = torch.optim.Adam(main_params, lr=CONFIG['learning_rate'])
    mask_optimizer = torch.optim.Adam(mask_params, lr=CONFIG['mask_learning_rate'])
    best, best_epoch, updates = float('inf'), None, 0
    history = []
    batch_size = CONFIG['batch_size']
    batches = len(fit)//batch_size
    mask_every = max(1, min(batches//10, 100))
    order_hash = hashlib.sha256()
    for epoch in range(CONFIG['epochs']):
        order = np.random.default_rng(replicate+epoch).permutation(len(fit))
        order_hash.update(order.tobytes())
        losses = []
        model.train()
        for step, begin in enumerate(range(0, len(fit), batch_size)):
            if time.perf_counter()-start_time > CONFIG['cpu_seconds_limit_per_fit']:
                raise TimeoutError(f'CPU fit budget exceeded: {replicate}/{arm}; no GPU fallback')
            x = torch.from_numpy(fit[order[begin:begin+batch_size]])
            torch.manual_seed(replicate+epoch*10000+step)
            optimizer.zero_grad(set_to_none=True)
            prediction, spectrum, dc = model(x)
            loss, mse, frequency = train_losses(model, x, prediction, spectrum, dc)
            if not torch.isfinite(loss):
                raise FloatingPointError(f'Nonfinite loss: {replicate}/{arm}/{epoch}/{step}')
            # Literal released ordering: update accumulated earlier mask gradients.
            if (step+1) % mask_every == 0:
                mask_optimizer.step(); mask_optimizer.zero_grad(set_to_none=True)
            loss.backward()
            if not all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None):
                raise FloatingPointError('Nonfinite gradient')
            optimizer.step(); updates += 1
            losses.append([float(loss.detach()), float(mse.detach()), float(frequency.detach()), float(dc.detach())])
        _, validation_scores, _ = predict(model, validation, replicate+500000)
        value = float(validation_scores['time'].mean())
        if value < best:
            best, best_epoch = value, epoch+1
            torch.save(model.state_dict(), target/'checkpoint.pt')
        row = dict(replicate=replicate, arm=arm, epoch=epoch+1, updates=updates,
                   train_loss=float(np.mean(losses, axis=0)[0]), train_mse=float(np.mean(losses, axis=0)[1]),
                   train_frequency=float(np.mean(losses, axis=0)[2]), train_dc=float(np.mean(losses, axis=0)[3]),
                   validation_mse=value)
        history.append(row)
        table(target/'history.csv', history)
        if (epoch+1)%5 == 0:
            print(json.dumps(dict(stage='train', replicate=replicate, arm=arm, epoch=epoch+1,
                                  validation_mse=value, seconds=round(time.perf_counter()-start_time, 1))), flush=True)
    result = dict(replicate=replicate, arm=arm, epochs=CONFIG['epochs'], updates=updates,
                  selected_epoch=best_epoch, validation_mse=best,
                  initial_state_sha256=initial_hash, training_order_sha256=order_hash.hexdigest(),
                  parameters=sum(p.numel() for p in model.parameters()),
                  checkpoint_sha256=sha(target/'checkpoint.pt'),
                  seconds=time.perf_counter()-start_time,
                  process_cumulative_max_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                  device='cpu', mask_update_every=mask_every)
    write(target/'manifest.json', result)
    return result


def metrics(clean, candidate, threshold, anomalous):
    before, after = clean > threshold, candidate > threshold
    result = dict(threshold=float(threshold), examples=len(clean), clean_fpr=float(before.mean()),
                  alarm_fraction=float(after.mean()), newly_alarming_fraction=float((after & ~before).mean()),
                  paired_score_change_mean=float(np.mean(candidate-clean)))
    if anomalous:
        result.update(ap=float(average_precision_score(np.r_[np.zeros(len(clean)), np.ones(len(clean))],
                                                       np.r_[clean, candidate])),
                      detected=int(after.sum()), clean_false_positives=int(before.sum()))
    else:
        result.update(ap=None, detected=None, clean_false_positives=int(before.sum()))
    return result


def evaluate(out, training):
    frozen_weights = {f"fit-{r['replicate']}-{r['arm']}/checkpoint.pt": r['checkpoint_sha256'] for r in training}
    write(out/'test_entrance.json', dict(all_fits_completed=len(training), expected_fits=18,
                                        test_records_generated=False, checkpoint_sha256=frozen_weights))
    results, thresholds, diagnostics, certificates = [], [], [], []
    for replicate in CONFIG['replicates']:
        data = np.load(out/f'normal-{replicate}.npz')
        classical = Baselines(data['fit'])
        calibrated = classical.score(data['calibration'])
        calibrations = {name: {'score': values} for name, values in calibrated.items()}
        # All thresholds in this replicate precede its test generation.
        for arm in CONFIG['arms']:
            model = build(arm, replicate)
            model.load_state_dict(torch.load(out/f'fit-{replicate}-{arm}/checkpoint.pt', weights_only=True))
            _, forms, _ = predict(model, data['calibration'], replicate+500000)
            calibrations[arm] = forms
        limits = {}
        for method, forms in calibrations.items():
            limits[method] = {}
            for form, values in forms.items():
                limit = float(np.quantile(values, 1-CONFIG['calibration_alpha'], method='linear'))
                limits[method][form] = limit
                thresholds.append(dict(replicate=replicate, method=method, form=form, threshold=limit,
                                       calibration_windows=len(values), calibration_fpr=float((values>limit).mean())))
        write(out/f'thresholds-{replicate}.json', dict(test_generated=False, limits=limits))

        clean = split(replicate, 'test')
        cases = {'clean': clean, **{family: alter(clean, family) for family in CONFIG['families']}}
        np.savez_compressed(out/f'test-{replicate}.npz', **cases)
        clean_power = np.abs(np.fft.rfft(clean.astype(np.float64), axis=1))
        known_clean = known_score(clean)
        for family, values in cases.items():
            difference = np.abs(np.abs(np.fft.rfft(values.astype(np.float64), axis=1))-clean_power)
            invariant = family != 'amplitude2'
            max_error = float(difference.max())
            assert not invariant or max_error < 1e-5
            known = known_score(values)
            benign = family == 'clean' or family in CONFIG['benign_families']
            if benign:
                np.testing.assert_allclose(known, known_clean, rtol=1e-6, atol=1e-7)
            certificates.append(dict(replicate=replicate, family=family, power_preserving=invariant,
                                     max_power_magnitude_difference=max_error,
                                     input_change_rms=float(np.sqrt(np.square(values.astype(float)-clean).mean())),
                                     known_score_mean=float(known.mean()), benign=benign))

        saved_scores = {}
        baseline_scores = {family: classical.score(values) for family, values in cases.items()}
        for method in calibrated:
            for family in cases:
                saved_scores[f'{method}/score/{family}'] = baseline_scores[family][method]
                anomalous = family != 'clean' and family not in CONFIG['benign_families']
                results.append(dict(replicate=replicate, method=method, form='score', family=family,
                                    anomalous=anomalous,
                                    **metrics(baseline_scores['clean'][method], baseline_scores[family][method],
                                              limits[method]['score'], anomalous)))

        for arm in CONFIG['arms']:
            model = build(arm, replicate)
            model.load_state_dict(torch.load(out/f'fit-{replicate}-{arm}/checkpoint.pt', weights_only=True))
            model_before = state_hash(model)
            base_prediction, base_scores, base_probability = predict(model, clean, replicate+500000)
            true = truth_masks().astype(bool)
            off_diagonal = ~np.eye(8, dtype=bool)
            mean_probability = base_probability.mean(0)
            np.save(out/f'mask-probability-{replicate}-{arm}.npy', mean_probability)
            diagnostics.append(dict(replicate=replicate, method=arm, family='clean',
                generator_used=arm in ('released', 'frequency', 'shared'),
                true_edge_probability=float(mean_probability[true & off_diagonal].mean()),
                other_edge_probability=float(mean_probability[~true & off_diagonal].mean()),
                normal_mse=float(base_scores['time'].mean())))
            for family, values in cases.items():
                if family == 'clean':
                    prediction, forms = base_prediction, base_scores
                else:
                    prediction, forms, _ = predict(model, values, replicate+500000)
                    dx = (values-clean).astype(np.float64)
                    dp = (prediction-base_prediction).astype(np.float64)
                    norm2 = np.square(dx).sum((1, 2))
                    assert (norm2 > 0).all()
                    diagnostics.append(dict(replicate=replicate, method=arm, family=family,
                        prediction_follow_gain=float(((dp*dx).sum((1, 2))/norm2).mean()),
                        residual_response_ratio=float(np.sqrt(np.square(dx-dp).sum((1, 2))/norm2).mean())))
                anomalous = family != 'clean' and family not in CONFIG['benign_families']
                for form, scores in forms.items():
                    saved_scores[f'{arm}/{form}/{family}'] = scores
                    results.append(dict(replicate=replicate, method=arm, form=form, family=family,
                                        anomalous=anomalous,
                                        **metrics(base_scores[form], scores, limits[arm][form], anomalous)))
            assert model_before == state_hash(model)
            print(json.dumps(dict(stage='evaluate', replicate=replicate, arm=arm, families=len(cases))), flush=True)
        np.savez_compressed(out/f'scores-{replicate}.npz', **saved_scores)
        table(out/'metrics.csv', results)
        table(out/'thresholds.csv', thresholds)
        table(out/'diagnostics.csv', diagnostics)
        table(out/'construction.csv', certificates)

    grouped = defaultdict(list)
    for row in results:
        grouped[(row['method'], row['form'], row['family'])].append(row)
    summary = []
    for (method, form, family), rows in grouped.items():
        assert len(rows) == 3
        row = dict(method=method, form=form, family=family, replicates=3)
        for key in ('ap', 'clean_fpr', 'alarm_fraction', 'newly_alarming_fraction'):
            values = [r[key] for r in rows if r[key] is not None]
            row[key+'_mean'] = float(np.mean(values)) if values else None
            row[key+'_sd'] = float(np.std(values, ddof=1)) if values else None
        summary.append(row)
    table(out/'summary.csv', summary)
    contrasts = []
    indexed = {(r['replicate'], r['method'], r['form'], r['family']): r for r in results}
    for replicate in CONFIG['replicates']:
        for family in CONFIG['primary_families']:
            candidate = indexed[(replicate, 'frequency', 'joint', family)]
            for control in ('released', 'shared', 'independent', 'all_open', 'oracle_mask'):
                reference = indexed[(replicate, control, 'joint', family)]
                contrasts.append(dict(replicate=replicate, family=family, contrast='frequency-minus-'+control,
                    ap_difference=candidate['ap']-reference['ap'],
                    recall_difference=candidate['alarm_fraction']-reference['alarm_fraction'],
                    fpr_difference=candidate['clean_fpr']-reference['clean_fpr']))
    table(out/'contrasts.csv', contrasts)
    gates = {}
    for replicate in CONFIG['replicates']:
        for family in CONFIG['primary_families']:
            row = indexed[(replicate, 'known_relation', 'score', family)]
            gates[f'{replicate}/{family}/known_recall_ge95pct'] = row['alarm_fraction'] >= .95
        for family in ('clean', *CONFIG['benign_families']):
            row = indexed[(replicate, 'known_relation', 'score', family)]
            gates[f'{replicate}/{family}/known_fpr_le8pct'] = row['alarm_fraction'] <= .08
    write(out/'construction_gates.json', dict(all_pass=all(gates.values()), conditions=gates,
                                            model_promotion=False, scope='Synthetic construction only'))
    for name, digest in frozen_weights.items():
        assert sha(out/name) == digest
    return dict(metric_rows=len(results), threshold_rows=len(thresholds), construction_rows=len(certificates),
                construction_gates_pass=all(gates.values()))


def execute(out, preflight_only):
    began = time.perf_counter()
    freeze = verify_source()
    torch.set_num_threads(CONFIG['threads'])
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    environment = dict(python=platform.python_version(), numpy=np.__version__, torch=torch.__version__,
                       interpreter=sys.executable, device='cpu', cuda_used=False,
                       source_commit=subprocess.check_output(['git', '-C', str(ROOT), 'rev-parse', 'HEAD'], text=True).strip(),
                       source_freeze_sha256=freeze, threads=CONFIG['threads'])
    write(out/'environment.json', environment)
    if preflight_only:
        from data import make_normal
        x = torch.from_numpy(make_normal(999, CONFIG['batch_size']))
        model = build('frequency', 999)
        optimizer = torch.optim.Adam(model.parameters(), lr=CONFIG['learning_rate'])
        tick = time.perf_counter()
        for step in range(20):
            optimizer.zero_grad(); prediction, frequency, dc = model(x)
            loss, _, _ = train_losses(model, x, prediction, frequency, dc)
            assert torch.isfinite(loss)
            loss.backward(); optimizer.step()
        elapsed = time.perf_counter()-tick
        write(out/'profile.json', dict(fixture_only=True, formal_test_generated=False, updates=20,
                                      seconds=elapsed, seconds_per_update=elapsed/20,
                                      rough_training_seconds_18fits=elapsed/20*(CONFIG['split_sizes']['fit']//CONFIG['batch_size'])*CONFIG['epochs']*18,
                                      parameters=sum(p.numel() for p in model.parameters())))
        return
    normal_hashes, training = {}, []
    for replicate in CONFIG['replicates']:
        normal = {role: split(replicate, role) for role in ('fit', 'validation', 'calibration')}
        path = out/f'normal-{replicate}.npz'
        np.savez_compressed(path, **normal)
        normal_hashes[path.name] = sha(path)
        for arm in CONFIG['arms']:
            result = train_one(out, arm, replicate, normal['fit'], normal['validation'])
            training.append(result); table(out/'training.csv', training)
        rows = training[-len(CONFIG['arms']):]
        assert len({r['initial_state_sha256'] for r in rows}) == 1
        assert len({r['training_order_sha256'] for r in rows}) == 1
        assert all(r['updates'] == CONFIG['epochs']*(len(normal['fit'])//CONFIG['batch_size']) for r in rows)
    numerical = evaluate(out, training)
    assert freeze == verify_source()
    assert all(sha(out/name) == digest for name, digest in normal_hashes.items())
    products = {str(p.relative_to(out)): sha(p) for p in sorted(out.rglob('*')) if p.is_file() and p.name != 'status.json'}
    write(out/'manifest.json', dict(status='COMPLETED', **environment, **numerical,
        seconds=time.perf_counter()-began, fits=len(training), optimizer_updates=sum(r['updates'] for r in training),
        hpc_jobs=0, gpu_jobs=0, output_sha256=products))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--preflight', action='store_true')
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    write(args.out/'status.json', dict(status='RUNNING', pid=os.getpid()))
    try:
        execute(args.out.resolve(), args.preflight)
    except BaseException:
        write(args.out/'status.json', dict(status='FAILED', traceback=traceback.format_exc()))
        raise
    write(args.out/'status.json', dict(status='COMPLETED'))
    print('COMPLETED', args.out, flush=True)
