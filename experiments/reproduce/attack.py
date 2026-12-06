"""Close one raw-normal fit → raw-attack R50 evaluation chain without retraining."""
import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import pickle
import shutil
import sys
import time
import traceback
from types import SimpleNamespace

for name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[name] = '4'
import numpy as np
import pandas as pd
import torch

from common import CONTRACT, HERE, ROOT, WIDTH, load_prepared, sha, snapshot, state_digest, versions, write_json
from normal import energies, residuals_for, seed
from prepare import read_features
from attack_metrics import compare_reference, read_labels, score_predictions

ASSETS = HERE / 'attack_assets'
BARRIER = 'ALL3_FORMS_BOTH_RECORDS_SAVED_BEFORE_LABEL_LOAD'


def freeze(root, normal, out, contract):
    data, run = normal / 'data', normal / 'run'
    for folder in (data, run, run / 'catch'):
        assert json.loads((folder / 'status.json').read_text())['status'] == 'COMPLETED'
    preparation = json.loads((data / 'manifest.json').read_text())
    execution = json.loads((run / 'manifest.json').read_text())
    fit = json.loads((run / 'catch/manifest.json').read_text())
    assert preparation['historical_results_read'] is execution['historical_results_read'] is False
    assert preparation['train4_used'] is preparation['attack_data_used'] is False
    assert execution['normal_only'] and execution['versions'] == versions()
    assert fit['seed'] == 2021 and fit['updates'] == 1152 and fit['parameters'] == 386726720
    assert fit['normal_only'] and fit['attack_data_used'] is fit['train4_used'] is False
    assert preparation['contract_sha256'] == sha(HERE / 'contract.json')
    assert execution['data_manifest_sha256'] == sha(data / 'manifest.json')
    assert sha(data / 'scaler.pkl') == preparation['scaler_sha256']
    snapshot(out, root)
    inventory = json.loads((out / 'source_sha256.json').read_text())
    for path in [HERE / 'attack.sbatch', *sorted(ASSETS.iterdir())]:
        relative = str(path.relative_to(ROOT))
        destination = out / 'source' / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, destination)
        inventory[relative] = sha(path)
    write_json(out / 'source_sha256.json', inventory)
    trained_sources = json.loads((run / 'source_sha256.json').read_text())
    for name in ('common.py', 'normal.py', 'prepare.py', 'contract.json', 'backbone_config.json', 'runtime_source.json'):
        relative = f'experiments/reproduce/{name}'
        assert inventory[relative] == trained_sources[relative], f'Changed clean-run helper: {name}'
    for name, expected in json.loads((HERE / 'runtime_source.json').read_text()).items():
        assert inventory[name] == trained_sources[name] == expected
    for name in ('pyproject.toml', 'uv.lock'):
        assert inventory[name] == trained_sources[name], f'Changed locked environment source: {name}'
    inputs = {}
    for name, expected in contract['asset_sha256'].items():
        assert sha(HERE / name) == expected, name
    for name, expected in contract['raw_files'].items():
        path = root / name
        assert path.stat().st_size == expected['bytes'] and sha(path) == expected['sha256'], name
        inputs[str(path)] = expected['sha256']  # Label bytes are authenticated, not parsed.
    files = [data / 'scaler.pkl', data / 'columns.json', data / 'manifest.json', run / 'manifest.json',
             run / 'catch/checkpoint.pt', run / 'catch/manifest.json', run / 'catch/backbone_config.json',
             run / 'catch/thresholds.json', run / 'catch/validation1_residuals.npy']
    files += [run / f'catch/validation1_{form}_scores.npy' for form in contract['score_forms']]
    files += [data / name for name in preparation['cache_sha256']]
    for path in files:
        inputs[str(path)] = sha(path)
    assert inputs[str(run / 'catch/checkpoint.pt')] == fit['checkpoint_sha256']
    config = json.loads((run / 'catch/backbone_config.json').read_text())
    assert config == json.loads((HERE / 'backbone_config.json').read_text())
    thresholds = json.loads((run / 'catch/thresholds.json').read_text())
    assert set(thresholds) == set(contract['score_forms'])
    assert all(np.isfinite(value) and value >= 0 for value in thresholds.values())
    write_json(out / 'freeze.json', dict(input_sha256=inputs, source_sha256=inventory,
        asset_sha256=contract['asset_sha256'], normal_run=str(normal), thresholds=thresholds,
        training_updates=0, threshold_updates=0, labels_parsed=False))
    return config, thresholds, fit, inputs, inventory


def raw_inputs(root, data, out, contract):
    with (data / 'scaler.pkl').open('rb') as stream:
        scaler = pickle.load(stream)
    columns = json.loads((data / 'columns.json').read_text())
    base = CONTRACT['targets'] + CONTRACT['existing_context']
    assert columns['base'] == base and columns['all'] == base + CONTRACT['extra_context']
    assert list(scaler.feature_names_in_) == columns['all'] and len(base) == 29
    arrays, timestamps, metadata = {}, {}, []
    for record in (1, 2):
        expected = contract['records'][str(record)]
        raw = read_features(root / f'dataset/hai-23.05/hai-test{record}.csv', 86)
        assert not any('label' in name.lower() or 'attack' in name.lower() for name in raw)
        assert len(raw) == expected['rows'] and str(raw.index[0]) == expected['start']
        assert str(raw.index[-1]) == expected['end']
        n = expected['prefix_rows']
        assert n == len(raw) // WIDTH * WIDTH
        # All active29 columns belong to HAI. Inactive raw slots use their fitted
        # means, then are explicitly zeroed; no HAIEnd attack values are read.
        frame = pd.DataFrame(np.broadcast_to(scaler.mean_, (n, 50)).copy(), columns=columns['all'])
        values = raw.iloc[:n][base].to_numpy(dtype=np.float64, copy=True)
        frame.iloc[:, :29] = values
        x = np.ascontiguousarray(scaler.transform(frame), dtype=np.float32)
        expected_base = values.copy(); expected_base -= scaler.mean_[:29]; expected_base /= scaler.scale_[:29]
        assert np.array_equal(x[:, :29], expected_base.astype(np.float32))
        x[:, 29:] = 0
        assert np.isfinite(x).all() and x.flags.c_contiguous and np.all(x[:, 29:] == 0)
        path = out / f'test{record}_existing.npy'
        np.save(path, x)
        arrays[record], timestamps[record] = x, raw.index.copy()
        metadata.append(dict(record=record, rows=n, shape=list(x.shape), sha256=sha(path),
            prefix_start=str(raw.index[0]), prefix_end=str(raw.index[n - 1]),
            columnwise_scaler_exact=True, zero_padding_exact=True))
    write_json(out / 'attack_inputs.json', dict(records=metadata, base_columns=base,
        inactive_slots=21, end_attack_files_read=False, labels_parsed=False, scaler_refitted=False))
    return arrays, timestamps


def predict(root, normal, arrays, out, config, fit):
    sys.path.insert(0, str(root / 'CATCH'))
    sys.path.insert(0, str(root / 'experiments/context'))
    from ts_benchmark.baselines.catch.models.CATCH_model import CATCHModel
    from trained_mask_model import install_control
    model = CATCHModel(SimpleNamespace(**config))
    install_control(model, 'frequency')
    model.load_state_dict(torch.load(normal / 'run/catch/checkpoint.pt', map_location='cpu', weights_only=True))
    before = state_digest(model.state_dict())
    assert before == fit['selected_state_sha256'] and all(p.requires_grad for p in model.parameters())
    model.cuda().eval()
    handles = [attention.fn.attend.register_forward_pre_hook(
        lambda module, args: (args[0].masked_fill(model.mask_generator.last_mask[:, None] == 0, float('-inf')),))
        for attention, _ in model.frequency_transformer.transformer.layers]
    actual = residuals_for(model, load_prepared(normal / 'data'), 1, *CONTRACT['splits']['validation'])
    np.save(out / 'validation1_actual.npy', actual)
    replay = []
    for name, values in {'residuals': actual, **{f'{form}_scores': energy.mean(1)
                       for form, energy in energies(actual).items()}}.items():
        expected = np.load(normal / f'run/catch/validation1_{name}.npy')
        exact = values.dtype == expected.dtype and np.array_equal(values, expected)
        replay.append(dict(kind=name, exact=exact,
            maximum_absolute_difference=float(np.max(np.abs(values.astype(np.float64) - expected)))))
        write_json(out / 'normal_replay.json', replay)
        assert exact, 'Fresh normal replay differs; preserve actual residuals and stop.'
    predictions = {}
    for record, values in arrays.items():
        blocks = []
        for window in range(len(values) // WIDTH):
            seed(2021 + record * 1000000 + window)
            with torch.inference_mode():
                x = torch.from_numpy(np.array(values[window * WIDTH:(window + 1) * WIDTH],
                                             dtype=np.float32, order='C', copy=True)[None]).cuda()
                output, frequency, dc = model(x)
                assert torch.isfinite(output).all() and torch.isfinite(frequency).all() and torch.isfinite(dc)
                blocks.append((x - output)[0, :, :15].cpu().numpy().copy())
        residual = np.ascontiguousarray(np.stack(blocks), dtype=np.float32)
        path = out / f'reference-2021_test{record}_residuals.npy'
        np.save(path, residual); predictions[path.name] = sha(path)
        for form, energy in energies(residual).items():
            score = energy.mean(1)
            assert score.shape == (len(values),) and np.isfinite(score).all()
            path = out / f'reference-2021-{form}_test{record}_scores.npy'
            np.save(path, score); predictions[path.name] = sha(path)
    after = state_digest(model.state_dict())
    assert before == after and all(p.grad is None and p.requires_grad for p in model.parameters())
    write_json(out / 'model_state_checks.json', dict(before=before, after=after, exact=True,
        all_gradients_none=True, requires_grad_flags_preserved=True))
    for handle in handles:
        handle.remove()
    assert len(predictions) == 8
    write_json(out / 'prediction_status.json', dict(status=BARRIER, prediction_sha256=predictions,
        residual_arrays=2, score_arrays=6, labels_parsed=False))
    return predictions, after


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=ROOT)
    parser.add_argument('--normal', type=Path, default=ROOT / 'results/reproduce/hai-normal-2021-v1/artifacts')
    parser.add_argument('--out', type=Path, default=ROOT / 'results/reproduce/hai-attack-2021-v1')
    args = parser.parse_args()
    assert __debug__, 'Run without python -O.'
    root, normal, out = args.root.resolve(), args.normal.resolve(), args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    started, phase = time.perf_counter(), 'freeze'
    write_json(out / 'status.json', dict(status='RUNNING', job_id=os.environ.get('SLURM_JOB_ID')))
    try:
        torch.set_num_threads(4)
        torch.backends.cudnn.benchmark = False; torch.backends.cudnn.deterministic = True
        assert torch.cuda.is_available() and 'A40' in torch.cuda.get_device_name(0)
        torch.cuda.reset_peak_memory_stats()
        contract = json.loads((HERE / 'attack_contract.json').read_text())
        assert contract['seed'] == 2021 and contract['warmup_excluded'] == 8
        config, thresholds, fit, inputs, sources = freeze(root, normal, out, contract)
        phase = 'raw_features'
        arrays, timestamps = raw_inputs(root, normal / 'data', out, contract)
        phase = 'normal_replay_and_attack_predictions'
        predictions, state = predict(root, normal, arrays, out, config, fit)
        phase = 'original_labels_and_metrics'
        assert json.loads((out / 'prediction_status.json').read_text())['status'] == BARRIER
        assert all(sha(out / name) == digest for name, digest in predictions.items())
        labels = read_labels(root, timestamps, out, contract)
        eligibility = pd.read_csv(ASSETS / 'event_eligibility.csv', keep_default_na=False)
        counts = score_predictions(out, labels, eligibility, thresholds, CONTRACT['targets'], energies)
        assert counts == contract['reference_tables']
        phase = 'reference_comparison'
        comparison = compare_reference(out, ASSETS, thresholds, state, counts)
        # No source, threshold, raw input, checkpoint or versioned asset changed.
        assert all(sha(Path(name)) == digest for name, digest in inputs.items())
        for name, digest in sources.items():
            path = Path(name)
            source = HERE / path.relative_to('experiments/reproduce') if path.is_relative_to('experiments/reproduce') else root / path
            assert sha(source) == digest, f'Changed source: {source}'
        write_json(out / 'manifest.json', dict(all_exact=comparison['all_exact'], rows=counts,
            completed_utc=datetime.now(timezone.utc).isoformat(), job_id=os.environ.get('SLURM_JOB_ID'),
            elapsed_seconds=time.perf_counter() - started, gpu=torch.cuda.get_device_name(0), versions=versions(),
            peak_gpu_allocated_bytes=torch.cuda.max_memory_allocated(), normal_run=str(normal),
            selected_state_sha256=state, training_updates=0, threshold_updates=0, train4_used=False,
            historical_model_or_array_reads=False, raw_feature_files=2, raw_label_files=2,
            predictions_saved_before_labels=True, normal_replay_exact=True, normal_replay_checks=4,
            raw_label_prefix_checks=2, reference_seed=2021, frozen_inputs_and_sources_unchanged=True,
            comparison_sha256=sha(out / 'comparison.json'), freeze_sha256=sha(out / 'freeze.json'),
            output_sha256={name: sha(out / name) for name in counts}, prediction_sha256=predictions,
            scope='Same implementation, already-observed fixed prefixes; representative raw-to-attack reproduction, not a new holdout or all-model rerun.',
            label_limit='Test2 original row order matches minute timestamps; subminute order not independently certified.'))
        write_json(out / 'status.json', dict(status='COMPLETED', all_exact=True))
        print(json.dumps(dict(output=str(out), rows=counts, all_exact=True,
                             elapsed_seconds=time.perf_counter() - started), indent=2), flush=True)
    except Exception:
        write_json(out / 'status.json', dict(status='FAILED', phase=phase, traceback=traceback.format_exc()))
        raise


if __name__ == '__main__':
    main()
