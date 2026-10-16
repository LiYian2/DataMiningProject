"""Fixed CATCH checkpoint, three inference streams; reuse reviewed scoring."""
import gc
import json
import os
from pathlib import Path
import shutil
import sys
import time
import traceback
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch

import evaluate_references as reviewed

HERE, ROOT, DATA = reviewed.HERE, reviewed.ROOT, reviewed.DATA
REF = ROOT / 'results/evidence_paths/reference-2021-v1'
OLD = ROOT / 'results/evidence_paths/reference-attacks-v1'
OUT = ROOT / 'results/evidence_paths/inference-rng-v1'
BASES, NEW_BASES, TRAINING_SEED = (2021, 3021, 4021), (3021, 4021), 2021
WIDTH, TRAIN3_END = reviewed.WIDTH, 124928
sha, write = reviewed.sha, reviewed.write_json


def unchanged(frozen):
    for relative, expected in frozen.items():
        assert sha(ROOT / relative) == expected, f'Changed frozen file: {relative}'


def freeze():
    expected = json.loads((HERE / 'INFERENCE_RNG_FREEZE.json').read_text())
    assert set(expected) == {'inference_rng.py', 'INFERENCE_RNG_PROTOCOL.md'}
    for name, digest in expected.items():
        assert sha(HERE / name) == digest
    for folder in (REF, OLD, DATA, reviewed.ATTACK):
        assert json.loads((folder / 'status.json').read_text())['status'] == 'COMPLETED'
    manifest = json.loads((REF / 'manifest.json').read_text())
    assert manifest['seed'] == TRAINING_SEED and manifest['evaluation_rng_base'] == 2021
    assert manifest['parameters'] == 386726720 and manifest['updates'] == 1152
    assert manifest['torch_version'] == torch.__version__ and 'A40' in manifest['gpu']
    assert not manifest['attack_data_used'] and not manifest['train4_used']
    assert manifest['data_manifest_sha256'] == sha(DATA / 'manifest.json')
    assert sha(REF / 'checkpoint.pt') == manifest['checkpoint_sha256']
    thresholds = json.loads((REF / 'thresholds.json').read_text())
    assert set(thresholds) == set(reviewed.FORMS) and all(np.isfinite(v) and v >= 0 for v in thresholds.values())
    config = json.loads((REF / 'backbone_config.json').read_text())
    assert config['seq_len'] == WIDTH and config['c_in'] == 50
    prior = json.loads((OLD / 'source_freeze.json').read_text())
    previous_predictions = json.loads((OLD / 'prediction_status.json').read_text())
    assert previous_predictions['status'] == 'ALL9_CANDIDATES_PREDICTED_BEFORE_LABEL_LOAD'
    # Verify actual imported code, not the other two training checkpoints.
    sources = {relative: digest for relative, digest in
               json.loads((OLD / 'source_inventory.json').read_text()).items() if relative.endswith('.py')}
    for name in ('inference_rng.py', 'INFERENCE_RNG_PROTOCOL.md', 'INFERENCE_RNG_FREEZE.json'):
        sources[str((HERE / name).relative_to(ROOT))] = sha(HERE / name)
    unchanged(sources)
    paths = [DATA / n for n in ('status.json', 'manifest.json', 'columns.json', 'scaler.pkl',
                                'train1_real.npy', 'train3_real.npy')]
    paths += [REF / n for n in ('status.json', 'manifest.json', 'checkpoint.pt', 'backbone_config.json', 'thresholds.json')]
    paths += [OLD / n for n in ('status.json', 'manifest.json', 'source_freeze.json', 'source_inventory.json',
                                'prediction_status.json', 'metrics.csv', 'events_and_localization.csv')]
    paths += [reviewed.ATTACK / 'data_manifest.json', reviewed.ELIGIBILITY]
    paths += [reviewed.LABEL_DIRS[r] / 'labels.npy' for r in (1, 2)]
    for period in ('validation1', 'train3'):
        paths += [REF / f'{period}_residuals.npy']
        paths += [REF / f'{period}_{form}_scores.npy' for form in reviewed.FORMS]
    for record in (1, 2):
        paths += [reviewed.ATTACK / f'test{record}_real.npy', OLD / f'reference-2021_test{record}_residuals.npy']
        paths += [OLD / f'reference-2021-{form}_test{record}_scores.npy' for form in reviewed.FORMS]
    frozen = {str(p.relative_to(ROOT)): sha(p) for p in sorted(set(paths))}
    for relative, digest in frozen.items():
        if relative in prior['input_sha256']:
            assert digest == prior['input_sha256'][relative]
        path = ROOT / relative
        if path.parent == OLD and path.name in previous_predictions['prediction_sha256']:
            assert digest == previous_predictions['prediction_sha256'][path.name]
    attack_manifest = json.loads((reviewed.ATTACK / 'data_manifest.json').read_text())
    assert attack_manifest['normal_scaler_sha256'] == sha(DATA / 'scaler.pkl')
    for record, n in reviewed.N.items():
        metadata = next(row for row in attack_manifest['records'] if row['record'] == record)
        assert metadata['evaluated_rows'] == n
        assert metadata['array_sha256'] == frozen[str((reviewed.ATTACK / f'test{record}_real.npy').relative_to(ROOT))]
    frozen.update(sources)
    for relative, digest in frozen.items():
        source = ROOT / relative
        if relative in sources or source.suffix == '.json':
            destination = OUT / 'source' / relative
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, destination)
            assert sha(destination) == digest
    write(OUT / 'source_freeze.json', dict(created_utc=reviewed.utc_now(), input_and_source_sha256=frozen,
        training_seed=TRAINING_SEED, inference_bases=BASES, new_inference_bases=NEW_BASES,
        thresholds=thresholds, normal_rng='base + record*100000 + absolute_start//2048',
        attack_rng='base + record*1000000 + window', warmup=reviewed.WARMUP,
        labels_parsed=False, label_arrays_hashed_as_bytes_only=True, train4_used=False))
    return config, thresholds, frozen


def save_prediction(base, period, residual, products, cached=False):
    assert residual.dtype == np.float32 and residual.ndim == 3 and residual.shape[1:] == (WIDTH, 15)
    assert np.isfinite(residual).all()
    path = OUT / f'rng-{base}_{period}_residuals.npy'
    if not cached:
        np.save(path, residual)
    products[path.name] = sha(path)
    for form, energy in reviewed.energies(residual).items():
        score = energy.mean(1)
        assert np.isfinite(score).all()
        path = OUT / f'rng-{base}-{form}_{period}_scores.npy'
        if cached:
            assert np.array_equal(score, np.load(path)), 'Cached score arithmetic changed.'
        else:
            np.save(path, score)
        products[path.name] = sha(path)


def cached_base(products):
    for period in ('train3', 'test1', 'test2'):
        source = REF / 'train3_residuals.npy' if period == 'train3' else OLD / f'reference-2021_{period}_residuals.npy'
        destination = OUT / f'rng-2021_{period}_residuals.npy'
        shutil.copyfile(source, destination)
        assert sha(source) == sha(destination)
        for form in reviewed.FORMS:
            source = REF / f'train3_{form}_scores.npy' if period == 'train3' else OLD / f'reference-2021-{form}_{period}_scores.npy'
            destination = OUT / f'rng-2021-{form}_{period}_scores.npy'
            shutil.copyfile(source, destination)
            assert sha(source) == sha(destination)
        save_prediction(2021, period, np.load(OUT / f'rng-2021_{period}_residuals.npy'), products, cached=True)


def replay(model, normal):
    actual = reviewed.residuals_for(model, normal, {}, 'existing', 1, *reviewed.SPLITS['validation'])
    np.save(OUT / 'validation1_base2021_actual_residuals.npy', actual)
    expected = np.load(REF / 'validation1_residuals.npy')
    rows = [dict(kind='residual', exact=bool(np.array_equal(actual, expected)),
                 maximum_absolute_error=float(np.max(np.abs(actual.astype(np.float64) - expected))))]
    write(OUT / 'replay.json', rows)
    assert rows[-1]['exact'], 'Exact validation replay failed; saved actual residuals, no tolerance relaxation.'
    for form, energy in reviewed.energies(actual).items():
        score = energy.mean(1); expected = np.load(REF / f'validation1_{form}_scores.npy')
        np.save(OUT / f'validation1_base2021_{form}_actual_scores.npy', score)
        rows.append(dict(kind=form, exact=bool(np.array_equal(score, expected)),
                         maximum_absolute_error=float(np.max(np.abs(score - expected)))))
        write(OUT / 'replay.json', rows)
        assert rows[-1]['exact'], f'Exact {form} validation score replay failed.'


def predict_stream(model, base, normal, attacks, products, last):
    cases = [('train3', normal, 3, TRAIN3_END, 100000)]
    cases += [(f'test{r}', attacks, r, n, 1000000) for r, n in reviewed.N.items()]
    for period, arrays, record, n, multiplier in cases:
        blocks = []
        for start in range(0, n, WIDTH):
            values = reviewed.inputs(arrays, {}, 'existing', record, slice(start, start + WIDTH))
            rng = base + record * multiplier + start // WIDTH
            last.update(inference_base=base, period=period, start=start, requested_rng=rng, values=values,
                        cpu_rng=torch.get_rng_state(), cuda_rng=torch.cuda.get_rng_state_all())
            error, _, _ = reviewed.infer(model, values, rng)
            blocks.append(error)
        residual = np.ascontiguousarray(np.stack(blocks), dtype=np.float32)
        assert residual.shape == (n // WIDTH, WIDTH, 15)
        save_prediction(base, period, residual, products)


def normal_metrics(thresholds):
    rows = []
    for base in BASES:
        for form in reviewed.FORMS:
            score = np.load(OUT / f'rng-{base}-{form}_train3_scores.npy')
            assert score.shape == (TRAIN3_END,)
            alarm = score > thresholds[form]
            episodes = int(np.diff(np.r_[False, alarm].astype(int)).clip(0).sum())
            rows.append(dict(training_seed=TRAINING_SEED, inference_base=base, scoring=form,
                period='train3', points=len(score), normal_fpr=float(alarm.mean()),
                alarm_episodes_per_hour=episodes/(len(score)/3600), threshold_unchanged=thresholds[form]))
    pd.DataFrame(rows).to_csv(OUT / 'normal_train3.csv', index=False)


def score_with_reviewed_helper(thresholds, products):
    """The legacy helper's seed key is a stream ID here; canonical tables rename it."""
    assert json.loads((OUT / 'prediction_status.json').read_text())['status'] == 'ALL_STREAMS_SAVED_BEFORE_LABEL_PARSE'
    for name, expected in products.items():
        assert sha(OUT / name) == expected
    bridge = OUT / 'scoring_bridge'; bridge.mkdir()
    links = {}
    for base in BASES:
        for record in (1, 2):
            names = [(f'reference-{base}_test{record}_residuals.npy', f'rng-{base}_test{record}_residuals.npy')]
            names += [(f'reference-{base}-{form}_test{record}_scores.npy',
                       f'rng-{base}-{form}_test{record}_scores.npy') for form in reviewed.FORMS]
            for legacy, canonical in names:
                (bridge / legacy).symlink_to(Path('..') / canonical)
                links[legacy] = products[canonical]
    write(bridge / 'prediction_status.json', dict(status='ALL9_CANDIDATES_PREDICTED_BEFORE_LABEL_LOAD',
        training_seed=TRAINING_SEED, legacy_seed_field_means='inference_base', prediction_sha256=links))
    previous_out = reviewed.OUT
    assert reviewed.SEEDS == BASES
    try:
        reviewed.OUT = bridge
        reviewed.score_saved_predictions({base: thresholds for base in BASES}, links)
    finally:
        reviewed.OUT = previous_out
    # Reusing the old stream must reproduce its old tables exactly too.
    for name in ('metrics.csv', 'events_and_localization.csv'):
        actual = pd.read_csv(bridge / name); expected = pd.read_csv(OLD / name)
        pd.testing.assert_frame_equal(actual[actual.seed == 2021].reset_index(drop=True),
            expected[expected.seed == 2021].reset_index(drop=True), check_dtype=False, check_exact=True)
    write(OUT / 'baseline_metric_replay.json', dict(training_seed=2021, inference_base=2021,
        metrics_exact=True, event_and_rank_tables_exact=True))
    translation = {}
    for path in sorted(bridge.glob('*.csv')):
        table = pd.read_csv(path, keep_default_na=False)
        table = table.rename(columns={'seed': 'inference_base', 'seed_a': 'inference_base_a', 'seed_b': 'inference_base_b'})
        table.insert(0, 'training_seed', TRAINING_SEED)
        if 'model' in table:
            table['model'] = [f'reference-2021-rng-{base}-{form}' for base, form in
                              zip(table.inference_base, table.scoring)]
        name = path.name.replace('across_seeds', 'across_rng_streams')
        table.to_csv(OUT / name, index=False)
        translation[path.name] = dict(original_sha256=sha(path), canonical_name=name, canonical_sha256=sha(OUT / name))
        path.unlink()  # Keep only unambiguous formal tables; prediction links retain their documented bridge schema.
    shutil.copyfile(bridge / 'label_audit.json', OUT / 'label_audit.json')
    write(bridge / 'schema_mapping.json', dict(training_seed=2021, legacy_seed_field_means='inference_base',
        inference_bases=BASES, column_mapping={'seed': 'inference_base', 'seed_a': 'inference_base_a',
                                             'seed_b': 'inference_base_b'}, tables=translation))


def main():
    OUT.mkdir(parents=True, exist_ok=False)
    wall, cpu, phase, model, last = time.perf_counter(), time.process_time(), 'freeze', None, {}
    write(OUT / 'status.json', dict(status='RUNNING', host=os.uname().nodename))
    try:
        torch.set_num_threads(4); torch.backends.cudnn.benchmark = False; torch.backends.cudnn.deterministic = True
        assert torch.cuda.is_available() and 'A40' in torch.cuda.get_device_name(0)
        torch.cuda.reset_peak_memory_stats()
        config, thresholds, frozen = freeze()
        normal = {r: np.load(DATA / f'train{r}_real.npy', mmap_mode='r') for r in (1, 3)}
        attacks = {r: np.load(reviewed.ATTACK / f'test{r}_real.npy', mmap_mode='r') for r in (1, 2)}
        assert len(normal[3]) // WIDTH * WIDTH == TRAIN3_END
        assert all(x.dtype == np.float32 and x.shape[1] == 50 for x in [*normal.values(), *attacks.values()])
        assert all(attacks[r].shape == (n, 50) for r, n in reviewed.N.items())
        model = reviewed.CATCHModel(SimpleNamespace(**config)); reviewed.install_control(model, 'frequency')
        model.cuda().eval(); handles = reviewed.strict_attention(model)
        model.load_state_dict(torch.load(REF / 'checkpoint.pt', map_location='cpu', weights_only=True))
        assert all(p.requires_grad and p.grad is None for p in model.parameters())
        before = reviewed.state_digest(model); state_checks = []
        phase = 'exact_validation1_base2021_replay'
        last.update(inference_base=2021, period='validation1', record=1,
                    rows=list(reviewed.SPLITS['validation']), rng_formula='2021 + 100000 + absolute_start//2048')
        replay(model, normal)
        after = reviewed.state_digest(model)
        assert before == after and all(p.grad is None and p.requires_grad for p in model.parameters())
        state_checks.append(dict(training_seed=2021, inference_base=2021, phase='validation1_replay',
            state_sha256_before=before, state_sha256_after=after, gradients_none=True, requires_grad_flags_preserved=True))
        write(OUT / 'model_state_checks.json', state_checks)
        phase = 'copy_cached_base2021'; products = {}; cached_base(products)
        for base in NEW_BASES:
            phase = f'inference_base_{base}'
            predict_stream(model, base, normal, attacks, products, last)
            after = reviewed.state_digest(model)
            assert before == after and all(p.grad is None and p.requires_grad for p in model.parameters())
            state_checks.append(dict(training_seed=2021, inference_base=base, state_sha256_before=before,
                state_sha256_after=after, gradients_none=True, requires_grad_flags_preserved=True))
            write(OUT / 'model_state_checks.json', state_checks)
        for handle in handles:
            handle.remove()
        del model; model = None; gc.collect(); torch.cuda.empty_cache()
        assert len(products) == 36
        unchanged(frozen)
        write(OUT / 'prediction_status.json', dict(status='ALL_STREAMS_SAVED_BEFORE_LABEL_PARSE',
            training_seed=2021, inference_bases=BASES, prediction_sha256=products,
            residual_arrays=9, score_arrays=27, labels_parsed=False))
        phase = 'normal_metrics_and_reviewed_label_scoring'
        normal_metrics(thresholds); score_with_reviewed_helper(thresholds, products); unchanged(frozen)
        write(OUT / 'manifest.json', dict(training_seed=2021, inference_bases=BASES, new_inference_bases=NEW_BASES,
            training_updates=0, threshold_updates=0, thresholds=thresholds, train4_used=False,
            elapsed_seconds=time.perf_counter()-wall, cpu_seconds=time.process_time()-cpu,
            torch_version=torch.__version__, python=sys.version, gpu=torch.cuda.get_device_name(0),
            peak_gpu_allocated_bytes=torch.cuda.max_memory_allocated(), new_forward_windows=414,
            source_freeze_sha256=sha(OUT / 'source_freeze.json'), common_attack_warmup=reviewed.WARMUP,
            scoring_helper_sha256=sha(HERE / 'evaluate_references.py'), predictions_saved_before_labels=True,
            normal_rng='base + record*100000 + absolute_start//2048', attack_rng='base + record*1000000 + window',
            variance_scope='Conditional inference-stream sensitivity of one fixed trained checkpoint; not training-seed variance or sampling uncertainty.',
            ranking_scope='All52 and partial-direct13 events, all three unordered inference-base pairs; misses retained.',
            selection='No best stream, score selection, ensemble or calibration update.',
            evaluation='Exploratory reuse of already-observed attacks; offline window predictions, not causal detection latency.'))
        write(OUT / 'status.json', dict(status='COMPLETED'))
    except Exception:
        write(OUT / 'status.json', dict(status='FAILED', phase=phase, traceback=traceback.format_exc()))
        if model is not None:
            torch.save(dict(model=model.state_dict(), last_forward=last, checkpoint=str(REF / 'checkpoint.pt')),
                       OUT / 'failure_state.pt')
        raise


if __name__ == '__main__':
    main()
