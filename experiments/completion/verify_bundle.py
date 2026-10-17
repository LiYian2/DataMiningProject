"""Verify the completion evidence capsule without models, raw data or inference.

Usage: python experiments/completion/verify_bundle.py /path/to/catch-completion
The two full Git bundles are verified against an empty temporary repository.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile


COMPLETION = Path('results/completion')
CLEAN = Path('results/reproduce/hai-normal-2021-v1')
RAW_ATTACK = Path('results/reproduce/hai-attack-2021-v1')
METRIC_REPLAY = COMPLETION / 'attack-metric-replay-v1'
NEW_MASK = ('shared-zero', 'independent-zero', 'independent-real')
OLD_TRAINING = tuple(Path('results/evidence_paths') / name for name in (
    'reference-2021-v1', 'factorial-frequency-real-2021-v1',
    'factorial-shared-real-2021-v1', 'factorial-frequency-copy-2021-v1',
    'factorial-shared-copy-2021-v1'))
OLD_ATTACKS = tuple(Path('results/evidence_paths') / name for name in (
    'reference-attacks-v1', 'factorial-attacks-v1'))
SUMMARIES = (COMPLETION / 'mask-summary-v1', COMPLETION / 'loop-summary-v1')


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def relative(name):
    path = Path(name)
    assert not path.is_absolute() and '..' not in path.parts and path.parts, name
    return path


def completion_gate(root):
    """Technical completion is required; a scientifically negative STOP is valid."""
    hashes = {}

    def read(name):
        path = root / relative(name)
        content = path.read_bytes()
        hashes[str(relative(name))] = hashlib.sha256(content).hexdigest()
        return json.loads(content)

    def completed(folder):
        assert read(folder / 'status.json')['status'] == 'COMPLETED', str(folder)

    completed(COMPLETION / 'semantics-v1')
    semantics = read(COMPLETION / 'semantics-v1/manifest.json')
    assert semantics['original_mapping_count'] == 35 and semantics['candidate_count'] == 36
    assert semantics['train4_used'] is semantics['attack_data_used'] is False
    assert semantics['automatic_semantic_certifications'] == 0
    completed(COMPLETION / 'mask-v1/preflight')
    completed(COMPLETION / 'mask-v1/preflight-slurm-transfer')
    for cell in NEW_MASK:
        folder = COMPLETION / 'mask-v1' / cell
        completed(folder)
        fit = read(folder / 'manifest.json')
        assert fit['cell'] == cell and fit['seed'] == 2021 and fit['updates'] == 1152
        assert fit['parameters'] == 386726720 and fit['train4_used'] is False
        assert read(folder / 'replay.json')['validation1_exact'] is True
        if cell.startswith('independent-'):
            independence = read(folder / 'trained_independence.json')
            assert independence['exact'] is independence['state_unchanged'] is True
    attack = COMPLETION / 'mask-attacks-v1'
    completed(attack)
    evaluation = read(attack / 'manifest.json')
    assert set(evaluation['cells']) == set(NEW_MASK)
    assert evaluation['training_updates'] == evaluation['threshold_updates'] == 0
    assert evaluation['all_predictions_saved_before_labels'] is True and evaluation['train4_used'] is False
    barrier = read(attack / 'prediction_status.json')
    assert barrier['status'] == 'ALL9_CANDIDATES_PREDICTED_BEFORE_LABEL_LOAD'
    assert barrier['labels_parsed'] is False and barrier['residual_arrays'] == 6 and barrier['score_arrays'] == 18
    assert len(barrier['prediction_sha256']) == 24
    replay = read(attack / 'replay.json')
    assert len(replay) == 12 and all(row['exact'] is True for row in replay)
    for folder in (*OLD_TRAINING, *OLD_ATTACKS, *SUMMARIES):
        completed(folder)
    mask = read(SUMMARIES[0] / 'manifest.json')
    assert len(mask['main_cells']) == 6 and len(mask['auxiliary_cells']) == 2
    assert mask['events_per_cell_per_score'] == 52 and mask['partial_eligible_events_per_cell_per_score'] == 13
    assert mask['train4_used'] is False and mask['model_weights_loaded'] is False
    family = read(COMPLETION / 'loop-v1/family_execution.json')
    assert family['status'] == 'COMPLETED', 'Soft-loop family is not complete.'
    assert family['actions'] and all(row['status'] == 'COMPLETED' for row in family['actions'])
    assert family['matching_decision']['status'] in ('MATCHED', 'UNMATCHED'), 'Density matching remains unresolved.'
    loop = read(SUMMARIES[1] / 'manifest.json')
    core = {'reference', 'physical', 'shuffled', 'physical-weak', 'generic1'}
    assert core <= set(loop['cells']) <= core | {'generic2', 'generic3'}
    assert 'generic3' not in loop['cells'] or 'generic2' in loop['cells']
    completed(COMPLETION / 'loop-v1/preflight')
    for cell in loop['cells']:
        folder = COMPLETION / 'loop-v1' / cell
        completed(folder)
        assert read(folder / 'replay.json')['validation1_exact'] is True
        fit = read(folder / 'manifest.json')
        assert fit['train4_used'] is fit['attack_data_used'] is False
        if cell == 'reference':
            assert fit['no_training'] is fit['exact_validation1_anchor_replay'] is True
        else:
            assert fit['seed'] == 2021 and fit['updates'] == 1152 and fit['parameters'] == 386726720
    gate = read(SUMMARIES[1] / 'gate.json')
    assert gate['candidate'] == 'physical' and gate['scoring'] == 'time'
    assert gate['decision'] in ('STOP', 'ELIGIBLE_FOR_SEPARATE_CONFIRMATION')
    assert gate['decision'] == loop['decision'] == family['scientific_decision']
    assert gate['density_control_status'] == family['matching_decision']['status']
    if gate['decision'] == 'STOP':
        assert any(row['passed'] is False for row in gate['checks'])
    else:
        assert all(row['passed'] is True for row in gate['checks'])
    for suffix in ('artifacts/data', 'artifacts/run', 'artifacts/run/catch',
                   'artifacts/run/baselines', 'comparison'):
        completed(CLEAN / suffix)
    comparison = read(CLEAN / 'comparison/comparison.json')
    assert comparison['all_exact'] is True, 'Fresh normal run differs from the frozen anchors.'
    assert comparison['checks'] and all(row['exact'] is True for row in comparison['checks'])
    assert comparison['unequal_checkpoint_tensors'] == []
    states = comparison['selected_state_sha256']
    assert states['fresh'] == states['anchor']
    assert comparison['normal_only'] is True and comparison['train4_used'] is comparison['attack_data_used'] is False
    for suffix in ('artifacts/data/manifest.json', 'artifacts/run/manifest.json'):
        assert read(CLEAN / suffix)['historical_results_read'] is False
    isolation = read(CLEAN / 'isolation.json')
    assert isolation['prior_results_or_prepared_cache_copied'] is False
    completed(METRIC_REPLAY)
    metric = read(METRIC_REPLAY / 'manifest.json')
    assert metric['all_exact'] is True and metric['prediction_arrays'] == 24
    assert metric['training_updates'] == metric['threshold_updates'] == metric['model_forwards'] == 0
    assert metric['weights_loaded'] is metric['raw_features_read'] is metric['train4_used'] is False
    metric_comparison = read(METRIC_REPLAY / 'comparison.json')
    assert metric_comparison['all_exact'] and len(metric_comparison['checks']) == 5
    assert all(row['exact'] for row in metric_comparison['checks'])
    assert metric['output_rows'] == {'metrics.csv': 18, 'events_and_localization.csv': 468,
                                    'localization_all13.csv': 9, 'localization_by_record.csv': 18}
    assert len(read(METRIC_REPLAY / 'inputs_to_package.json')['input_sha256']) == 4
    completed(RAW_ATTACK)
    fresh_attack = read(RAW_ATTACK / 'manifest.json')
    assert fresh_attack['all_exact'] and fresh_attack['reference_seed'] == 2021
    assert fresh_attack['training_updates'] == fresh_attack['threshold_updates'] == 0
    assert fresh_attack['historical_model_or_array_reads'] is fresh_attack['train4_used'] is False
    assert fresh_attack['raw_feature_files'] == fresh_attack['raw_label_files'] == 2
    assert fresh_attack['predictions_saved_before_labels'] is fresh_attack['normal_replay_exact'] is True
    assert fresh_attack['selected_state_sha256'] == states['fresh']
    assert fresh_attack['rows'] == {'metrics.csv': 6, 'events_and_localization.csv': 156,
                                    'localization_all13.csv': 3, 'localization_by_record.csv': 6}
    raw_comparison = read(RAW_ATTACK / 'comparison.json')
    assert raw_comparison['all_exact'] and len(raw_comparison['checks']) == 16
    assert all(row['exact'] for row in raw_comparison['checks'])
    normal_replay = read(RAW_ATTACK / 'normal_replay.json')
    assert len(normal_replay) == 4 and all(row['exact'] for row in normal_replay)
    raw_barrier = read(RAW_ATTACK / 'prediction_status.json')
    assert raw_barrier['status'] == 'ALL3_FORMS_BOTH_RECORDS_SAVED_BEFORE_LABEL_LOAD'
    assert raw_barrier['labels_parsed'] is False
    assert raw_barrier['residual_arrays'] == 2 and raw_barrier['score_arrays'] == 6
    assert raw_barrier['prediction_sha256'] == fresh_attack['prediction_sha256']
    raw_state = read(RAW_ATTACK / 'model_state_checks.json')
    assert raw_state['before'] == raw_state['after'] == states['fresh']
    assert raw_state['exact'] and raw_state['all_gradients_none'] and raw_state['requires_grad_flags_preserved']
    raw_labels = read(RAW_ATTACK / 'label_audit.json')
    assert len(raw_labels['records']) == 2 and all(row['historical_prefix_digest_exact'] for row in raw_labels['records'])
    assert raw_labels['labels_parsed_after_all_predictions'] is True
    return dict(checked_json_sha256=hashes, new_mask_fits=3,
                new_loop_fits=len(loop['cells']) - 1, clean_catch_fits=1,
                clean_exact_checks=len(comparison['checks']), loop_decision=gate['decision'],
                density_matching=gate['density_control_status'], metric_replay_exact_files=5,
                fresh_attack_exact_checks=16, train4_used=False)


def verify_git(bundle, expected_head):
    """An empty repository detects missing prerequisites in an incremental bundle."""
    with tempfile.TemporaryDirectory(prefix='catch-bundle-verify-') as temporary:
        subprocess.run(['git', 'init', '-q', temporary], check=True, capture_output=True)
        result = subprocess.run(['git', '-C', temporary, 'bundle', 'verify', str(bundle.resolve())],
                                check=True, capture_output=True, text=True)
    heads = subprocess.check_output(['git', 'bundle', 'list-heads', str(bundle.resolve())], text=True)
    assert expected_head in {line.split()[0] for line in heads.splitlines()}
    return dict(verification=result.stdout + result.stderr, heads=heads, prerequisites='verified from empty repository')


def verify(root):
    manifest = json.loads((root / 'BUNDLE_MANIFEST.json').read_text())
    assert manifest['schema_version'] == 1
    records = manifest['included']
    actual = set()
    for path in root.rglob('*'):
        assert not path.is_symlink(), f'Unexpected symlink: {path}'
        if path.is_file():
            name = str(path.relative_to(root))
            assert path.suffix != '.pt' and 'dataset' not in path.relative_to(root).parts, name
            if name != 'BUNDLE_MANIFEST.json':
                actual.add(name)
    assert actual == set(records), 'Missing or unlisted package files.'
    for name, expected in records.items():
        path = root / relative(name)
        assert path.stat().st_size == expected['bytes'] and sha(path) == expected['sha256'], name
    for name, digest in manifest['source_sha256'].items():
        assert records[str(relative(name))]['sha256'] == digest, name
    assert completion_gate(root) == manifest['completion_gate']
    attack = COMPLETION / 'mask-attacks-v1'
    barrier = json.loads((root / attack / 'prediction_status.json').read_text())
    for name, digest in barrier['prediction_sha256'].items():
        assert records[str(attack / relative(name))]['sha256'] == digest, name
    attack_inputs = json.loads((root / attack / 'attack_inputs/manifest.json').read_text())
    for name, digest in attack_inputs['array_sha256'].items():
        # The evaluator stores paths relative to its output folder.
        assert records[str(attack / relative(name))]['sha256'] == digest, name
    metric_inputs = json.loads((root / METRIC_REPLAY / 'inputs_to_package.json').read_text())
    for name, digest in metric_inputs['input_sha256'].items():
        assert records[str(relative(name))]['sha256'] == digest, f'Missing metric input: {name}'
    metric_checks = json.loads((root / METRIC_REPLAY / 'comparison.json').read_text())
    for row in metric_checks['checks']:
        assert records[str(METRIC_REPLAY / relative(row['file']))]['sha256'] == row['actual_sha256']
        assert records[str(attack / relative(row['file']))]['sha256'] == row['expected_sha256']
    raw_manifest = json.loads((root / RAW_ATTACK / 'manifest.json').read_text())
    for field in ('output_sha256', 'prediction_sha256'):
        for name, digest in raw_manifest[field].items():
            assert records[str(RAW_ATTACK / relative(name))]['sha256'] == digest, name
    for name, expected in raw_manifest['rows'].items():
        with (root / RAW_ATTACK / relative(name)).open(newline='') as stream:
            assert sum(1 for _ in csv.DictReader(stream)) == expected, name
    for folder in SUMMARIES:
        summary = json.loads((root / folder / 'manifest.json').read_text())
        for name, digest in summary['input_sha256'].items():
            assert records[str(relative(name))]['sha256'] == digest, f'Missing replay input: {name}'
        for name, digest in summary['output_sha256'].items():
            assert records[str(folder / relative(name))]['sha256'] == digest, name
        for name, expected in summary['rows'].items():
            with (root / folder / relative(name)).open(newline='') as stream:
                assert sum(1 for _ in csv.DictReader(stream)) == expected, name
    for row in manifest['omitted_weights']:
        assert row['path'] not in records and row['bytes'] > 0
        if Path(row['path']).name == 'checkpoint.pt':
            source = json.loads((root / relative(row['hash_manifest'])).read_text())
            assert row['sha256'] == source['checkpoint_sha256']
            assert len(row['sha256']) == 64
    assert len(manifest['omitted_prepared_training_arrays']) == 3
    for row in manifest['omitted_prepared_training_arrays']:
        assert row['path'] not in records and row['bytes'] > 0
        source = json.loads((root / relative(row['hash_manifest'])).read_text())
        assert source['cache_sha256'][Path(row['path']).name] == row['sha256']
    assert set(manifest['git']) == {'dm', 'CATCH'}
    for name, record in manifest['git'].items():
        assert record['verified_in_empty_repository'] is True
        verify_git(root / relative(record['path']), record['head'])
    return dict(verified_files=len(records), verified_bytes=sum(row['bytes'] for row in records.values()),
                loop_decision=manifest['completion_gate']['loop_decision'],
                clean_all_exact=True, git_heads={name: row['head'] for name, row in manifest['git'].items()},
                omitted_weight_files=len(manifest['omitted_weights']), raw_data_included=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path, nargs='?', default=Path(__file__).resolve().parents[2])
    args = parser.parse_args()
    assert __debug__, 'Run without python -O: integrity assertions must be enabled.'
    print(json.dumps(verify(args.root.resolve()), indent=2))


if __name__ == '__main__':
    main()
