"""Bind source and existing inputs before submission; no fitting or value parsing."""
import hashlib
import argparse
import json
from pathlib import Path
import subprocess
from datetime import datetime, timezone

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
CELLS = ('frequency-real', 'frequency-copy', 'shared-real', 'shared-copy')
NORMAL = Path('results/evidence_paths/factorial-normal-data-v1')
OLD_ATTACK = Path('results/evidence_paths/factorial-attacks-v1')
OLD_PREFLIGHT = Path('results/evidence_paths/factorial-preflight-v1')
FREEZE = HERE / 'FREEZE.json'


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def input_paths(root=ROOT):
    paths = set()
    for relative in (NORMAL, OLD_PREFLIGHT):
        paths.update(relative / name for name in ('status.json', 'manifest.json', 'source_inventory.json'))
    cache = json.loads((root / NORMAL / 'manifest.json').read_text())
    paths.update(NORMAL / name for name in cache['cache_sha256'])
    paths.update(OLD_PREFLIGHT / name for name in ('checks.json',))
    paths.update(Path('results/relations/normal-data-2021') / name
                 for name in ('status.json', 'manifest.json', 'columns.json', 'scaler.pkl'))
    paths.add(Path('results/context/trained-mask-screen-2021/backbone_config.json'))
    paths.add(Path('results/relations/catch-context-2021/existing/manifest.json'))
    paths.add(Path('results/context/attack-eligibility/event_eligibility.csv'))
    paths.add(Path('results/hai/expanded-2021/labels.npy'))
    paths.add(Path('results/hai/test2-confirmation-v2-2021/labels.npy'))
    for cell in CELLS:
        folder = Path(f'results/evidence_paths/factorial-{cell}-2021-v1')
        paths.update(folder / name for name in ('status.json', 'manifest.json', 'backbone_config.json',
            'cell_config.json', 'thresholds.json', 'normal_scores.csv', 'training.json', 'training_windows.npy'))
        paths.update(folder / f'epoch{epoch}_order.npy' for epoch in range(1, 13))
    paths.update(OLD_ATTACK / name for name in ('status.json', 'manifest.json', 'source_freeze.json',
        'source_inventory.json', 'metrics.csv', 'events_and_localization.csv', 'localization_all13.csv',
        'localization_by_record.csv', 'detection_contrasts.csv', 'localization_contrasts_all13.csv',
        'localization_contrasts_by_record.csv', 'attack_inputs/manifest.json'))
    attack = json.loads((root / OLD_ATTACK / 'attack_inputs/manifest.json').read_text())
    paths.update(OLD_ATTACK / name for name in attack['array_sha256'])
    return sorted(paths)


def source_paths(root=ROOT):
    cache = json.loads((root / NORMAL / 'manifest.json').read_text())
    paths = {Path(name) for name in cache['source_sha256']}
    paths.update(Path('experiments/evidence_paths') / name for name in
                 ('evaluate_factorial.py', 'FACTORIAL_EVALUATION.md', 'FACTORIAL_EVALUATION_FREEZE.json'))
    paths.update(path.relative_to(root) for path in (root / 'experiments/repeatability').iterdir()
                 if path.suffix in ('.py', '.md', '.sbatch'))
    return sorted(paths)


def verify(frozen, *, include_inputs=True):
    for field in ('source_sha256', 'input_sha256') if include_inputs else ('source_sha256',):
        for relative, expected in frozen[field].items():
            assert sha(ROOT / relative) == expected, f'Frozen {field} changed: {relative}'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=FREEZE)
    output = parser.parse_args().out
    assert not output.exists(), 'Freeze is immutable; do not overwrite it.'
    cache = json.loads((ROOT / NORMAL / 'manifest.json').read_text())
    for relative, expected in cache['source_sha256'].items():
        assert sha(ROOT / relative) == expected, f'Historical source changed: {relative}'
    for filename, expected in cache['cache_sha256'].items():
        assert sha(ROOT / NORMAL / filename) == expected
    attack = json.loads((ROOT / OLD_ATTACK / 'attack_inputs/manifest.json').read_text())
    for filename, expected in attack['array_sha256'].items():
        assert sha(ROOT / OLD_ATTACK / filename) == expected
    document = {
        'created_utc': datetime.now(timezone.utc).isoformat(),
        'git_parent_at_freeze': subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip(),
        'new_training_seeds': [3021, 4021], 'historical_seed': 2021, 'evaluation_rng_base': 2021,
        'cells': CELLS, 'updates_per_cell': 1152, 'labels_parsed': False, 'train4_used': False,
        'source_sha256': {str(path): sha(ROOT / path) for path in source_paths()},
        'input_sha256': {str(path): sha(ROOT / path) for path in input_paths()},
        'scope': 'Two fixed additional training seeds; observed attack records; no candidate selection.'}
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open('x') as stream:
        json.dump(document, stream, indent=2)
        stream.write('\n')
    print(f'Frozen {len(document["source_sha256"])} source and {len(document["input_sha256"])} input files.')


if __name__ == '__main__':
    main()
