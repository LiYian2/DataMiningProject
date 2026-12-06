"""Export committed source and six raw-data links into a new, isolated run tree."""
import argparse
import io
import json
from pathlib import Path
import subprocess
import tarfile


ROOT = Path(__file__).resolve().parents[2]


def git(folder, *args):
    return subprocess.check_output(['git', '-C', str(folder), *args])


def export(folder, revision, target, paths):
    archive = git(folder, 'archive', '--format=tar', revision, *paths)
    with tarfile.open(fileobj=io.BytesIO(archive)) as stream:
        stream.extractall(target, filter='data')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--revision', required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    revision = git(ROOT, 'rev-parse', args.revision + '^{commit}').decode().strip()
    runtime = git(ROOT, 'ls-tree', revision, 'CATCH').decode().split()[2]
    # The runtime gitlink must exist in the available CATCH repository.
    assert git(ROOT / 'CATCH', 'rev-parse', runtime + '^{commit}').decode().strip() == runtime
    out = args.out.resolve(); out.mkdir(parents=True, exist_ok=False)
    checkout = out / 'checkout'; checkout.mkdir()
    paths = ['experiments/reproduce', 'experiments/context/trained_mask_model.py', 'pyproject.toml', 'uv.lock']
    export(ROOT, revision, checkout, paths)
    export(ROOT / 'CATCH', runtime, checkout / 'CATCH', ['ts_benchmark'])
    contract = json.loads((checkout / 'experiments/reproduce/contract.json').read_text())
    links = {}
    for record in (1, 2, 3):
        for view, prefix in (('hai', 'hai'), ('haiend', 'end')):
            name = f'dataset/{view}-23.05/{prefix}-train{record}.csv'
            assert name in contract['raw_sha256']
            source = ROOT / name; assert source.is_file()
            target = checkout / name; target.parent.mkdir(parents=True, exist_ok=True)
            target.symlink_to(source)
            links[name] = str(source)
    (checkout / '.venv').symlink_to(ROOT / '.venv', target_is_directory=True)
    assert not (checkout / 'results').exists()
    (out / 'isolation.json').write_text(json.dumps(dict(root_commit=revision, catch_commit=runtime,
        exported_root_paths=paths, exported_catch_paths=['ts_benchmark'], raw_links=links,
        reused_environment=str(ROOT / '.venv'), environment_reinstalled=False,
        prior_results_or_prepared_cache_copied=False, data_read_during_setup=False,
        note='Source isolation and fresh raw-data training; not an independent human or fresh OS/environment.'), indent=2) + '\n')
    print(checkout)


if __name__ == '__main__':
    main()
