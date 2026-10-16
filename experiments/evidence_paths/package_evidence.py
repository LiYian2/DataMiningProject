"""Archive this completed round, prepared fixtures and source without neural weights.

Run in the allocated container after the scientific jobs finish. The inventory
also hashes omitted checkpoints so they can be retrieved separately. This is an
evidence archive, not a claim that a clean raw-data rerun has been demonstrated.
"""
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
from pathlib import Path
import platform
import subprocess
import sys
import tarfile
import time
import traceback

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'results/evidence-paths-package-v1'
RESULTS = ROOT / 'results/evidence_paths'
CHECKPOINT_SUFFIXES = {'.pt', '.pth', '.ckpt'}


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def write(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')


def main():
    OUT.mkdir(parents=True, exist_ok=False)
    start = time.perf_counter()
    jobs = json.loads((ROOT / 'experiments/evidence_paths/jobs.json').read_text())
    for job in jobs['jobs']:
        folder = ROOT / job['output']
        assert folder.is_relative_to(RESULTS)
        assert json.loads((folder / 'status.json').read_text())['status'] == 'COMPLETED', job
    files = {}

    def add(path, destination):
        assert path.is_file() and not path.is_symlink(), path
        old = files.get(str(path))
        assert old is None or old == destination
        files[str(path)] = destination

    aliases=[]
    for path in RESULTS.rglob('*'):
        if path.is_symlink():
            aliases.append(dict(path=str(path.relative_to(ROOT)),target=str(path.readlink())))
            continue
        if path.is_file() and '__pycache__' not in path.parts:
            add(path, str(path.relative_to(ROOT)))
    for folder in ('experiments', 'scripts', 'CATCH'):
        for path in (ROOT / folder).rglob('*'):
            if not path.is_file() or path.is_symlink():
                continue
            relative = path.relative_to(ROOT / folder)
            if any(p in {'.git', '__pycache__', '.venv', 'dataset', 'datasets', 'results', 'logs'} for p in relative.parts):
                continue
            if path.suffix in {'.py', '.md', '.sh', '.json', '.toml', '.yaml', '.yml', '.txt', '.csv', '.sbatch', '.ini', '.cfg'}:
                add(path, 'source/' + str(path.relative_to(ROOT)))
    for name in ('pyproject.toml', 'uv.lock', '.python-version'):
        add(ROOT / name, 'environment/' + name)
    # Actual historical fixtures, with their original status/manifests retained.
    # Only the listed members are distributed; no synthetic success records.
    fixtures = {
        'results/context/conditional-pilot-2021': ['manifest.json'],
        'results/context/train3-confirmation-2021': ['manifest.json'],
        'results/context/trained-mask-screen-2021': ['backbone_config.json'],
        'results/relations/catch-context-2021/existing': ['manifest.json'],
        'results/observability/hai-cpu-v1': ['status.json', 'case_specs.json', 'directions.npz'],
        'results/hai/expanded-2021': ['data_manifest.json', 'labels.npy'],
        'results/hai/test2-confirmation-v2-2021': ['data_manifest.json', 'labels.npy'],
        'results/context/attack-eligibility': ['event_eligibility.csv'],
    }
    for folder in ('results/relations/normal-data-2021', 'results/relations/attack-data-2021'):
        for path in (ROOT / folder).iterdir():
            if path.is_file() and path.suffix in {'.npy', '.pkl', '.json', '.csv'}:
                add(path, 'prepared_inputs/' + str(path.relative_to(ROOT)))
    for folder, names in fixtures.items():
        for name in names:
            path = ROOT / folder / name
            add(path, 'prepared_inputs/' + str(path.relative_to(ROOT)))

    def entry(item):
        filename, destination = item
        path = Path(filename)
        manifest = path.parent / 'manifest.json'
        if path.name == 'checkpoint.pt' and manifest.exists():
            digest = json.loads(manifest.read_text())['checkpoint_sha256']
            digest_source = 'Completed training manifest; omitted weight file is not rehashed during packaging.'
        else:
            digest, digest_source = sha(path), 'Hashed during packaging.'
        return dict(project_path=str(path.relative_to(ROOT)), archive_path=destination,
                    bytes=path.stat().st_size, sha256=digest, sha256_source=digest_source,
                    included=path.suffix not in CHECKPOINT_SUFFIXES)

    with ThreadPoolExecutor(max_workers=4) as pool:
        inventory = sorted(pool.map(entry, files.items()), key=lambda row: row['archive_path'])
    write(OUT / 'remote-file-inventory.json', inventory)
    write(OUT / 'package-provenance.json', dict(created_utc=datetime.now(timezone.utc).isoformat(),
        remote_root=str(ROOT), python=sys.version, platform=platform.platform(),
        packages=sorted([dict(name=d.metadata['Name'], version=d.version)
                         for d in importlib.metadata.distributions()], key=lambda d:d['name'].lower()),
        jobs=jobs, files=len(inventory), included_bytes=sum(r['bytes'] for r in inventory if r['included']),
        omitted_scoring_aliases=aliases,
        omitted_checkpoints=[r for r in inventory if not r['included']],
        scope='Saved results, prepared fixtures and source; raw dataset files and neural checkpoints are not included.',
        limitation='No independent clean raw-data training rerun is claimed. Historical fixture folders are partial.'))
    (OUT / 'tsp-final.txt').write_text(subprocess.check_output(
        ['/hpc2hdd/home/aiaa3111_l02_011/.local/bin/tsp'], text=True))
    archive = OUT / 'a40-evidence-paths.tar.gz'
    partial = archive.with_suffix('.gz.part')
    with tarfile.open(partial, 'w:gz', compresslevel=3) as tar:
        for row in inventory:
            if row['included']:
                tar.add(ROOT / row['project_path'], arcname=row['archive_path'], recursive=False)
        for name in ('remote-file-inventory.json', 'package-provenance.json', 'tsp-final.txt'):
            tar.add(OUT / name, arcname=name, recursive=False)
    partial.rename(archive)
    write(OUT / 'status.json', dict(status='COMPLETED', archive=str(archive.relative_to(ROOT)),
        archive_sha256=sha(archive), archive_bytes=archive.stat().st_size,
        elapsed_seconds=time.perf_counter()-start))
    print((OUT / 'status.json').read_text(), flush=True)


if __name__ == '__main__':
    try:
        main()
    except Exception:
        if OUT.exists() and not (OUT / 'status.json').exists():
            write(OUT / 'status.json',dict(status='FAILED',traceback=traceback.format_exc()))
        raise
