"""Package bounded normal-only evidence; leave the four large weights remote."""
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import tarfile
import time

ROOT = Path(__file__).resolve().parents[2]
HERE = ROOT / 'experiments/state_identity'
DEST = ROOT / 'results/state-identity-package-v1'
BUNDLE = DEST / 'a40-state-identity'


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def copy(source, relative):
    destination = BUNDLE / relative
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source, destination)


def main():
    DEST.mkdir(parents=True, exist_ok=False)
    BUNDLE.mkdir()
    start = time.perf_counter()
    for run in ('preflight-v1', '00-2021-v1', '10-2021-v1', '01-2021-v1', '11-2021-v1',
                'summary-v1', 'interim-00-10-v1', 'use-audit-v1'):
        status = ROOT / 'results/state_identity' / run / 'status.json'
        assert json.loads(status.read_text())['status'] == 'COMPLETED', run
    for name, repo in [('dm', ROOT), ('CATCH', ROOT / 'CATCH')]:
        bundle = DEST / f'{name}.bundle'
        subprocess.run(['git', 'bundle', 'create', str(bundle), '--all'], cwd=repo, check=True)
        subprocess.run(['git', 'bundle', 'verify', str(bundle)], cwd=repo, check=True)
        copy(bundle, Path('git') / bundle.name)
    freeze = json.loads((HERE / 'FREEZE.json').read_text())
    for relative, digest in freeze['source'].items():
        source = ROOT / relative
        assert sha(source) == digest, relative
        copy(source, Path('source') / relative)
    for path in HERE.rglob('*'):
        if path.is_file() and '__pycache__' not in path.parts:
            copy(path, Path('source') / path.relative_to(ROOT))
    for name in ('pyproject.toml', 'uv.lock', 'AGENTS.md'):
        copy(ROOT / name, Path('source') / name)
    copy(ROOT / 'experiments/CONTINUATION.md', Path('source/experiments/CONTINUATION.md'))
    # These small inputs support saved-result replay; raw/prepared training arrays
    # stay in the earlier bundle and on dm1, listed in the scientific freeze.
    for relative, digest in freeze['inputs'].items():
        if relative.endswith('.npy'):
            continue
        source = ROOT / relative
        assert sha(source) == digest, relative
        copy(source, Path('prepared_inputs') / relative)
    for relative, digest in freeze['references'].items():
        source = ROOT / relative
        assert sha(source) == digest, relative
        copy(source, relative)
    omitted = []
    for path in (ROOT / 'results/state_identity').rglob('*'):
        if not path.is_file() or '__pycache__' in path.parts:
            continue
        if path.name == 'checkpoint.pt':
            manifest = json.loads((path.parent / 'manifest.json').read_text())
            omitted.append(dict(path=str(path.relative_to(ROOT)), bytes=path.stat().st_size,
                                sha256=manifest['checkpoint_sha256'], hash_origin='completed fit manifest'))
            continue
        copy(path, path.relative_to(ROOT))
    for name in ('RESULTS.md', 'README.md', 'STORY_UPDATE.md'):
        path = HERE / name
        if path.exists():
            copy(path, name)
    copy(HERE / 'verify_bundle.py', Path('verify_bundle.py'))
    spooler = str(Path.home() / '.local/bin/tsp')
    logs = BUNDLE / 'logs'
    logs.mkdir()
    (logs / 'tsp-snapshot.txt').write_text(subprocess.check_output([spooler, '-l'], text=True))
    for job in json.loads((HERE / 'jobs.json').read_text())['jobs']:
        number = str(job['job_id'])
        state = subprocess.check_output([spooler, '-s', number], text=True).strip()
        if state != 'finished':
            continue  # In particular, do not wait on this packaging job itself.
        (logs / f'tsp-{number}-info.txt').write_text(subprocess.check_output([spooler, '-i', number], text=True))
        output = Path(subprocess.check_output([spooler, '-o', number], text=True).strip())
        if output.is_file():
            copy(output, Path('logs') / f'tsp-{number}.log')
    records = {}
    for path in sorted(BUNDLE.rglob('*')):
        if path.is_file():
            records[str(path.relative_to(BUNDLE))] = dict(bytes=path.stat().st_size, sha256=sha(path))
    manifest = dict(included=records, omitted_checkpoints=omitted,
        git_head=subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip(),
        freeze_sha256=sha(HERE / 'FREEZE.json'), elapsed_seconds=time.perf_counter()-start,
        attack_data_used=False, train4_used=False, prepared_training_arrays_included=False)
    (BUNDLE / 'BUNDLE_MANIFEST.json').write_text(json.dumps(manifest, indent=2)+'\n')
    archive = DEST / 'a40-state-identity.tar.gz'
    with tarfile.open(archive, 'w:gz') as stream:
        stream.add(BUNDLE, arcname=BUNDLE.name)
    info = dict(archive=str(archive.relative_to(ROOT)), bytes=archive.stat().st_size,
                sha256=sha(archive), files=len(records), included_bytes=sum(v['bytes'] for v in records.values()),
                elapsed_seconds=time.perf_counter()-start)
    (DEST / 'archive.json').write_text(json.dumps(info, indent=2)+'\n')
    print(json.dumps(info), flush=True)


if __name__ == '__main__':
    main()
