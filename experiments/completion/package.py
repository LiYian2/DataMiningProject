"""Package the completed mask, semantics, soft-loop and clean-run evidence.

Run only in an ordinary CPU Slurm job after all completion gates pass. This
copies saved evidence, hashes content, and verifies two complete Git bundles;
it performs no fitting, inference, raw-data reads, or checkpoint rehashing.
"""
import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shutil
import subprocess
import tarfile
import time

from verify_bundle import (CLEAN, RAW_ATTACK, COMPLETION, METRIC_REPLAY, OLD_ATTACKS, OLD_TRAINING, SUMMARIES,
                           completion_gate, relative, sha, verify, verify_git)


ROOT = Path(__file__).resolve().parents[2]
HERE = Path('experiments/completion')


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + '\n')


def weight_record(root, path):
    """Use the completed fit's recorded hash; stat never reads checkpoint bytes."""
    record = dict(path=str(path.relative_to(root)), bytes=path.stat().st_size,
                  symlink_target=os.readlink(path) if path.is_symlink() else None)
    if path.name != 'checkpoint.pt':
        return dict(record, sha256=None, hash_manifest=None,
                    hash_origin='Failure/debug weight omitted; no completed checkpoint hash is asserted.')
    manifest_path = path.parent / 'manifest.json'
    manifest = json.loads(manifest_path.read_text())
    if 'source_checkpoint' in manifest:
        source = Path(manifest['source_checkpoint'])
        source = source if source.is_absolute() else root / source
        assert source.is_relative_to(root)
        manifest_path = source.parent / 'manifest.json'
        assert sha(manifest_path) == manifest['anchor_manifest_sha256']
        manifest = json.loads(manifest_path.read_text())
        assert path.resolve() == source.resolve()
    digest = manifest['checkpoint_sha256']
    assert len(digest) == 64 and all(character in '0123456789abcdef' for character in digest)
    return dict(record, sha256=digest, hash_manifest=str(manifest_path.relative_to(root)),
                hash_origin='Completed training manifest; packaging does not rehash weights.')


def source_inventory(root):
    """The actual frozen source closure, plus the readable completion/recipe files."""
    paths = {}
    for name in ('MASK_FREEZE.json', 'MASK_EVALUATION_FREEZE.json',
                 'LOOP_PREFLIGHT_FREEZE.json', 'LOOP_FREEZE.json'):
        frozen = json.loads((root / HERE / name).read_text())
        for item, digest in frozen['source'].items():
            assert paths.get(item, digest) == digest, f'Conflicting source freezes: {item}'
            paths[item] = digest
    for item, digest in json.loads((root / 'experiments/reproduce/runtime_source.json').read_text()).items():
        assert paths.get(item, digest) == digest
        paths[item] = digest
    semantic = json.loads((root / HERE / 'semantics/FREEZE.json').read_text())
    for name, digest in semantic['sources'].items():
        paths[str(HERE / 'semantics' / name)] = digest
    for name, digest in paths.items():
        assert sha(root / relative(name)) == digest, f'Frozen source changed: {name}'
    for folder in (HERE, Path('experiments/reproduce')):
        for path in (root / folder).rglob('*'):
            if path.is_file() and not path.is_symlink() and '__pycache__' not in path.parts:
                assert path.suffix != '.pt'
                name = str(path.relative_to(root))
                paths.setdefault(name, sha(path))
    for name in ('pyproject.toml', 'uv.lock', 'README.md', 'AGENTS.md', 'experiments/CONTINUATION.md'):
        paths[name] = sha(root / name)
    return paths


def git_bundle(repo, destination):
    """Full history, including detached HEAD; reject tracked raw data/weights."""
    objects = subprocess.check_output(['git', 'rev-list', '--objects', '--all', 'HEAD'], cwd=repo, text=True)
    for line in objects.splitlines():
        parts = line.split(' ', 1)
        if len(parts) == 2:
            path = Path(parts[1])
            assert path.suffix != '.pt' and 'dataset' not in path.parts, f'Forbidden artifact in Git history: {path}'
    head = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=repo, text=True).strip()
    dirty = subprocess.check_output(['git', 'status', '--porcelain', '--untracked-files=no'], cwd=repo, text=True)
    subprocess.run(['git', 'bundle', 'create', str(destination), '--all', 'HEAD'], cwd=repo, check=True)
    checked = verify_git(destination, head)
    return dict(head=head, tracked_worktree_status=dirty, verified_in_empty_repository=True, **checked)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=ROOT)
    parser.add_argument('--out', type=Path)
    args = parser.parse_args()
    assert __debug__, 'Run without python -O: integrity assertions must be enabled.'
    root = args.root.resolve()
    dest = args.out.resolve() if args.out else root / 'results/completion-package-v1'
    assert not any(dest.is_relative_to(root / folder) for folder in (COMPLETION, CLEAN, RAW_ATTACK))
    started = time.perf_counter()
    gates = completion_gate(root)  # Refuse incomplete work before creating an output directory.
    sources = source_inventory(root)
    dest.mkdir(parents=True, exist_ok=False)
    bundle = dest / 'catch-completion'; bundle.mkdir()
    write_json(dest / 'status.json', dict(status='RUNNING'))
    omitted_weights, omitted_arrays, omitted_links = [], [], []

    def copy(path, name=None, expected=None):
        name = relative(name if name is not None else path.relative_to(root))
        assert path.is_file() and not path.is_symlink() and path.suffix != '.pt'
        assert 'dataset' not in name.parts
        if expected is not None:
            assert sha(path) == expected, str(path)
        target = bundle / name
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.exists():
            assert sha(target) == sha(path), f'Conflicting package content: {name}'
            return
        before = path.stat()
        shutil.copyfile(path, target)
        after = path.stat()
        assert (before.st_size, before.st_mtime_ns) == (after.st_size, after.st_mtime_ns), f'File changed during copy: {name}'

    def results_tree(folder):
        # Never follow the clean checkout's raw-data or shared-environment links.
        for path in sorted(folder.iterdir()):
            name = path.relative_to(root)
            if path.suffix == '.pt':
                omitted_weights.append(weight_record(root, path))
            elif path.is_symlink():
                assert name == CLEAN / 'checkout/.venv' or name.parent == CLEAN / 'checkout/dataset/hai-23.05' or name.parent == CLEAN / 'checkout/dataset/haiend-23.05', name
                omitted_links.append(dict(path=str(name), target=os.readlink(path), reason='Raw CSV or shared environment link; never followed.'))
            elif path.name in ('__pycache__', '.git'):
                continue
            elif path.is_dir():
                results_tree(path)
            elif name.parent == CLEAN / 'artifacts/data' and path.name in {f'train{r}_real.npy' for r in (1, 2, 3)}:
                manifest_path = path.parent / 'manifest.json'
                digest = json.loads(manifest_path.read_text())['cache_sha256'][path.name]
                omitted_arrays.append(dict(path=str(name), bytes=path.stat().st_size, sha256=digest,
                    hash_manifest=str(manifest_path.relative_to(root)), hash_origin='Completed preparation manifest; not rehashed during packaging.'))
            else:
                copy(path)

    try:
        for folder in (COMPLETION, CLEAN, RAW_ATTACK):
            results_tree(root / folder)
        for folder in (*OLD_TRAINING, *OLD_ATTACKS):
            for path in sorted((root / folder).rglob('*')):
                if path.is_file() and path.suffix in ('.csv', '.json'):
                    copy(path)
            if folder in OLD_TRAINING:
                omitted_weights.append(weight_record(root, root / folder / 'checkpoint.pt'))
        # These exact small inputs make both --root summaries replayable. In
        # particular, loop uses cache metadata and mask uses old copy-preflight counts.
        for folder in SUMMARIES:
            summary = json.loads((root / folder / 'manifest.json').read_text())
            for name, digest in summary['input_sha256'].items():
                path = root / relative(name)
                assert path.suffix in ('.csv', '.json')
                copy(path, expected=digest)
        metric_inputs = json.loads((root / METRIC_REPLAY / 'inputs_to_package.json').read_text())
        for name, digest in metric_inputs['input_sha256'].items():
            copy(root / relative(name), expected=digest)
        for name, digest in sources.items():
            copy(root / name, expected=digest)  # At root-relative paths, not under an extra source/ prefix.
        log_paths = sorted((root / 'logs').glob('completion-*'))
        own_job = os.environ.get('SLURM_JOB_ID')
        for path in log_paths:
            if path.is_file() and path.suffix in ('.out', '.err', '.log', '.txt'):
                if own_job and path.stem.endswith('-' + own_job):
                    continue  # The active packager log is still changing; its final summary is archive.json.
                copy(path)
        assert any(path.suffix == '.out' for path in log_paths), 'No completion Slurm logs found.'
        (bundle / 'git').mkdir()
        git_records = {}
        for name, repo in (('dm', root), ('CATCH', root / 'CATCH')):
            path = bundle / 'git' / f'{name}.bundle'
            record = git_bundle(repo, path)
            record['path'] = str(path.relative_to(bundle))
            git_records[name] = record
        assert completion_gate(root) == gates, 'Completion evidence changed during packaging.'
        assert completion_gate(bundle) == gates
        readme = '''# CATCH completion evidence capsule

This capsule covers the completed semantic35 audit, six main mask/input cells
(plus two auxiliary copy controls), bounded CATCH soft-loop screen, and fresh
normal-data CATCH/PCA/Isolation Forest rerun, and a representative fresh CATCH
raw-attack evaluation with the fixed seed2021 model. It does not claim every proposal
deliverable is finished or that a new detector succeeded. See
experiments/completion/REQUIREMENTS_EVIDENCE.md and the saved scientific gates.

Keep this extracted capsule immutable. Do not create a virtual environment,
install packages, write outputs, or allow Python bytecode caches inside it.
Use Python 3.11 or newer and Git to verify content and both complete Git bundles:

    python -B experiments/completion/verify_bundle.py .

Replay the two summaries into fresh sibling directories (NumPy/Pandas; the
soft-loop helper also imports the locked Torch package, without model execution):

    python -B experiments/completion/mask_summary.py --root . --out ../mask-summary-replay
    python -B experiments/completion/loop_summary.py --root . --out ../loop-summary-replay

Here `python` must refer to the appropriate environment located outside the
capsule. Restore the Git bundles into a separate source checkout and install
the locked environment there, not in this extracted directory. Fresh environment
installation and cross-hardware training equality were not tested in this round.
The reviewed wrapper `experiments/completion/replay_summaries.py`, run from that
separate checkout with its locked .venv, verifies before/after bundle integrity
and compares every declared summary output byte-for-byte. Give it an absolute
`--bundle` path and a fresh `--out` path outside the capsule. No raw data or
model weights are needed for the summary replay. The wrapper also executes the
frozen scoring code on the included 24 prediction arrays and four label/metadata
assets, comparing four metric CSVs and the label audit exactly. That functional
metric replay uses already-observed labels; it is not new model inference or an
independent implementation. See experiments/completion/READER_GUIDE.md.

All newly generated numerical outputs are retained except the three prepared
normal training arrays and *.pt neural weights. Weight SHA values come from
completed trainer manifests and were not recalculated by the packager. The
loop reference symlink names its old training anchor. The five old training
folders and two old attack folders include CSV/JSON only; old large arrays are
not included. No raw dataset, virtual environment, or raw-data symlink is included.

The isolated clean checkout's ordinary source files, fresh numerical results,
and exact comparison remain under results/reproduce/hai-normal-2021-v1. The
environment was shared, not independently reinstalled. Rerunning raw-data
training requires the original six normal CSVs and locked environment; see
experiments/reproduce/README.md. Saved-result summary replay needs neither raw
data nor weights. The raw-attack lane reads four original HAI feature/label CSVs
and the fresh normal checkpoint, regenerates eight prediction files, and compares
the four tables against versioned prior reference values. Its actual results and
limitations are under results/reproduce/hai-attack-2021-v1 and the reader guide.
Git bundles preserve history; source snapshots preserve the
actual frozen versions used by each experiment. Integrity checks are not an
independent replication or a claim of attack generalization.
'''
        (bundle / 'PACKAGE_README.md').write_text(readme)
        included = {str(path.relative_to(bundle)): dict(bytes=path.stat().st_size, sha256=sha(path))
                    for path in sorted(bundle.rglob('*')) if path.is_file()}
        manifest = dict(schema_version=1, created_utc=datetime.now(timezone.utc).isoformat(),
            included=included, completion_gate=gates, git=git_records,
            source_sha256=sources, omitted_weights=omitted_weights,
            omitted_prepared_training_arrays=omitted_arrays, omitted_symlinks=omitted_links,
            old_training_csv_json=[str(x) for x in OLD_TRAINING], old_attack_csv_json=[str(x) for x in OLD_ATTACKS],
            old_arrays_included=False, raw_data_included=False, train4_used=False,
            packaging_reads_checkpoint_bytes=False, scoring_or_training_performed=False,
            active_packager_log_excluded=True, slurm_job_id=own_job,
            source_root=str(root), elapsed_before_verification_seconds=time.perf_counter() - started)
        write_json(bundle / 'BUNDLE_MANIFEST.json', manifest)
        verification = verify(bundle)
        write_json(dest / 'verification.json', verification)
        archive = dest / 'catch-completion.tar.gz'
        with tarfile.open(archive, 'w:gz', compresslevel=3) as stream:
            stream.add(bundle, arcname=bundle.name)
        info = dict(archive=str(archive), bytes=archive.stat().st_size, sha256=sha(archive),
                    files=len(included), included_bytes=sum(row['bytes'] for row in included.values()),
                    manifest_sha256=sha(bundle / 'BUNDLE_MANIFEST.json'),
                    elapsed_seconds=time.perf_counter() - started, verification=verification)
        write_json(dest / 'archive.json', info)
        write_json(dest / 'status.json', dict(status='COMPLETED'))
        print(json.dumps(info, indent=2), flush=True)
    except BaseException as error:
        write_json(dest / 'status.json', dict(status='FAILED', error=repr(error)))
        raise


if __name__ == '__main__':
    main()
