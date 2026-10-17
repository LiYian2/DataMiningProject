"""Small shared I/O and the frozen normal-data contract; no historical results."""
import hashlib
from importlib.metadata import PackageNotFoundError, version
import json
from pathlib import Path
import platform

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
CONTRACT = json.loads((HERE / 'contract.json').read_text())
WIDTH = CONTRACT['width']
TARGETS = CONTRACT['targets']
PERIODS = [(f'{role}{r}', r, *CONTRACT['splits'][role])
           for role in ('validation', 'calibration') for r in (1, 2)]
PERIODS.append(('train3', 3, 0, 124928))


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')


def versions():
    result = {'python': platform.python_version()}
    for name in ('numpy', 'pandas', 'scipy', 'scikit-learn', 'torch', 'einops'):
        try:
            result[name] = version(name)
        except PackageNotFoundError:
            result[name] = None
    return result


def snapshot(out, root=None):
    """Pin the recipe, and optionally verify/copy the CATCH runtime dependencies."""
    paths = {f'experiments/reproduce/{p.name}': p for p in HERE.iterdir()
             if p.suffix in ('.py', '.json', '.md', '.sh')}
    if root is not None:
        expected = json.loads((HERE / 'runtime_source.json').read_text())
        for name, digest in expected.items():
            assert sha(root / name) == digest, f'Runtime source differs: {name}'
            paths[name] = root / name
        for name in ('pyproject.toml', 'uv.lock'):
            if (root / name).exists():
                paths[name] = root / name
    for name, path in paths.items():
        target = out / 'source' / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(path.read_bytes())
    write_json(out / 'source_sha256.json', {name: sha(path) for name, path in paths.items()})


def load_prepared(data):
    assert json.loads((data / 'status.json').read_text())['status'] == 'COMPLETED'
    assert json.loads((data / 'manifest.json').read_text())['contract_sha256'] == sha(HERE / 'contract.json')
    arrays = {}
    for r in (1, 2, 3):
        name = f'train{r}_real.npy'
        assert sha(data / name) == CONTRACT['cache_sha256'][name], name
        arrays[r] = np.load(data / name, mmap_mode='r')
    return arrays


def state_digest(state):
    digest = hashlib.sha256()
    for key, value in state.items():
        digest.update(key.encode())
        digest.update(memoryview(value.detach().cpu().numpy()).cast('B'))
    return digest.hexdigest()
