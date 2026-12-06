"""One-command CPU replay, boundary tests and comparison to the committed tables."""
import argparse
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input-root', type=Path, default=HERE.parents[1])
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--figures', action='store_true')
    args = parser.parse_args()
    env = {**os.environ, 'OPENBLAS_NUM_THREADS': '1', 'OMP_NUM_THREADS': '1',
           'MPLCONFIGDIR': '/tmp/dm-operating-envelope-mpl', 'XDG_CACHE_HOME': '/tmp/dm-envelope-cache'}
    subprocess.run([sys.executable, str(HERE/'check_metrics.py')], env=env, check=True)
    subprocess.run([sys.executable, str(HERE/'run.py'), '--input-root', str(args.input_root), '--out', str(args.out)], env=env, check=True)
    reference = HERE/'evidence/run-v2/manifest.json'
    if not reference.exists():
        raise FileNotFoundError('Committed reference results are required for replay verification')
    products = json.loads(reference.read_text())['output_sha256']
    exact = {name: hashlib.sha256((args.out/name).read_bytes()).hexdigest() == digest
             for name, digest in products.items()}
    receipt = dict(all_exact=all(exact.values()), products=exact, scope='Saved-output CPU replay, not retraining or independent human execution')
    (args.out/'replay_verification.json').write_text(json.dumps(receipt, indent=2)+'\n')
    if not receipt['all_exact']:
        raise RuntimeError('Replay differs; inspect replay_verification.json, do not overwrite reference')
    if args.figures:
        subprocess.run([sys.executable, str(HERE/'plot.py'), '--source', str(args.out), '--out', str(args.out/'figures')], env=env, check=True)
    print(f'PASS: {len(exact)} deterministic evidence products match the committed run.')
