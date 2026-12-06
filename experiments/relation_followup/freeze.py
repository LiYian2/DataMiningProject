"""Freeze each task independently before its formal run; commit the receipt."""
import argparse
import hashlib
import json
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument('task', choices=['neural', 'partner'])
args = parser.parse_args()
here = Path(__file__).resolve().parent; root = here.parents[1]
names = ['config.json', 'support.py', 'freeze.py']
if args.task == 'neural':
    names += ['neural.py', 'run_neural.py', 'checks_neural.py', 'NEURAL_PROTOCOL.md']
else:
    names += ['partner_data.py', 'partner_models.py', 'run_partner.py', 'checks_partner.py', 'PARTNER_PROTOCOL.md']
files = [here/name for name in names]
files += [root/'experiments/relation_cancellation'/name for name in ['data.py', 'config.json', 'baselines.py']]
if args.task == 'neural':
    files += list((root/'CATCH/ts_benchmark/baselines/catch').rglob('*.py'))
hashes = {str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(files)}
(here/f'FREEZE_{args.task}.json').write_text(json.dumps({'sha256': hashes}, indent=2)+'\n')
print('Frozen', args.task, len(hashes), 'files; commit before formal execution.')
