"""Freeze local experiment and exact upstream sources; commit before running."""
import hashlib
import json
from pathlib import Path

here = Path(__file__).resolve().parent
root = here.parents[1]
files = [*here.glob('*.py'), here/'config.json', here/'PROTOCOL.md']
files += list((root/'CATCH/ts_benchmark/baselines/catch').rglob('*.py'))
hashes = {str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(files)}
(here/'FREEZE.json').write_text(json.dumps({'sha256': hashes}, indent=2)+'\n')
print('Frozen',len(hashes),'files; commit before running the experiment.')
