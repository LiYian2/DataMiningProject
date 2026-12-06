"""Commit the resulting freeze before running a new numerical audit."""
import hashlib
import json
from pathlib import Path

here = Path(__file__).resolve().parent
root = here.parents[1]
paths = sorted([*here.glob('*.py'), here/'protocol.json', here/'INPUTS.json', here/'PLAN.md', here/'PROTOCOL.md',
                root/'experiments/reproduce/attack_assets/event_eligibility.csv',
                *[root/'experiments/triage/evidence/stream128-v1'/name for name in
                  ('detection.csv', 'point_metrics.csv', 'normal_burden.csv')]])
hashes = {str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
(here/'FREEZE.json').write_text(json.dumps(dict(source_sha256=hashes), indent=2)+'\n')
print(f'Frozen {len(paths)} sources; commit before run.py.')
