"""Verify a downloaded evidence package; no model or array analysis."""
import csv
import hashlib
import json
from pathlib import Path
import sys

root = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent
manifest = json.loads((root / 'BUNDLE_MANIFEST.json').read_text())
for relative, expected in manifest['included'].items():
    path = root / relative
    assert path.stat().st_size == expected['bytes'], relative
    with path.open('rb') as stream:
        assert hashlib.file_digest(stream, 'sha256').hexdigest() == expected['sha256'], relative
base = root / 'results/state_identity'
for run in ['preflight-v1', '00-2021-v1', '10-2021-v1', '01-2021-v1', '11-2021-v1',
            'summary-v1', 'interim-00-10-v1', 'use-audit-v1']:
    assert json.loads((base / run / 'status.json').read_text())['status'] == 'COMPLETED', run
for arm in ['00', '10', '01', '11']:
    run = base / f'{arm}-2021-v1'
    with (run / 'cases.csv').open() as stream:
        cases = list(csv.DictReader(stream))
    assert len(cases) == 680 and len({r['case_id'] for r in cases}) == 680
    assert sum(bool(r['channel']) for r in cases) == 600
    assert json.loads((run / 'replay.json').read_text())['validation1_exact']
    assert json.loads((run / 'target_exclusion.json').read_text())['actual_forward_exact']
decision = json.loads((base / 'summary-v1/decision.json').read_text())
assert decision['passed'] == all(r['passed'] for r in decision['conditions'])
assert len(manifest['omitted_checkpoints']) == 4
assert all(r['passed'] for r in json.loads((base / 'summary-v1/checks.json').read_text()))
use = json.loads((base / 'use-audit-v1/checks.json').read_text())
assert len(use) == 4 and all(r['exact_saved_replay'] and r['weights_and_flags_unchanged'] for r in use)
print(json.dumps(dict(verified_files=len(manifest['included']),
    verified_bytes=sum(v['bytes'] for v in manifest['included'].values()),
    completed_fits=4, candidate='11', decision=decision['decision'],
    git_head=manifest['git_head'], remote_checkpoints=4), indent=2))
