"""Execute only the frozen four fits and the bounded density-matching rule."""
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import signal
import subprocess
import traceback


ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / 'results/completion/loop-v1'
RECORD = BASE / 'family_execution.json'
FREEZE = ROOT / 'experiments/completion/LOOP_FREEZE.json'
SUMMARY = ROOT / 'results/completion/loop-summary-v1'


def now():
    return datetime.now(timezone.utc).isoformat()


def sha(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def check_freeze(expected=None):
    digest = sha(FREEZE)
    assert expected is None or digest == expected, 'Family freeze changed during execution'
    frozen = json.loads(FREEZE.read_text())
    required = ('run_loop_family.py', 'loop_family.sbatch', 'loop_summary.py',
                'loop_train.py', 'loop_prior.py', 'LOOP_PROTOCOL.md', 'run.sh')
    assert {f'experiments/completion/{name}' for name in required} <= set(frozen['source'])
    for relative, expected_digest in frozen['source'].items():
        assert sha(ROOT / relative) == expected_digest, f'Changed source: {relative}'
    for name in ('strength.json', 'manifest.json'):
        relative = f'results/completion/loop-v1/preflight/{name}'
        assert sha(ROOT / relative) == frozen['evidence'][relative], f'Changed preflight evidence: {relative}'
    return digest


def main():
    state = dict(status='RUNNING', started_utc=now(), actions=[])
    with RECORD.open('x') as stream:
        json.dump(state, stream, indent=2)
    def write():
        temporary = RECORD.with_suffix('.tmp')
        temporary.write_text(json.dumps(state, indent=2) + '\n')
        temporary.replace(RECORD)
    def interrupted(signum, _frame):
        raise InterruptedError(f'Received signal {signum}; preserve existing outputs without retry')
    signal.signal(signal.SIGTERM, interrupted)
    def run(*arguments):
        check_freeze(state['freeze_sha256'])
        action = dict(arguments=arguments, started_utc=now(), status='RUNNING')
        state['actions'].append(action); write()
        try:
            subprocess.run([str(ROOT / '.venv/bin/python'), '-u',
                            str(ROOT / 'experiments/completion' / arguments[0]), *arguments[1:]],
                           cwd=ROOT, check=True)
            folder = SUMMARY if arguments[0] == 'loop_summary.py' else BASE / (
                'reference' if arguments[1] == '--reference' else arguments[2])
            assert json.loads((folder / 'status.json').read_text())['status'] == 'COMPLETED'
        except BaseException as error:
            action.update(status='FAILED', failed_utc=now(), error=repr(error),
                          returncode=getattr(error, 'returncode', None))
            write()
            raise
        action.update(status='COMPLETED', completed_utc=now()); write()
    try:
        assert json.loads((BASE / 'preflight/status.json').read_text())['status'] == 'COMPLETED'
        state['freeze_sha256'] = check_freeze(); write()
        occupied = [path for path in [SUMMARY] + [BASE / name for name in
            ('reference', 'physical', 'shuffled', 'physical-weak', 'generic1', 'generic2', 'generic3')] if path.exists()]
        assert not occupied, f'Refuse duplicate or mixed execution; preserve existing directories: {occupied}'
        run('loop_train.py', '--reference')
        for cell in ('physical', 'shuffled', 'physical-weak'):
            run('loop_train.py', '--cell', cell)
        for attempt in range(1, 4):
            run('loop_train.py', '--cell', f'generic{attempt}')
            decision = json.loads((BASE / f'generic{attempt}/matching_after.json').read_text())['decision']
            state['matching_decision'] = decision; write()
            assert decision['status'] in ('RUN', 'MATCHED', 'UNMATCHED')
            if decision['status'] != 'RUN':
                break
        assert decision['status'] != 'RUN', 'Frozen three-fit matching cap violated'
        run('loop_summary.py')
        gate = json.loads((SUMMARY / 'gate.json').read_text())
        assert gate['candidate'] == 'physical' and gate['scoring'] == 'time'
        assert gate['decision'] in ('STOP', 'ELIGIBLE_FOR_SEPARATE_CONFIRMATION')
        state['scientific_decision'] = gate['decision']
        check_freeze(state['freeze_sha256'])
        state.update(status='COMPLETED', completed_utc=now()); write()
    except BaseException:
        state.update(status='FAILED', failed_utc=now(), traceback=traceback.format_exc()); write()
        raise


if __name__ == '__main__':
    main()
