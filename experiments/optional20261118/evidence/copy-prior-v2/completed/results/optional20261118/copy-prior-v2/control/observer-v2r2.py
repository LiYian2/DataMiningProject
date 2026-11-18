"""Single read-only journal observer; no training, model reads or submissions."""
import datetime
import fcntl
import json
import os
from pathlib import Path
import time

CONTROL=Path('/tmp/catch-copyprior-controller-v2r1')
lock=(CONTROL/'observer-v2r2.lock').open('w')
fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
after='2026-11-18T11:16:12.298500+00:00'
seen=0;last_heartbeat=0
wanted={'stage_progress','heartbeat','stage_completed','failure','controller_failed','completed'}
def output(value):
    line=json.dumps(value,sort_keys=True)
    with (CONTROL/'observer-v2r2.jsonl').open('a') as stream:stream.write(line+'\n')
    print(line,flush=True)
output(dict(kind='observer_resumed',pid=os.getpid(),after_utc=after))
while True:
    with (CONTROL/'journal.jsonl').open() as stream:
        stream.seek(seen)
        for line in stream:
            item=json.loads(line)
            if item['utc']>after and item['kind'] in wanted:output(item)
        seen=stream.tell()
    status=json.loads((CONTROL/'status.json').read_text())
    if status['status'] in ('COMPLETED','FAILED'):
        output(dict(kind='observer_terminal',status=status['status'],controller_pid=status['pid']))
        break
    if time.monotonic()-last_heartbeat>=300:
        proc=Path('/proc')/str(status['pid'])/'cmdline'
        alive=proc.exists() and b'catch-copyprior-controller-v2r1.py' in proc.read_bytes()
        output(dict(kind='observer_heartbeat',utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
                    controller_alive=alive,stage=status['stage'],counts=status.get('counts',{})))
        if not alive:raise RuntimeError('Durable controller is absent; no workload action taken')
        last_heartbeat=time.monotonic()
    time.sleep(30)
