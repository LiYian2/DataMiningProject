"""One metadata-only finalizer; no submission, queue mutation, or model imports."""
import fcntl
import hashlib
import json
import os
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT=Path('/hpc2hdd/home/wchen330/jhspoolers/DataMiningProject-redesign-20261118').resolve()
R=ROOT/'results/swat20261118'
STATE=Path('/tmp/catch-swat-execution-finalizer-v1')
PYTHON=ROOT/'.venv/bin/python'
SOURCE_SHA='2080c22914e00f5505198c6cffdfebdc6fc52c4488f2500ae587c51aff764a8e'
FILES=[R/'calibration-v2/package_receipt.json',R/'calibration-v2/independent-audit/receipt.json',
       R/'bridge-v2/summary/receipt.json',R/'bridge-v2/independent-audit/receipt.json']
FIELDS=['complete_job','job','parent_job','job']

def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

def read(p):return json.loads(Path(p).read_text())

def write(status,**extra):
    value=dict(status=status,utc=datetime.now(timezone.utc).isoformat(),pid=os.getpid(),**extra)
    temp=STATE/'state.tmp';temp.write_text(json.dumps(value,indent=2,sort_keys=True)+'\n')
    os.replace(temp,STATE/'state.json')
    with (STATE/'events.jsonl').open('a') as stream:stream.write(json.dumps(value,sort_keys=True)+'\n')

def readiness():
    states=[]
    for path,field in zip(FILES,FIELDS):
        if not path.exists():states.append(dict(path=str(path),native='ABSENT',outer='ABSENT'));continue
        v=read(path);n=v.get('status');item=v.get(field,{})
        outer=Path(item.get('path',item.get('receipt_path','/nonexistent')))
        job=read(outer) if outer.is_file() else {}
        states.append(dict(path=str(path),native=n,outer=job.get('status','ABSENT'),exit_code=job.get('exit_code')))
        if n=='FAILED' or job.get('status')=='FAILED':raise RuntimeError('Upstream failure: '+json.dumps(states[-1]))
    return states,all(x['native']=='COMPLETED' and x['outer']=='COMPLETED' and x['exit_code']==0 for x in states)

def main():
    STATE.mkdir(exist_ok=True)
    with (STATE/'lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        assert not (STATE/'state.json').exists(),'Existing state must be preserved/reviewed'
        assert not (R/'execution-complete.json').exists(),'Closure already exists'
        command=[str(PYTHON),'-B','-m','experiments.swat20261118.execution']
        for path in FILES:command+=['--completed-receipt',str(path)]
        command+=['--cancelled-before-start',str(R/'calibration-v1-recorder-retirement/cancelled-before-start.json')]
        (STATE/'command.json').write_text(json.dumps(command,indent=2)+'\n')
        previous=None
        try:
            while True:
                states,ready=readiness()
                if states!=previous:write('WAITING',predecessors=states);previous=states
                if ready:break
                time.sleep(60)
            assert sha(ROOT/'experiments/swat20261118/execution.py')==SOURCE_SHA,'Frozen execution source changed'
            inputs=[dict(path=str(p),sha256=sha(p)) for p in FILES]
            write('EXECUTION',predecessors=states,inputs=inputs,source_sha256=SOURCE_SHA)
            environment=dict(os.environ,OMP_NUM_THREADS='2',MKL_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2',NUMEXPR_NUM_THREADS='2')
            with (STATE/'execution.stdout').open('w') as out,(STATE/'execution.stderr').open('w') as err:
                result=subprocess.run(command,cwd=ROOT,env=environment,stdout=out,stderr=err)
            assert result.returncode==0, f'Execution exited {result.returncode}'
            assert read(R/'execution-complete.json')['status']=='COMPLETED'
            write('WAIT_RESOURCE_SAMPLER_EXIT',execution= dict(path=str(R/'execution-complete.json'),sha256=sha(R/'execution-complete.json')))
            for _ in range(10):
                with (R/'resource-samples.jsonl').open('rb') as f:
                    try:fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
                    except BlockingIOError:pass
                    else:break
                time.sleep(15)
            else:raise RuntimeError('Resource sampler did not release its lock after closure')
            with (STATE/'collection.stdout').open('w') as out,(STATE/'collection.stderr').open('w') as err:
                result=subprocess.run([str(PYTHON),'-B','/tmp/catch-execution-collect.py'],cwd=ROOT,env=environment,stdout=out,stderr=err)
            assert result.returncode==0,f'Collection exited {result.returncode}'
            write('COMPLETED',execution=dict(path=str(R/'execution-complete.json'),sha256=sha(R/'execution-complete.json')),
                  collection='/tmp/catch-execution-final-v1-originals',inputs=inputs,source_sha256=SOURCE_SHA)
        except BaseException as error:
            write('FAILED',error=repr(error));raise

if __name__=='__main__':main()
