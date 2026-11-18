"""Durable execution only: immutable copy/prior scientific stages and FIFO queues."""
import contextlib
import datetime
import fcntl
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import traceback

ROOT=Path(sys.argv[1]).resolve()
sys.path.insert(0,str(ROOT))
from experiments.optional20261118 import copy_prior_evaluate as ev
from experiments.redesign20261118 import campaign
P=ROOT/'results/optional20261118/copy-prior-v2'
R=ROOT/'results/redesign20261118'
CONTROL=Path('/tmp/catch-copyprior-controller-v2r1')
CONTROL.mkdir(exist_ok=True)
lock=(CONTROL/'controller.lock').open('w')
fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
PY=str(ROOT/'.venv/bin/python')
MODULE='experiments.optional20261118.copy_prior_evaluate'
def utc():return datetime.datetime.now(datetime.timezone.utc).isoformat()
def event(kind,**data):
    value=dict(utc=utc(),kind=kind,**data)
    with (CONTROL/'journal.jsonl').open('a') as f:f.write(json.dumps(value,sort_keys=True)+'\n')
    print(json.dumps(value,sort_keys=True),flush=True)
def status(value):
    value=dict(value,utc=utc(),pid=os.getpid(),controller_sha256=ev.sha(__file__),package_dir=str(P))
    ev.write(CONTROL/'status.json',value)
def submit_source():
    name='opt-copyprior-source-freeze-v2-recovery1'
    command=[PY,'-B','-m',MODULE,'freeze','--package-dir',str(P),'--data-dir',str(R/'prepared-v2'),
             '--main-receipt',str(R/'main-package-receipt.json'),'--enhancement-receipt',str(R/'enhancement-v1/enhancement-package-receipt.json')]
    # Validate the actual argv, rather than a separate documentation template.
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument('stage',choices=('freeze',))
    for flag in ('package-dir','data-dir','main-receipt','enhancement-receipt'):
        parser.add_argument('--'+flag,type=Path,required=True)
    parsed=parser.parse_args(command[4:])
    exact=dict(package_dir=P,data_dir=R/'prepared-v2',main_receipt=R/'main-package-receipt.json',
               enhancement_receipt=R/'enhancement-v1/enhancement-package-receipt.json')
    for key,path in exact.items():ev.require(getattr(parsed,key).resolve()==path.resolve(),'Actual freeze argument differs: '+key)
    expected={'main_receipt':('92ec410c60994cccdc1fd46adff4ad93c7f2818c5f2340165ea6833a1f512523','complete_main_package','final_main_package'),
              'enhancement_receipt':('1b6a4793105c18e2c42b37721371acec2fee6c2c1d8d32615e820667bb5c3283','complete_enhancement_package','final_enhancement_package')}
    verified={}
    for key,(digest,scope,flag) in expected.items():
        path=getattr(parsed,key).resolve();payload=ev.read(path)
        ev.require(ev.sha(path)==digest and payload['status']=='COMPLETED' and payload['scope']==scope and payload[flag] is True,
                   'Actual parent receipt path/SHA/status differs: '+key)
        verified[str(path)]=digest
    ev.require(parsed.data_dir.is_dir(),'Prepared root does not exist')
    if P.exists():ev.load(P)
    preflight=dict(status='PASS',command=command,parsed_paths={k:str(getattr(parsed,k).resolve()) for k in exact},
        parent_receipt_sha256=verified,data_manifest_sha256=ev.sha(parsed.data_dir/'manifest.json'),
        source_sha256=ev.source_freeze(),package_preexisted=P.exists(),scientific_settings_changed=False)
    ev.write(CONTROL/'launch_preflight.json',preflight,once=True)
    event('launch_preflight',parent_receipt_sha256=verified,actual_argv_checked=True)
    ledger=R/'submissions'/f'{name}.json'
    if ledger.exists():
        previous=ev.read(ledger)
        ev.require(previous['command']==command and previous['gpu']=='cpu','Source-freeze submission identity differs')
    with contextlib.redirect_stdout(io.StringIO()):receipt=campaign.submit(name,'cpu',command,threads=2)
    event('submission',name=name,gpu='cpu',tsp_id=receipt['tsp_id'])
    return name
def submit(stage,identifier=None,choice=None,block=None,gpu='cpu'):
    with contextlib.redirect_stdout(io.StringIO()):receipt=ev.submit(P,stage,gpu,identifier,choice,block)
    event('submission',name=receipt['name'],gpu=gpu,tsp_id=receipt['tsp_id'])
    return receipt['name']
def native(name):
    path=R/'jobs'/name/'receipt.json'
    if not path.exists():return dict(status='QUEUED')
    value=ev.read(path)
    ev.require(value.get('name')==name and value.get('threads')==2,'Outer receipt identity differs')
    if value['status']=='RUNNING':
        proc=Path('/proc')/str(value['pid'])/'cmdline'
        try:alive=name.encode() in proc.read_bytes()
        except OSError:alive=False
        if not alive:
            latest=ev.read(path)
            if latest['status']!='RUNNING':return latest
        value=dict(value,wrapper_alive=alive)
    return value
def wait(stage,names):
    last=None;heartbeat=0
    while True:
        values={name:native(name) for name in names};counts={}
        for value in values.values():counts[value['status']]=counts.get(value['status'],0)+1
        bad={name:value for name,value in values.items() if value['status']=='FAILED' or
             (value['status']=='COMPLETED' and value.get('exit_code')!=0) or
             (value['status']=='RUNNING' and value.get('wrapper_alive') is not True)}
        if bad:
            for name in bad:
                path=R/'jobs'/name/'stderr.log'
                if path.exists():bad[name]['stderr_tail']=path.read_text(errors='replace')[-6000:]
            event('failure',stage=stage,jobs=bad);raise RuntimeError(f'{stage}: native job failure or vanished wrapper')
        signature=json.dumps({name:value['status'] for name,value in values.items()},sort_keys=True)
        now=time.monotonic()
        if signature!=last or now-heartbeat>=300:
            updates={}
            if stage=='fits':
                for name in names:
                    identifier=name.removeprefix('opt-copyprior-fit-').removesuffix('-v2')
                    path=P/'fits'/identifier/'status.json'
                    if path.exists():updates[identifier]=ev.read(path).get('updates')
            event('stage_progress' if signature!=last else 'heartbeat',stage=stage,counts=counts,total=len(names),normal_updates=updates)
            status(dict(status='RUNNING',stage=stage,counts=counts,jobs=names))
            last=signature;heartbeat=now
        if counts.get('COMPLETED',0)==len(names):
            event('stage_completed',stage=stage,total=len(names));return
        time.sleep(60)

try:
    event('started',pid=os.getpid(),source_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),controller_sha256=ev.sha(__file__))
    snapshot=subprocess.check_output(['nvidia-smi','--query-gpu=index,name,memory.used,memory.total,utilization.gpu','--format=csv,noheader'],text=True)
    queue={}
    for gpu in ('0','1','cpu'):
        socket=f'/tmp/catch-redesign-20261118-gpu{gpu}.sock' if gpu!='cpu' else '/tmp/catch-redesign-20261118-cpu.sock'
        lines=subprocess.check_output(['tsp','-l'],env=dict(os.environ,TS_SOCKET=socket),text=True).splitlines()
        queue[gpu]=dict(header=lines[0],running=sum(' running ' in x for x in lines[1:]),queued=sum(' queued ' in x for x in lines[1:]))
    event('resource_snapshot',gpu_csv=snapshot.strip(),queues=queue)
    wait('source-freeze',[submit_source()])
    ev.load(P)
    control=P/'control';control.mkdir(exist_ok=True)
    destination=control/'controller.py'
    if destination.exists():ev.require(ev.sha(destination)==ev.sha(__file__),'Controller script differs')
    else:shutil.copyfile(__file__,destination)
    name='opt-copyprior-source-freeze-v2-recovery1'
    ev.write(P/'submissions'/f'{name}.json',ev.read(R/'submissions'/f'{name}.json'),once=True)
    jobs=[submit('fit',job['candidate'],gpu=job['gpu']) for job in ev.read(P/'fit_plan.json')['jobs']]
    wait('fits',jobs)
    wait('checkpoint-freeze',[submit('freeze-checkpoints')])
    plan=ev.read(P/'prediction_plan.json')['jobs']
    jobs=[submit('normal',job['candidate'],job['choice'],gpu=job['gpu']) for job in plan if job['stage']=='normal']
    wait('normal-predictions',jobs)
    wait('calibration',[submit('calibrate')])
    wait('attack-freeze',[submit('freeze-attacks')])
    jobs=[submit('attack',job['candidate'],job['choice'],gpu=job['gpu']) for job in plan if job['stage']=='attack']
    wait('attack-predictions',jobs)
    jobs=[submit('evaluate',choice=choice,block=block) for block in ev.BLOCKS for choice in ev.CHOICES]
    wait('evaluation',jobs)
    wait('summary',[submit('summarize')])
    receipt=ev.read(P/'summary/receipt.json')
    ev.require(receipt['status']=='COMPLETED' and receipt['new_fits']==18,'Summary incomplete')
    ev.check_hashes({item['path']:item['sha256'] for item in receipt['artifacts']})
    event('completed',summary_receipt_sha256=ev.sha(P/'summary/receipt.json'),artifacts=len(receipt['artifacts']))
    status(dict(status='COMPLETED',stage='summary',summary_receipt_sha256=ev.sha(P/'summary/receipt.json')))
except BaseException:
    failure=traceback.format_exc();event('controller_failed',traceback=failure)
    status(dict(status='FAILED',traceback=failure));raise
finally:
    if (P/'source_freeze.json').exists():
        (P/'control').mkdir(exist_ok=True)
        for name in ('status.json','journal.jsonl'):
            path=CONTROL/name
            if path.exists():shutil.copyfile(path,P/'control'/name)
