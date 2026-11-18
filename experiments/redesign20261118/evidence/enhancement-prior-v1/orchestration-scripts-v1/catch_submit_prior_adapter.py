"""Submit one authorized frozen adapter stage with a durable pre-enqueue intent."""
import datetime
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from experiments.redesign20261118 import campaign as c

stage, gpu, *extra = sys.argv[1:]
allowed = {'physical-submit','physical-select','generic-submit','physical-freeze',
           'formal-submit','formal-audit','prior-freeze','prior-normal','prior-calibrate',
           'prior-freeze-attacks','prior-attack','prior-evaluate-best','prior-evaluate-terminal','prior-summarize'}
assert stage in allowed and gpu in ('0','1','cpu')
worker = stage in ('prior-normal','prior-attack')
assert (len(extra)==2) == worker
assert (gpu != 'cpu') == worker
e=(c.OUT/'enhancement-v1').resolve()
f=c.read(e/'freeze.json')
assert c.sha(e/'freeze.json')=='1582d9f4283de38f9b406df69fc2436858ad6b8019af9b7c7b86142ba2313fd4'
assert c.sha(e/'commands.json')==f['commands_sha256']=='525f2e831f09d52e29eec432a02b924b1f11136c83b535504ab20a0eebe3f56d'
assert f['main_package']['sha256']=='92ec410c60994cccdc1fd46adff4ad93c7f2818c5f2340165ea6833a1f512523'
assert c.sha(Path(f['main_package']['path']))==f['main_package']['sha256']
root_freeze_job=c.read(c.OUT/'jobs/enhancement-freeze-v1/receipt.json')
assert root_freeze_job['status']=='COMPLETED' and root_freeze_job['exit_code']==0
assert f['common']['length']==256 and f['common']['updates']==8000 and f['common']['batch_size']==32 and f['common']['draws']==8
suffix=stage.removeprefix('prior-')
candidate=choice=None
if worker:
    candidate,choice=extra
    assert choice in ('best','terminal') and candidate.startswith('prior-')
    plan=c.read(e/'prior/worker_plan.json')
    assert any(x['stage']==stage.removeprefix('prior-') and x['id']==candidate and x['checkpoint_choice']==choice for x in plan['jobs'])
    suffix+='-'+candidate.removeprefix('prior-')+'-'+choice
name='enhance-prior-'+suffix+'-v1'
command=[f['python'],'-B','-m','experiments.redesign20261118.enhancement_control','run',
         '--package-dir',str(e),'--stage',stage,'--job-name',name]
if worker: command += ['--candidate',candidate,'--choice',choice]
key=f'{stage}-{candidate}-{choice}' if worker else stage
assert not (e/'runs'/key).exists(), 'Preserve existing adapter execution; do not silently retry'
assert not (c.OUT/'jobs'/name).exists() and not (c.OUT/'submissions'/f'{name}.json').exists(), 'Existing job identity must be inspected'
sock=f'/tmp/catch-redesign-20261118-{"cpu" if gpu=="cpu" else "gpu"+gpu}.sock'
capacity=int(subprocess.check_output(['tsp','-S'],env=dict(os.environ,TS_SOCKET=sock),text=True).strip())
assert capacity==(2 if gpu=='cpu' else 4), 'Do not silently adapt a changed queue capacity'
folder=e/'prior-orchestration';folder.mkdir(exist_ok=True)
intent=folder/f'{name}.intent.json'; submitted=folder/f'{name}.submitted.json'
assert not intent.exists() and not submitted.exists(), 'Existing intent requires explicit reconciliation'
value=dict(state='INTENT',name=name,stage=stage,candidate=candidate,choice=choice,gpu=gpu,threads=2,
           command=command,main_package_sha256=f['main_package']['sha256'],freeze_sha256=c.sha(e/'freeze.json'),
           commands_sha256=f['commands_sha256'],queue_socket=sock,configured_queue_capacity=capacity,
           source_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=c.ROOT,text=True).strip(),
           prepared_utc=datetime.datetime.now(datetime.timezone.utc).isoformat())
with intent.open('x') as stream:json.dump(value,stream,indent=2);stream.write('\n');stream.flush();os.fsync(stream.fileno())
ledger=c.submit(name,gpu,command,threads=2)
assert ledger['command']==command and str(ledger['gpu'])==gpu
result=dict(state='SUBMITTED',intent_sha256=c.sha(intent),ledger=ledger,
            ledger_path=str(c.OUT/'submissions'/f'{name}.json'),ledger_sha256=c.sha(c.OUT/'submissions'/f'{name}.json'))
with submitted.open('x') as stream:json.dump(result,stream,indent=2);stream.write('\n')
print(json.dumps(result))
