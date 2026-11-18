"""Read-only own-stage/prior-fit observer; never reads labels or numerical arrays."""
from collections import Counter,defaultdict
from datetime import datetime,timezone
from pathlib import Path
import json,time

r=Path('results/redesign20261118').resolve();e=r/'enhancement-v1'
previous=None;seen=set()
def read(path):
    return json.loads(path.read_text()) if path.is_file() else None

while True:
    counts=defaultdict(Counter); failures=[]; stages=[];fits=[]
    expected={'physical_pilots':3,'generic_pilots':5,'formal_priors':9}
    plan=read(e/'prior/worker_plan.json')
    if plan:
        for phase in ('normal','attack'):
            expected['prior-'+phase]=sum(x['stage']==phase for x in plan['jobs'])
    for path in sorted((r/'submissions').glob('secondary-*.json')):
        sub=read(path);name=sub['name'];command=sub['command']
        if name.startswith('secondary-physical-pilot-'): phase='physical_pilots'
        elif name.startswith('secondary-generic-pilot-'): phase='generic_pilots'
        elif name.startswith('secondary-fit-'): phase='formal_priors'
        else:continue
        job=read(r/'jobs'/name/'receipt.json');folder=Path(command[command.index('--out')+1])
        status=read(folder/'status.json');fit=read(folder/'fit.json');density=read(folder/'density.json')
        state='queued' if job is None else job['status'].lower()
        reason=None
        if job:
            if job.get('command')!=command or str(job.get('gpu'))!=str(sub['gpu']) or job.get('threads')!=2:reason='job_identity_mismatch'
            if job.get('status')=='FAILED' or job.get('exit_code',0)!=0:reason='job_failed'
            if job['status']=='COMPLETED':
                if not(status and status.get('status')=='COMPLETED' and fit and fit.get('family')=='physical' and density and fit.get('validation_density')==density):reason='completed_job_lacks_full_prior_receipts'
                else:state='complete'
        if reason:failures.append(dict(name=name,reason=reason));state='failed'
        counts[phase][state]+=1
        fits.append(dict(name=name,phase=phase,state=state,gpu=str(sub['gpu']),tsp_id=sub['tsp_id'],
                         native_status=status.get('status') if status else None,
                         update=status.get('update',status.get('updates')) if status else None))
    for path in sorted((e/'prior-orchestration').glob('*.submitted.json')):
        sub=read(path)['ledger'];name=sub['name'];command=sub['command'];stage=command[command.index('--stage')+1]
        candidate=command[command.index('--candidate')+1] if '--candidate' in command else None
        choice=command[command.index('--choice')+1] if '--choice' in command else None
        key=f'{stage}-{candidate}-{choice}' if candidate else stage
        run=read(e/'runs'/key/'receipt.json');job=read(r/'jobs'/name/'receipt.json')
        state='queued' if job is None else job['status'].lower();reason=None
        if job:
            if job.get('command')!=command or str(job.get('gpu'))!=str(sub['gpu']) or job.get('threads')!=2:reason='job_identity_mismatch'
            if job.get('status')=='FAILED' or job.get('exit_code',0)!=0:reason='job_failed'
            if job['status']=='COMPLETED':
                if not(run and run.get('status')=='COMPLETED' and run.get('exit_code')==0):reason='completed_job_lacks_adapter_receipt'
                else:state='complete'
        if run and run.get('status')=='FAILED':reason='adapter_failed'
        if reason:state='failed';failures.append(dict(name=name,reason=reason))
        counts[stage][state]+=1
        if stage not in expected:expected[stage]=1
        stages.append(dict(name=name,stage=stage,state=state,gpu=str(sub['gpu']),tsp_id=sub['tsp_id'],
                           native_status=run.get('status') if run else None))
    events=[]
    for phase,values in counts.items():
        if values['complete']==expected[phase] and phase not in seen:
            seen.add(phase);events.append(dict(type='phase_complete',phase=phase,tasks=expected[phase]))
    state=dict(phases={p:dict(expected=expected[p],**v) for p,v in sorted(counts.items())},
               fits=fits,stages=stages,failures=failures,arrays_or_labels_read=False)
    fingerprint=json.dumps(state,sort_keys=True)
    if fingerprint!=previous or events:
        print(json.dumps(dict(utc=datetime.now(timezone.utc).isoformat(),events=events,**state),separators=(',',':')),flush=True)
        previous=fingerprint
    if failures:
        print('PRIOR_OBSERVER_STOPPED_ON_FAILURE',flush=True);break
    if counts.get('prior-summarize',{}).get('complete')==1:
        print('PRIOR_MODULE_TERMINAL',flush=True);break
    time.sleep(60)
