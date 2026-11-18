"""Durable orchestration only; scientific work stays in committed GDN producers."""
from pathlib import Path
import datetime,hashlib,json,os,subprocess,sys,time,traceback
ROOT=Path.cwd().resolve();sys.path.insert(0,str(ROOT))
from experiments.redesign20261118 import campaign
R=ROOT/'results/redesign20261118';P=ROOT/'results/optional20261118/gdn-v1';O=ROOT/'results/optional20261118/orchestration/gdn-v1';PY=ROOT/'.venv/bin/python'
MOD='experiments.optional20261118.gdn_control'
def utc():return datetime.datetime.now(datetime.timezone.utc).isoformat()
def read(p):return json.loads(Path(p).read_text())
def sha(p):
 with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def save(p,v):
 p=Path(p);q=p.with_suffix(p.suffix+'.tmp');q.write_text(json.dumps(v,indent=2,allow_nan=False)+'\n');q.replace(p)
def event(kind,**values):
 print(json.dumps(dict(utc=utc(),event=kind,**values),separators=(',',':')),flush=True)
def submit(stage,command):
 name='optional-gdn-v1-'+stage;intent=O/(name+'.intent.json');submitted=O/(name+'.submitted.json');ledger=R/'submissions'/f'{name}.json'
 binding=dict(name=name,gpu='cpu',threads=2,command=list(map(str,command)))
 assert not intent.exists() and not submitted.exists() and not ledger.exists() and not (R/'jobs'/name).exists(), 'Existing metadata identity; reconcile rather than retry'
 save(intent,dict(**binding,prepared_utc=utc()));result=campaign.submit(name,'cpu',binding['command'],threads=2)
 assert result['command']==binding['command'] and result['gpu']=='cpu'
 save(submitted,dict(ledger=result,intent_sha256=sha(intent),ledger_sha256=sha(ledger)));event('submitted',name=name,tsp_id=result['tsp_id']);return name
previous={}
def inspect(name,native=None):
 lp=R/'submissions'/f'{name}.json';jp=R/'jobs'/name/'receipt.json';sub=read(lp) if lp.exists() else None;j=read(jp) if jp.exists() else None
 state={'name':name,'job_status':j['status'] if j else 'QUEUED'}
 if j:
  assert sub and j['command']==sub['command'] and str(j['gpu'])==str(sub['gpu']) and j['threads']==2,'Job identity mismatch'
  if j['status']=='FAILED' or j.get('exit_code',0)!=0:raise RuntimeError(f'Failed job retained: {name}')
 if native:
  np=Path(native);value=read(np) if np.exists() else None;state['native_status']=value['status'] if value else 'NOT_STARTED'
  if value and value['status']=='FAILED':raise RuntimeError(f'Failed native stage retained: {np}')
  hp=np.parent/'history.json'
  if hp.exists():state['update']=read(hp)[-1]['update']
  if j and j['status']=='COMPLETED':assert value and value['status']=='COMPLETED','Outer success without complete native stage'
 if previous.get(name)!=state:event('job_state',**state);previous[name]=state
 return bool(j and j['status']=='COMPLETED')
def wait_job(name,native=None):
 while not inspect(name,native):time.sleep(60)
 event('job_complete',name=name,receipt_sha256=sha(R/'jobs'/name/'receipt.json'))
def control(stage):return [PY,'-B','-m',MOD,stage,'--package',P]
def matrix(stage,folder):
 names=[f'optional-gdn-v1-{stage}-gdn-{view}-{seed}' for seed in (2021,3021,4021) for view in ('B','controller')]
 while True:
  done=[inspect(name,P/folder/name.split('-'+stage+'-',1)[1]/'receipt.json') for name in names]
  if all(done):break
  time.sleep(60)
 event('matrix_complete',stage=stage,count=len(names))
def normal_acceptance():
 rows=[]
 for seed in (2021,3021,4021):
  for view in ('B','controller'):
   for choice in ('best','terminal'):
    path=P/'fits'/f'gdn-{view}-{seed}'/choice/'calibration.json';d=read(path)
    for score,item in d['scores'].items():
     assert item['calibration_points']==110370 and item['point_quantile']==.99
     assert item['primary']['primary_quantile']==.95
     for cadence,count in [('128',857),('256',428)]:
      diag=item['reports'][cadence];assert diag['complete_reports']==count and diag['partial_reports']==4 and diag['comparison']=='strict >'
     rows.append(dict(seed=seed,input=view,choice=choice,score=score,calibration_sha256=sha(path),point_count=110370,report_counts={'128':857,'256':428},primary=.95))
 save(O/'normal-acceptance.json',dict(status='PASSED',normal_only=True,rows=rows,all_six_fits=True,all_choices=True,attack_performance_read=False,checked_utc=utc()))
 event('normal_gate_accepted',calibration_identities=len(rows),attack_freeze_sha256=sha(P/'attack_freeze.json'))
start=utc();save(O/'controller_status.json',dict(status='RUNNING',started_utc=start,pid=os.getpid()))
try:
 assert not P.exists(),'Fresh scientific package required'
 name=submit('checks',[PY,'-B','-m','experiments.optional20261118.gdn_checks']);wait_job(name)
 name=submit('freeze',control('freeze')+['--data-dir',R/'prepared-v2','--main-receipt',R/'main-package-receipt.json','--main-inference-dir',R/'inference/all']);wait_job(name)
 frozen=read(P/'freeze.json');assert frozen['status']=='FROZEN' and len(frozen['cells'])==6 and frozen['spec']['updates']==15360
 event('source_frozen',freeze_sha256=sha(P/'freeze.json'),commit=frozen['source_commit'])
 name=submit('fit-submit',control('fit-submit'));wait_job(name);matrix('fit','fits')
 name=submit('freeze-attacks',control('freeze-attacks'));wait_job(name);normal_acceptance()
 name=submit('attack-submit',control('attack-submit'));wait_job(name);matrix('attack','predictions')
 name=submit('evaluation-submit',control('evaluation-submit'));wait_job(name)
 wait_job('optional-gdn-v1-evaluate',P/'evaluation/receipt.json')
 name=submit('complete',control('complete'));wait_job(name)
 final=read(P/'package_receipt.json');assert final['status']=='COMPLETED' and final['new_fits']==6
 save(O/'controller_status.json',dict(status='COMPLETED',started_utc=start,ended_utc=utc(),pid=os.getpid(),package_receipt_sha256=sha(P/'package_receipt.json')))
 event('module_complete',package=str(P),package_receipt_sha256=sha(P/'package_receipt.json'))
except BaseException as error:
 save(O/'controller_status.json',dict(status='FAILED',started_utc=start,ended_utc=utc(),pid=os.getpid(),error=repr(error),traceback=traceback.format_exc()))
 event('controller_failed',error=repr(error));raise
