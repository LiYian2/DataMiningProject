from pathlib import Path
from datetime import datetime,timezone
import base64,hashlib,json
r=Path('results/redesign20261118').resolve();e=r/'enhancement-v1';base='enhancement-prior-v1/worker-batch-submissions'
files={};inventory={};counts={};started_threads_checked=0
read=lambda p:json.loads(p.read_text())
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
def add(p):
 p=Path(p).resolve();b=p.read_bytes();rel=str(Path(base)/p.relative_to(r));files[rel]=base64.b64encode(b).decode();inventory[rel]={'source_path':str(p),'bytes':len(b),'sha256':hashlib.sha256(b).hexdigest()}
worker_plan=e/'prior/worker_plan.json'; assert sha(worker_plan)=='43f1d651c9ac5f8f17cb2966df840b2b5a99ed11839341b15e4bf90c2c031f24'
for phase,n in [('normal',20),('attack',15)]:
 pp=e/'prior-orchestration'/f'{phase}-batch-plan.json';sp=e/'prior-orchestration'/f'{phase}-batch-submitted.json';p=read(pp);s=read(sp)
 assert p['worker_plan_sha256']==sha(worker_plan) and s['plan_sha256']==sha(pp) and s['state']=='SUBMITTED' and s['workers']==p['workers'] and len(p['workers'])==n
 assert {(w['id'],w['choice']) for w in p['workers']}=={(w['id'],w['checkpoint_choice']) for w in read(worker_plan)['jobs'] if w['stage']==phase}
 for i,w in enumerate(p['workers']):
  assert w['gpu']==str(i%2)
  name='enhance-prior-'+phase+'-'+w['id'].removeprefix('prior-')+'-'+w['choice']+'-v1'
  ip=e/'prior-orchestration'/f'{name}.intent.json';dp=e/'prior-orchestration'/f'{name}.submitted.json';lp=r/'submissions'/f'{name}.json'
  intent=read(ip);submitted=read(dp);ledger=read(lp);cmd=ledger['command']
  assert intent['threads']==2 and intent['configured_queue_capacity']==4 and intent['gpu']==ledger['gpu']==w['gpu'] and intent['command']==cmd
  assert submitted['intent_sha256']==sha(ip) and submitted['ledger_sha256']==sha(lp) and submitted['ledger']==ledger
  assert cmd[2:5]==['-m','experiments.redesign20261118.enhancement_control','run'] and cmd[cmd.index('--stage')+1]=='prior-'+phase and cmd[cmd.index('--candidate')+1]==w['id'] and cmd[cmd.index('--choice')+1]==w['choice'] and cmd[cmd.index('--job-name')+1]==name
  jobpath=r/'jobs'/name/'receipt.json'
  if jobpath.exists():
   job=read(jobpath);assert job['threads']==2 and job['command']==cmd and str(job['gpu'])==w['gpu'];started_threads_checked+=1
  for f in (ip,dp,lp):add(f)
 for f in (pp,sp):add(f)
 counts[phase]=n
summary={'captured_utc':datetime.now(timezone.utc).isoformat(),'phase':'worker-batch-submissions','worker_counts':counts,'started_job_threads_verified':started_threads_checked,'arrays_or_labels_read':False,'original_bytes_preserved':True,'arrays_or_checkpoints_copied':False,'omitted_large_files':[]}
print(json.dumps({'phase':base,'summary':summary,'inventory':inventory,'files_base64':files},separators=(',',':')))
