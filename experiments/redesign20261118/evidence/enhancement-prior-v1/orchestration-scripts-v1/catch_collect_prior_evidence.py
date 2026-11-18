"""Collect completed own-module small artifacts, preserving bytes and SHA identities."""
from datetime import datetime,timezone
from pathlib import Path
import base64,hashlib,json,subprocess,sys

r=Path('results/redesign20261118').resolve();e=r/'enhancement-v1'
phase=sys.argv[1];small={'.json','.jsonl','.csv','.log','.md'}
phase_stages={
 'physical-submitted':['physical-submit'], 'physical-selected':['physical-submit','physical-select'],
 'generic-submitted':['generic-submit'], 'generic-frozen':['generic-submit','physical-freeze'],
 'formal-submitted':['formal-submit'], 'formal-accepted':['formal-submit','formal-audit'],
 'prior-frozen':['prior-freeze'], 'normal-complete':['prior-normal'],
 'calibration-complete':['prior-calibrate'], 'attack-frozen':['prior-freeze-attacks'],
 'attack-complete':['prior-attack'], 'evaluation-complete':['prior-evaluate-best','prior-evaluate-terminal'],
 'summary-complete':['prior-summarize']}
assert phase in phase_stages
base='enhancement-prior-v1/'+phase;files={};inventory={};omitted=[]
read=lambda p:json.loads(p.read_text())
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
def add(path,expected=None):
 p=Path(path).resolve();assert p.is_file(),p
 assert p.is_relative_to(r),p
 if p.suffix not in small:return
 b=p.read_bytes();h=hashlib.sha256(b).hexdigest();assert expected is None or h==expected,p
 rel=str(Path(base)/p.relative_to(r));info=dict(source_path=str(p),bytes=len(b),sha256=h)
 if len(b)>25*1024*1024:omitted.append(info);return
 assert rel not in inventory or inventory[rel]['sha256']==h
 inventory[rel]=info;files[rel]=base64.b64encode(b).decode()
def job(name):
 p=r/'jobs'/name/'receipt.json';v=read(p);assert v['status']=='COMPLETED' and v['exit_code']==0 and v['threads']==2
 for x in p.parent.iterdir():
  if x.is_file():add(x)
 add(r/'submissions'/f'{name}.json')
def adapter(stage,candidate=None,choice=None):
 key=f'{stage}-{candidate}-{choice}' if candidate else stage
 p=e/'runs'/key/'receipt.json';v=read(p)
 assert v['status']=='COMPLETED' and v['exit_code']==0 and v['stage']==stage
 assert v['main_package_sha256']=='92ec410c60994cccdc1fd46adff4ad93c7f2818c5f2340165ea6833a1f512523'
 assert v['freeze_sha256']=='1582d9f4283de38f9b406df69fc2436858ad6b8019af9b7c7b86142ba2313fd4'
 suffix=stage.removeprefix('prior-')+(('-'+candidate.removeprefix('prior-')+'-'+choice) if candidate else '')
 name='enhance-prior-'+suffix+'-v1';job(name)
 for x in p.parent.iterdir():
  if x.is_file():add(x)
 for target,h in v['output_sha256'].items():add(target,h) if Path(target).suffix in small else None
 for suffix in ('intent','submitted'):add(e/'prior-orchestration'/f'{name}.{suffix}.json')
 if v.get('job_execution'):
  j=read(Path(v['job_execution']['path']));assert all(j.get(k)==value for k,value in v['job_execution']['identity'].items())
for stage in phase_stages[phase]:
 if stage in ('prior-normal','prior-attack'):
  for w in read(e/'prior/worker_plan.json')['jobs']:
   if w['stage']==stage.removeprefix('prior-'):adapter(stage,w['id'],w['checkpoint_choice'])
 else:adapter(stage)
fit_prefix={'physical-selected':'secondary-physical-pilot-','generic-frozen':'secondary-generic-pilot-','formal-accepted':'secondary-fit-'}.get(phase)
fit_count=0
if fit_prefix:
 for p in sorted((r/'submissions').glob(fit_prefix+'*.json')):
  sub=read(p);job(sub['name']);cmd=sub['command'];folder=Path(cmd[cmd.index('--out')+1]);status=read(folder/'status.json');fit=read(folder/'fit.json')
  assert status['status']=='COMPLETED' and fit['family']=='physical' and fit['normal_only'] is True
  assert fit['validation_density']==read(folder/'density.json')
  for x in folder.iterdir():
   if x.is_file():add(x)
  fit_count+=1
 assert fit_count=={'physical-selected':3,'generic-frozen':5,'formal-accepted':9}[phase]
if phase in ('physical-submitted','generic-submitted','formal-submitted'):
 prefix={'physical-submitted':'secondary-physical-pilot-','generic-submitted':'secondary-generic-pilot-','formal-submitted':'secondary-fit-'}[phase]
 for p in (r/'submissions').glob(prefix+'*.json'):add(p)
if phase=='physical-selected':add(r/'secondary/selection/main-gate.json')
if phase=='generic-frozen':
 for name in ('main-gate.json','physical.json','generic.json','freeze.json'):add(r/'secondary/selection'/name)
if phase=='prior-frozen':
 for name in ('checkpoint_freeze.json','worker_plan.json','catalog-best.json','catalog-terminal.json'):add(e/'prior'/name)
summary=dict(phase=phase,captured_utc=datetime.now(timezone.utc).isoformat(),source_commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
             main_sha256='92ec410c60994cccdc1fd46adff4ad93c7f2818c5f2340165ea6833a1f512523',fit_count=fit_count,
             original_bytes_preserved=True,arrays_or_checkpoints_copied=False,omitted_large_files=omitted)
print(json.dumps(dict(phase=base,summary=summary,inventory=inventory,files_base64=files),separators=(',',':')))
