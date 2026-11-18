"""Frozen identities and durable stages for the six-fit optional GDN baseline."""
from __future__ import annotations
import datetime
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
SCOPE = 'optional_gdn_six'
SEEDS = (2021, 3021, 4021)
VIEWS = ('B', 'controller')
CHOICES = ('best', 'terminal')
SPEC = dict(history=5, common_warmup=8, length=256, cadences=[128,256], dim=64, topk=5,
            dropout=.2, batch_size=256, updates=15360, validation_every=1536,
            inference_batch=1024, lr=.001, weight_decay=0., threads=2,
            target_count=15, seeds=list(SEEDS), views=list(VIEWS), choices=list(CHOICES),
            scores=['TIME','ROBUST'], point_quantile=.99, early_stopping=False)
SOURCE_NAMES = tuple('experiments/optional20261118/'+x for x in (
    'gdn_common.py','gdn_core.py','gdn_run.py','gdn_control.py','gdn_checks.py','gdn_protocol.md','gdn_stages.sh')) + tuple(
    'experiments/relations/'+x for x in ('gdn_model.py','GDN_LICENSE','GDN_SOURCE_MANIFEST.json')) + tuple(
    'experiments/redesign20261118/'+x for x in ('data.py','evaluate.py','e_only_if.py','job.py','campaign.py'))
_CACHE = {}


def require(condition, message):
    if not condition: raise ValueError(message)


def utc(): return datetime.datetime.now(datetime.timezone.utc).isoformat()
def read(path): return json.loads(Path(path).read_text())
def sha(path):
    path=Path(path).resolve(); s=path.stat(); key=(s.st_dev,s.st_ino,s.st_size,s.st_mtime_ns,s.st_ctime_ns)
    if _CACHE.get(path,(None,))[0]==key: return _CACHE[path][1]
    with path.open('rb') as f: value=hashlib.file_digest(f,'sha256').hexdigest()
    after=path.stat(); require(key==(after.st_dev,after.st_ino,after.st_size,after.st_mtime_ns,after.st_ctime_ns),'File changed during SHA')
    _CACHE[path]=(key,value); return value


def write(path, value, once=False):
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    if once and path.exists():
        require(read(path)==value,f'Existing immutable metadata differs: {path}'); return
    temporary=path.with_suffix(path.suffix+'.tmp')
    temporary.write_text(json.dumps(value,indent=2,ensure_ascii=False,allow_nan=False)+'\n'); temporary.replace(path)


def descriptor(path):
    path=Path(path).resolve(); return dict(path=str(path),sha256=sha(path))
def verify(row):
    require(sha(row['path'])==row['sha256'],f"Changed artifact: {row['path']}"); return Path(row['path'])
def sources(): return {name:sha(ROOT/name) for name in SOURCE_NAMES}
def cells(): return [dict(id=f'gdn-{view}-{seed}',input=view,seed=seed) for seed in SEEDS for view in VIEWS]
def cell_for(frozen, identifier):
    rows=[x for x in frozen['cells'] if x['id']==identifier];require(len(rows)==1,'Unknown frozen GDN cell');return rows[0]


def committed_sources():
    commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(); values=sources()
    for name,digest in values.items():
        content=subprocess.check_output(['git','show',f'{commit}:{name}'],cwd=ROOT)
        require(hashlib.sha256(content).hexdigest()==digest,f'Commit source before execution: {name}')
    return commit,values


def main_gate(path, full=True):
    path=Path(path).resolve(); data=read(path)
    require(data.get('status')=='COMPLETED' and data.get('scope')=='complete_main_package' and data.get('final_main_package') is True,'Completed final main package required')
    require(not data.get('fixture',False) and data.get('artifacts'),'No formal main artifact inventory')
    require(len({x['path'] for x in data['artifacts']})==len(data['artifacts']),'Duplicate main artifact')
    if full:
        for row in data['artifacts']: verify(row)
    return descriptor(path)


def load_freeze(package):
    package=Path(package).resolve();f=read(package/'freeze.json')
    require(f.get('status')=='FROZEN' and f.get('scope')==SCOPE and not f.get('fixture',False),'Not a formal GDN freeze')
    require(f['spec']==SPEC and f['cells']==cells(),'GDN scientific contract changed')
    require(f['package']==str(package) and f['source_sha256']==sources(),'GDN package/source changed')
    verify(f['data_manifest']);verify(f['main_receipt']);main_gate(f['main_receipt']['path'],full=False)
    for row in f['catalogs'].values():verify(row)
    return f


def wrapper_guard(name,device):
    require(name,'Formal compute needs a named two-thread job.py wrapper')
    path=ROOT/'results/redesign20261118/jobs'/name/'receipt.json';j=read(path)
    require(j['status']=='RUNNING' and j['pid']==os.getppid() and j['threads']==2,'Compute must be the live wrapper direct child')
    actual=[sys.executable,*sys.orig_argv[1:]];cmd=j['command']
    require(Path(cmd[0]).resolve()==Path(actual[0]).resolve() and cmd[1:]==actual[1:],'Wrapper command mismatch')
    for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):require(os.environ.get(key)=='2','Numerical thread contract differs')
    visible=os.environ.get('CUDA_VISIBLE_DEVICES','')
    require((device=='cuda' and j['gpu'] in ('0','1','slurm') and visible and ',' not in visible) or
            (device=='cpu' and j['gpu']=='cpu' and visible==''),'Device wrapper contract differs')
    keys=('name','hostname','pid','gpu','threads','command','parent_commit','cuda_visible_devices','slurm_job_id')
    return dict(path=str(path),identity={k:j.get(k) for k in keys})


def job_complete(row):
    j=read(row['path']);require(j['status']=='COMPLETED' and j['exit_code']==0,'Outer GDN job incomplete')
    require(all(j.get(k)==v for k,v in row['identity'].items()),'GDN outer job identity changed');return descriptor(row['path'])


def outputs(folder):
    return {str(p.relative_to(folder)):sha(p) for p in sorted(Path(folder).rglob('*')) if p.is_file() and p.name not in ('receipt.json','receipt.json.tmp')}


def receipt(path,frozen,stage,cell=None,jobs=True):
    path=Path(path);d=read(path)
    require(d.get('status')=='COMPLETED' and d.get('scope')==SCOPE and d.get('stage')==stage and d.get('cell')==cell and not d.get('fixture',False),'Incomplete/foreign GDN stage')
    require(d['freeze_sha256']==sha(Path(frozen['package'])/'freeze.json') and d['source_sha256']==frozen['source_sha256'],'GDN stage contract mismatch')
    require(d.get('output_sha256'),'Missing GDN output inventory')
    for name,digest in d['output_sha256'].items():
        require(not Path(name).is_absolute() and '..' not in Path(name).parts,'Invalid output member');require(sha(path.parent/name)==digest,'GDN output bytes changed')
    for row in d['inputs']:verify(row)
    if jobs:job_complete(d['job'])
    return d


def compute(folder,frozen,stage,cell,job_name,device,inputs,body):
    folder=Path(folder)
    if folder.exists():return receipt(folder/'receipt.json',frozen,stage,cell)
    job=wrapper_guard(job_name,device)
    for row in inputs:verify(row)
    folder.mkdir(parents=True,exist_ok=False);start=time.perf_counter()
    d=dict(status='RUNNING',scope=SCOPE,stage=stage,cell=cell,job=job,inputs=inputs,
           freeze_sha256=sha(Path(frozen['package'])/'freeze.json'),source_sha256=frozen['source_sha256'],started_utc=utc())
    write(folder/'receipt.json',d)
    try:
        d.update(details=body(folder),status='COMPLETED')
    except BaseException as error:
        d.update(status='FAILED',error=repr(error),traceback=traceback.format_exc());raise
    finally:
        d.update(ended_utc=utc(),seconds=time.perf_counter()-start,output_sha256=outputs(folder));write(folder/'receipt.json',d)
    return d


def authenticate(data_dir,manifest,relative):
    path=Path(data_dir)/relative;require(manifest['array_sha256'].get(relative)==sha(path),f'Prepared data hash differs: {relative}');return path
