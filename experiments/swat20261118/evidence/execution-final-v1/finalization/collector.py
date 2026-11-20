"""Collect only explicitly listed execution metadata after the frozen closure."""
import csv
import fcntl
import hashlib
import json
import os
import shutil
import subprocess
from datetime import datetime, timezone
from pathlib import Path

ROOT=Path('/hpc2hdd/home/wchen330/jhspoolers/DataMiningProject-redesign-20261118').resolve()
R=ROOT/'results/swat20261118'
OUT=Path('/tmp/catch-execution-final-v1-originals')

def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

def read(p):return json.loads(Path(p).read_text())

def desc(p):
    p=Path(p).resolve()
    return dict(path=str(p),bytes=p.stat().st_size,sha256=sha(p))

if OUT.exists():raise RuntimeError('Fresh collection directory required')
report=read(R/'execution-complete.json')
assert report['status']=='COMPLETED'
assert sha(ROOT/'experiments/swat20261118/execution.py')==report['execution_source_sha256']
resource=R/'resource-samples.jsonl'
with resource.open('rb') as stream:
    fcntl.flock(stream,fcntl.LOCK_EX|fcntl.LOCK_NB)
    retained=dict(resource_samples=desc(resource),execution_checkpoint=desc(R/'execution-checkpoint.json'),
                  resource_writer_lock_acquired_after_closure=True)
    assert read(R/'execution-checkpoint.json')['identity_sha256']==report['identity_sha256']
    process_text=subprocess.check_output(['ps','-eo','pid,args'],text=True)
    live=[line.strip() for line in process_text.splitlines()
          if ' -m experiments.swat20261118.queue_observe --interval 90' in line
          and 'python' in line and 'catch-execution-collect' not in line]
    assert not live,live
    retained['matching_resource_sampler_processes']=live
    OUT.mkdir()
    entries=[]
    def copy(source,target):
        source=Path(source).resolve();target=OUT/target
        target.parent.mkdir(parents=True,exist_ok=True)
        item=desc(source);shutil.copyfile(source,target)
        assert sha(target)==item['sha256'] and target.stat().st_size==item['bytes']
        entries.append(dict(archive_path=str(target.relative_to(OUT)),source_path=item['path'],
                            sha256=item['sha256'],bytes=item['bytes']))
    for name in ['execution-complete.json','execution-jobs.csv','execution-queue-cpu.txt',
                 'execution-queue-gpu0.txt','execution-queue-gpu1.txt','bridge-evaluation-admission.json',
                 'short-queue-calibrate.jsonl','short-queue-evaluate.jsonl']:
        copy(R/name,name)
    copy(R/'calibration-v1-recorder-retirement/cancelled-before-start.json','cancelled-before-start.json')
    for role,name in [('calibration_package','calibration-package'),('calibration_audit','calibration-audit'),
                      ('bridge_summary','bridge-summary'),('bridge_audit','bridge-audit')]:
        item=report['packages'][role];assert sha(item['path'])==item['sha256']
        copy(item['path'],f'bindings/{name}.json')
    copy(R/'calibration-v2/model_freeze.json','bindings/calibration-model-freeze.json')
    copy(R/'bridge-v2/checkpoint_freeze.json','bindings/bridge-checkpoint-freeze.json')
    for row in csv.DictReader((R/'execution-jobs.csv').open(newline='')):
        for key,target in [('submission','submission.json'),('receipt','receipt.json')]:
            path=row[key+'_path']
            if path:
                assert sha(path)==row[key+'_sha256']
                copy(path,f'jobs/{row["name"]}/{target}')
    (OUT/'retained-remote-files.json').write_text(json.dumps(retained,indent=2,sort_keys=True)+'\n')
    (OUT/'CAPTURE.json').write_text(json.dumps(dict(status='CAPTURED',utc=datetime.now(timezone.utc).isoformat(),
        host=os.uname().nodename,git_commit=subprocess.check_output(['git','-C',str(ROOT),'rev-parse','HEAD'],text=True).strip(),
        source_execution_sha256=sha(ROOT/'experiments/swat20261118/execution.py'),
        scientific_arrays_read=False,models_copied=False),indent=2,sort_keys=True)+'\n')
    (OUT/'MANIFEST.remote.json').write_text(json.dumps(dict(originals=entries),indent=2,sort_keys=True)+'\n')
print(json.dumps(dict(status='CAPTURED',path=str(OUT),originals=len(entries),original_bytes=sum(x['bytes'] for x in entries),retained=retained),indent=2))
