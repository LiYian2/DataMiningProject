from pathlib import Path
import json,datetime,hashlib
root=Path.cwd();p=root/'results/optional20261118/hai-v1';ref=root/'experiments/redesign20261118/evidence/fits'
rows=[]
for f in sorted((p/'fits').glob('*/receipt.json')):
 v=json.loads(f.read_text());k,view,mask,seed=v['identity'].split('-')
 main_view={'donor':'controller','wide':'controller','widecopy':'copy'}.get(view,view)
 r=json.loads((ref/f'main-{main_view}-{mask}-{seed}/fit.json').read_text())
 assert v['chain']==r['order_target_chain_sha256']
 if k!='wide':assert v['initial']==r['initial_state_sha256']
 h=json.loads((f.parent/'history.json').read_text());best=min(h,key=lambda row:row['validation'])
 assert len(h)==40 and v['updates']==8000 and best['update']==v['best_update']
 j=root/'results/redesign20261118/jobs'/('opt-hai-fit-'+v['identity']+'-v1')/'receipt.json'
 job=json.loads(j.read_text());assert job['status']=='COMPLETED' and job['exit_code']==0
 rows.append(dict(cell=v['identity'],input_order_sha256=v['chain'],initial_weights_sha256=v['initial'],best_update=v['best_update'],best_normal_mse=v['best_validation'],normal_validation_checks=len(h),checkpoints=v['checkpoints'],native_receipt=str(f),native_sha256=hashlib.sha256(f.read_bytes()).hexdigest(),job_receipt=str(j),job_sha256=hashlib.sha256(j.read_bytes()).hexdigest()))
assert len(rows)==39
for seed in (2021,3021,4021):
 values=[r['initial_weights_sha256'] for r in rows if r['cell'].startswith('wide-') and r['cell'].endswith(str(seed))]
 assert len(values)==4 and len(set(values))==1
print(json.dumps(dict(status='TRAINING_VERIFIED',checked_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),scope='39 models in five HAI extensions only',paired_order_verified=True,same_width_initializations_verified=True,rows=rows),indent=2))
