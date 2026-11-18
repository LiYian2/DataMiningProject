"""Post-package read-only acceptance; only its own new JSON is written."""
import datetime
import hashlib
import json
import math
import os
from pathlib import Path
import sys
sys.path.insert(0,str(Path.cwd()))
import numpy as np
import torch
from experiments.optional20261118.partner_common import ROOT, read, write, sha, require, load_freeze, wrapper_guard
from experiments.optional20261118 import partner_data as d
from experiments.optional20261118.partner_models import config
from experiments.redesign20261118.model import StudyCATCH, state_digest

P=ROOT/'results/optional20261118/partner-v1'
C=ROOT/'results/optional20261118/partner-v1-control'
R=ROOT/'results/redesign20261118'
job=wrapper_guard('partner-acceptance-v1','cpu')
torch.set_num_threads(2)
require(not (C/'acceptance.json').exists(),'Acceptance already exists; preserve it')
require(sha(P/'package_receipt.json')=='293f5facdf6522995a1f96b3954d02883c8e15e7a928f9b98732f351e7cbecc6','Wrong completed package bytes')
frozen=load_freeze(P/'freeze.json'); package=read(P/'package_receipt.json')
require(package['status']=='COMPLETED' and package['scope']=='complete_optional_partner_package'
        and package['final_optional_package'] is True and package['formal_neural_fits']==30
        and package['total_optimizer_updates']==38400,'Final partner scope/count differs')
require(package['main_receipt']['sha256']=='92ec410c60994cccdc1fd46adff4ad93c7f2818c5f2340165ea6833a1f512523'
        and sha(package['main_receipt']['path'])==package['main_receipt']['sha256'],'Wrong or changed original main identity')
artifacts=package['artifacts']; require(len({r['path'] for r in artifacts})==len(artifacts),'Duplicate artifact path')
for row in artifacts: require(sha(row['path'])==row['sha256'],'Final artifact SHA mismatch: '+row['path'])
expected_names=['partner-freeze-v1','partner-freeze-models-v1','partner-freeze-tests-v1','partner-summary-v1','partner-complete-v1']
expected_names += [f"{cell['id']}-{stage}-v1" for cell in d.cells() for stage in ('fit','calibrate','evaluate')]
require(len(set(expected_names))==95,'Wrong total wrapper identity count')
wrappers=[]
for name in expected_names:
 submission=read(R/'submissions'/f'{name}.json'); path=R/'jobs'/name/'receipt.json'; native=read(path)
 intent=read(C/'intents'/f'{name}.json')
 require(native['name']==name and native['status']=='COMPLETED' and native['exit_code']==0 and native['threads']==2,'Incomplete wrapper: '+name)
 require(native['command']==submission['command']==intent['command'] and str(native['gpu'])==str(submission['gpu'])==str(intent['gpu']),'Wrong wrapper/submission/intent identity: '+name)
 require(math.isfinite(native['seconds']) and native['seconds']>=0,'Missing wrapper duration')
 wrappers.append(dict(name=name,gpu=native['gpu'],seconds=native['seconds'],started_utc=native['started_utc'],ended_utc=native['ended_utc'],
   job_receipt_sha256=sha(path),submission_sha256=sha(R/'submissions'/f'{name}.json'),intent_sha256=sha(C/'intents'/f'{name}.json')))
checkpoint_rows=[]; pair_states={}; data_pairs={}
for cell in d.cells():
 folder=P/'fits'/cell['id']; info=read(folder/'fit.json'); history=read(folder/'history.json'); native=read(folder/'receipt.json')
 require(info['updates']==1280 and info['batch_size']==64 and info['validation_draws']==8 and not info['fixture'],'Wrong fixed budget')
 require([r['update'] for r in history]==list(range(64,1281,64)),'Incomplete trajectory')
 chosen=min(history,key=lambda x:(x['validation_mse'],x['update']))
 require(chosen['update']==info['best_update'] and chosen['validation_mse']==info['best_validation_mse'],'Normal checkpoint selection differs')
 require(native['status']=='COMPLETED' and native['cell']==cell and native['source_sha256']==frozen['source_sha256'],'Wrong native fit identity')
 pair_states.setdefault(cell['replicate'],set()).add((info['initial_state_sha256'],info['order_prefix_sha256']))
 data_pairs.setdefault((cell['replicate'],cell['condition']),set()).add((d.canonical(info['normal_input_array_sha256']),info['scaler_sha256']))
 for choice in ('best','terminal'):
  path=folder/f'{choice}.pt'; payload=torch.load(path,map_location='cpu',weights_only=True)
  update=info['best_update'] if choice=='best' else 1280
  require(payload['optional_scope']=='partner_30' and payload['cell']==cell and payload['update']==update,'Wrong actual checkpoint metadata')
  require(payload['validation_mse']==next(x['validation_mse'] for x in history if x['update']==update),'Checkpoint/validation value differs')
  model=StudyCATCH(config(cell)); model.load_state_dict(payload['model'])
  require(all(bool(torch.isfinite(x).all()) for x in model.state_dict().values()),'Nonfinite checkpoint tensor')
  digest=state_digest(model); require(digest==payload['model_state_sha256'],'Actual tensor digest differs')
  require(sum(p.numel() for p in model.parameters())==1642576,'Parameter count differs')
  require(sha(path)==info['checkpoint_sha256'][choice],'Actual checkpoint bytes differ')
  checkpoint_rows.append(dict(id=cell['id'],choice=choice,update=update,checkpoint_sha256=sha(path),state_sha256=digest))
 require(all(item['gradient'][loss]['finite'] for item in read(folder/'gradient_audit.json') for loss in ('MSE','DCL')),'Nonfinite gradient audit')
 require(all(item['mask']['blocked_attention_max']==0 for item in read(folder/'gradient_audit.json')),'Strict attention leak')
require(all(len(value)==1 for value in pair_states.values()) and len(pair_states)==5,'Initial/order pairing differs')
require(all(len(value)==1 for value in data_pairs.values()) and len(data_pairs)==15,'Normal data/scaler pairing differs')
models=read(P/'model_freeze.json'); tests=read(P/'test_freeze.json'); summary=read(P/'summary/summary_acceptance.json')
require(models['fits']==30 and models['test_generated'] is False and tests['candidates']==60 and tests['neural_thresholds']==180 and tests['test_generated'] is False,'Stage freeze counts differ')
for name,expected in dict(formal_neural_fits=30,independent_replicates=5,metric_rows=2250,benign_rows=675,paired_contrast_rows=1500,normal_history_rows=600,normal_checkpoint_rows=60).items():
 require(summary[name]==expected,'Summary count differs: '+name)
require(summary['independent_sklearn_ap_and_raw_count_replay'] and summary['normal_threshold_replay'],'Independent score acceptance absent')
value=dict(status='COMPLETED',scope='independent_optional_partner_acceptance',observed_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
 job=job,script_sha256=sha(__file__),package_receipt_sha256=sha(P/'package_receipt.json'),main_receipt=package['main_receipt'],
 frozen_source_sha256=frozen['source_sha256'],artifacts_checked=len(artifacts),formal_fits=30,checkpoints_loaded=60,finite_checkpoints=True,
 native_plus_outer_jobs_completed=95,unique_checkpoint_state_digests=len({row['state_sha256'] for row in checkpoint_rows}),checkpoints=checkpoint_rows,wrappers=wrappers,summary=summary,
 gpu_worker_hours=sum(row['seconds'] for row in wrappers if str(row['gpu']) in ('0','1'))/3600,
 cpu_wrapper_hours=sum(row['seconds'] for row in wrappers if row['gpu']=='cpu')/3600,
 runtime_scope='95 completed partner wrappers only, excludes this audit and administrative monitor. Summed worker duration is not exclusive GPU time, physical GPU-active time, CPU compute time or energy.',
 fixture_not_counted=True,no_new_inference_or_training=True,visual_qa='pending separate inspection of actual producer PNGs')
write(C/'acceptance.json',value)
print(json.dumps({k:value[k] for k in ('status','artifacts_checked','formal_fits','checkpoints_loaded','native_plus_outer_jobs_completed','gpu_worker_hours','cpu_wrapper_hours','package_receipt_sha256')}),flush=True)
