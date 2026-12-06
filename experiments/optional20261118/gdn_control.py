"""Explicit GDN freeze/submit/barrier/status stages; never alters queue capacity."""
from __future__ import annotations
import argparse
from pathlib import Path
import re
import subprocess
import sys
from experiments.redesign20261118 import campaign
from experiments.redesign20261118.data import load_manifest,COLUMNS_BY_VIEW
from . import gdn_common as c


def freeze(package,data_dir,main_receipt,inference_dir):
    package=Path(package).resolve();data_dir=Path(data_dir).resolve();inference_dir=Path(inference_dir).resolve()
    c.require(not package.exists(),'Use a fresh GDN package; preserve partial or failed attempts')
    commit,source=c.committed_sources();gate=c.main_gate(main_receipt,full=True);main=c.read(gate['path']);main_artifacts={x['path']:x['sha256'] for x in main['artifacts']}
    manifest=load_manifest(data_dir);c.require(manifest['columns_by_view']['B']==COLUMNS_BY_VIEW['B'] and manifest['columns_by_view']['controller']==COLUMNS_BY_VIEW['controller'],'Natural B/controller identities differ')
    checkpoint_freeze=inference_dir/'checkpoint_freeze.json';c.require(main_artifacts.get(str(checkpoint_freeze))==c.sha(checkpoint_freeze),'Main all-checkpoint freeze not authenticated')
    main_frozen=c.read(checkpoint_freeze);c.require(main_frozen['block']=='all' and main_frozen['common']['length']==256 and len(main_frozen['fits'])==30,'Full main L256/30-fit block required')
    catalogs={};references={x['id']:{} for x in c.cells()}
    for choice in c.CHOICES:
        path=inference_dir/f'catalog-{choice}.json';c.require(main_artifacts.get(str(path))==c.sha(path),'Reference catalog absent from final main artifacts');catalogs[choice]=c.descriptor(path)
        selected=[x for x in c.read(path)['candidates'] if x['family']=='main' and x['mask']=='frequency' and x['input'] in c.VIEWS and x['seed'] in c.SEEDS]
        c.require(len(selected)==6,'Exactly six main CATCH reference cells required')
        for row in selected:
            artifacts={}
            for record,split in [('train1','calibration'),('train2','calibration'),('train3','evaluation'),('train4','evaluation'),('test1','evaluation'),('test2','evaluation')]:
                for mode in ('offline','R128','R256'):
                    p=Path(row['prediction_dir'])/f'{record}_{split}_{mode}.npz';c.require(str(p) in main_artifacts,'Missing authenticated CATCH reference product');artifacts[str(p)]=main_artifacts[str(p)]
            references[f"gdn-{row['input']}-{row['seed']}"][choice]=dict(row,artifacts=artifacts)
    value=dict(status='FROZEN',scope=c.SCOPE,spec=c.SPEC,cells=c.cells(),package=str(package),data_dir=str(data_dir),data_manifest=c.descriptor(data_dir/'manifest.json'),
        main_receipt=gate,catalogs=catalogs,references=references,source_commit=commit,source_sha256=source,created_utc=c.utc(),
        attack_features_read=False,attack_labels_read=False,fit_budget_selection='15360 updates inherited from prior verified GDN finite-budget baseline; no new outcome selection')
    package.mkdir(parents=True,exist_ok=False);c.write(package/'freeze.json',value,once=True)
    jobs=[dict(stage=stage,cell=cell['id'],gpu=str(i%2),threads=2) for stage in ('fit','attack') for i,cell in enumerate(c.cells())]
    jobs.append(dict(stage='evaluate',cell=None,gpu='cpu',threads=2))
    c.write(package/'plan.json',dict(freeze_sha256=c.sha(package/'freeze.json'),jobs=jobs,barriers=['all six normal fits and both-choice thresholds before any test input','all six test prediction jobs before labels']),once=True)
    return value


def submit_one(frozen,stage,cell,gpu):
    package=Path(frozen['package']);token=package.name;c.require(re.fullmatch('[A-Za-z0-9_-]+',token),'Safe package basename required')
    name=f'optional-{token}-{stage}'+(f'-{cell}' if cell else '')
    command=[str(c.ROOT/'.venv/bin/python'),'-B','-m','experiments.optional20261118.gdn_run',stage,'--package',str(package),'--job-name',name]
    if cell:command+=['--cell',cell,'--device','cuda']
    ledger=campaign.OUT/'submissions'/f'{name}.json';intent=package/'submissions'/f'{name}.intent.json';path=package/'submissions'/f'{name}.submitted.json'
    binding=dict(name=name,stage=stage,cell=cell,gpu=gpu,threads=2,command=command,freeze_sha256=c.sha(package/'freeze.json'))
    if ledger.exists():
        previous=c.read(ledger);c.require(intent.exists() and path.exists(),'Existing queue submission requires explicit ledger reconciliation')
        c.require(all(c.read(intent).get(k)==v for k,v in binding.items()) and previous['command']==command and str(previous['gpu'])==gpu,'Existing submission identity differs')
        saved=c.read(path);c.require(saved['ledger_sha256']==c.sha(ledger) and saved['intent_sha256']==c.sha(intent),'Submission evidence changed')
        job=campaign.OUT/'jobs'/name/'receipt.json'
        if job.exists():c.require(c.read(job)['status']!='FAILED','Failed job retained; no silent retry')
        return previous
    c.require(not intent.exists() and not path.exists(),'Orphan submission intent; reconcile before any retry')
    c.write(intent,dict(**binding,prepared_utc=c.utc()),once=True)
    result=campaign.submit(name,gpu,command,threads=2)
    c.write(path,dict(ledger=result,ledger_sha256=c.sha(ledger),intent_sha256=c.sha(intent)),once=True);return result


def submit(package,stage):
    f=c.load_freeze(package);c.committed_sources()
    if stage=='attack':
        from .gdn_run import attack_gate
        attack_gate(f)
    if stage=='evaluate':
        from .gdn_run import predictions_barrier
        predictions_barrier(f)
        return [submit_one(f,'evaluate',None,'cpu')]
    c.require(stage in ('fit','attack'),'Unknown submission phase')
    return [submit_one(f,stage,cell['id'],str(i%2)) for i,cell in enumerate(f['cells'])]


def status(package):
    f=c.load_freeze(package);rows=[]
    for stage,folder in [('fit','fits'),('attack','predictions')]:
        for cell in f['cells']:
            path=Path(package)/folder/cell['id']/'receipt.json';value=c.read(path) if path.exists() else {}
            rows.append(dict(stage=stage,cell=cell['id'],native_status=value.get('status','NOT_STARTED'),
                job_status=c.read(value['job']['path'])['status'] if value.get('job') else None))
    p=Path(package)/'evaluation/receipt.json';v=c.read(p) if p.exists() else {};rows.append(dict(stage='evaluate',cell=None,native_status=v.get('status','NOT_STARTED'),job_status=c.read(v['job']['path'])['status'] if v.get('job') else None))
    return dict(scope=c.SCOPE,stages=rows)


def complete(package):
    from .gdn_run import all_fits,predictions_barrier
    f=c.load_freeze(package);fits=all_fits(f);predictions=predictions_barrier(f);p=Path(package)/'evaluation/receipt.json';evaluation=c.receipt(p,f,'evaluate')
    c.require(evaluation['details']['new_fits']==6 and evaluation['details']['expected_events']==52 and evaluation['details']['eligible_events']==13,'GDN final coverage mismatch')
    result=dict(status='COMPLETED',scope=c.SCOPE,new_fits=6,main_receipt=f['main_receipt'],freeze=c.descriptor(Path(package)/'freeze.json'),
                fit_receipts=fits,prediction_receipts=predictions,evaluation_receipt=c.descriptor(p),details=evaluation['details'],no_main_files_changed=True)
    c.write(Path(package)/'package_receipt.json',result,once=True);return result


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('stage',choices=('freeze','fit-submit','freeze-attacks','attack-submit','evaluation-submit','complete','status'))
    p.add_argument('--package',type=Path,required=True);p.add_argument('--data-dir',type=Path);p.add_argument('--main-receipt',type=Path);p.add_argument('--main-inference-dir',type=Path);a=p.parse_args()
    if a.stage=='freeze':
        c.require(a.data_dir and a.main_receipt and a.main_inference_dir,'Freeze requires data, final main receipt and all main inference paths');result=freeze(a.package,a.data_dir,a.main_receipt,a.main_inference_dir)
    elif a.stage.endswith('-submit'):result=submit(a.package,{'fit-submit':'fit','attack-submit':'attack','evaluation-submit':'evaluate'}[a.stage])
    elif a.stage=='freeze-attacks':
        from .gdn_run import freeze_attacks
        result=freeze_attacks(a.package)
    elif a.stage=='complete':result=complete(a.package)
    else:result=status(a.package)
    import json
    print(json.dumps(result,indent=2),flush=True)

if __name__=='__main__':main()
