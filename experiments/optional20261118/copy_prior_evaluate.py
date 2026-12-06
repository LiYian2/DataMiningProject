"""Immutable stages for the 12 copy-source and 6 prior-permutation follow-up fits.

Numerical training/inference/evaluation comes from the completed redesign.
Only the explicit submit subcommand touches tsp; every other stage is a worker.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import csv
import json
import math
from pathlib import Path
import statistics
import subprocess
import traceback

import numpy as np

from . import copy_prior as cp

HERE,ROOT=cp.HERE,cp.ROOT
BLOCKS=("copy","prior")
CHOICES=cp.CHOICES
read,write,sha,require,check_hashes=cp.read,cp.write,cp.sha,cp.require,cp.check_hashes
OLD=ROOT/'experiments/redesign20261118'
SOURCE_FILES=("copy_prior.py","copy_prior_evaluate.py","copy_prior_checks.py","copy_prior_PROTOCOL.md")
OLD_SOURCES=("model.py","train.py","inference.py","data.py","evaluate.py","predict.py",
             "sampling_diagnostics.py","physical.py","secondary_inference.py","secondary_control.py",
             "campaign.py","job.py","PROTOCOL.md","PHYSICAL_PROTOCOL.md","SECONDARY_INFERENCE.md")


def sources():
    return [*(HERE/x for x in SOURCE_FILES),*(OLD/x for x in OLD_SOURCES)]


def source_freeze():
    paths=sources();relative=[str(x.relative_to(ROOT)) for x in paths]
    subprocess.run(['git','ls-files','--error-unmatch','--',*relative],cwd=ROOT,check=True,stdout=subprocess.DEVNULL)
    require(subprocess.run(['git','diff','--quiet','HEAD','--',*relative],cwd=ROOT).returncode==0,
            'Commit the optional implementation/protocol before freezing an experiment')
    return {str(p):sha(p) for p in paths}


def csv_rows(path):
    with Path(path).open() as stream:return list(csv.DictReader(stream))


def package_members(path,scope):
    from experiments.redesign20261118.secondary_control import package_barrier
    payload=read(path)
    require(payload.get('scope')==scope and payload.get('status')=='COMPLETED',f'Need completed {scope}')
    final_flag='final_main_package' if scope=='complete_main_package' else 'final_enhancement_package'
    require(payload.get(final_flag) is True and not payload.get('fixture_only',False),'Final non-fixture package required')
    gate=package_barrier(path)
    return gate,{str(Path(x['path']).resolve()):x['sha256'] for x in gate['artifacts']}


def member(path,members):
    path=Path(path).resolve()
    require(str(path) in members and sha(path)==members[str(path)],f'Reference is not an authenticated package member: {path}')
    return read(path)


def locate(members,suffix):
    matches=[Path(p) for p in members if p.endswith('/'+suffix)]
    require(len(matches)==1,f'Need one authenticated {suffix}; found {len(matches)}')
    return matches[0]


def reference_rows(catalogs,block,members):
    result={}
    for choice,catalog in catalogs.items():
        for row in catalog['candidates']:
            if block=='copy' and not (row['family']=='main' and row['access']=='ordinary'):
                continue
            variant={'copy':'copy_original'}.get(row['input'],row['input']) if block=='copy' else row['variant']
            if block=='prior' and variant=='shuffled':variant='shuffle19017'
            # Main catalogs intentionally contain checkpoint/prediction identities
            # only; their checkpoint parent is the authenticated fit directory.
            folder=Path(row['checkpoint']).resolve().parent
            require(Path(row.get('fit_dir',folder)).resolve()==folder,'Reference fit/checkpoint path differs')
            identifier=f'{block}-reference-{variant}-{row["mask"]}-{row["seed"]}'
            out=result.setdefault(identifier,dict(id=identifier,block=block,variant=variant,input=row['input'],
                mask=row['mask'],access='ordinary',seed=row['seed'],reused=True,fit_dir=str(folder),choices={}))
            require(out['fit_dir']==str(folder) and choice not in out['choices'],'Reference identity changes across choices')
            # Reference minibatch steps are not consumed. Paired order/state
            # identities come from fit.json, and diagnostics from the bound
            # full history.json. Do not require an unused bulk log to be packaged.
            for name in ('fit.json','status.json','config.json','history.json'):
                path=folder/name
                member(path,members)
            fit=read(folder/'fit.json');history=read(folder/'history.json')
            require(fit['normal_only'] is True and fit['attack_arrays_read'] is False and
                    read(folder/'status.json').get('status')=='COMPLETED','Reference fit is incomplete/non-normal')
            for key,value in dict(seed=row['seed'],length=256,updates=8000,mask=row['mask'],access='ordinary',input=row['input']).items():
                require(fit[key]==value,f'Reference {key} differs')
            prefix='best' if choice=='best' else 'final'
            require(sha(row['checkpoint'])==row['checkpoint_sha256']==fit[prefix+'_checkpoint_sha256'],'Reference checkpoint differs')
            require(str(Path(row['checkpoint']).resolve()) in members,'Reference checkpoint is not packaged')
            update=fit['best_update'] if choice=='best' else 8000
            validation=[x['validation_mse'] for x in history if x['update']==update]
            require(len(validation)==1 and math.isfinite(validation[0]),'Reference normal validation value missing')
            require(row.get('normal_validation_mse',validation[0])==validation[0],'Reference normal validation value differs')
            # Parse manifests only; reading attack prediction values remains behind the later stage barrier.
            prediction_artifacts={}
            for record,split in (*cp.NORMAL_PREDICTIONS,*cp.ATTACK_PREDICTIONS):
                anchor=Path(row['prediction_dir'])/f'{record}_{split}_prediction_manifest.json'
                receipt=member(anchor,members);contract=receipt['contract']
                require(receipt['status']=='COMPLETED' and receipt['label_arrays_read'] is False,'Reference prediction is incomplete')
                for key,value in dict(record=record,split=split,checkpoint_sha256=row['checkpoint_sha256'],draws=8,
                                      seed=row['seed'],length=256,input=row['input'],mask=row['mask'],access='ordinary',
                                      data_manifest_sha256=fit['contract']['data_manifest_sha256']).items():
                    require(contract[key]==value,f'Reference prediction {key} differs')
                require({x['mode'] for x in receipt['artifacts']}=={'offline','R128','R256'} and len(receipt['artifacts'])==3,
                        'Reference prediction modes differ')
                prediction_artifacts[str(anchor.resolve())]=sha(anchor)
                for item in receipt['artifacts']:
                    path=(anchor.parent/item['path']).resolve()
                    require(path.parent==anchor.parent.resolve() and members.get(str(path))==item['sha256'],
                            'Reference prediction artifact is not packaged')
                    prediction_artifacts[str(path)]=item['sha256']
            out['choices'][choice]=dict(checkpoint=row['checkpoint'],checkpoint_sha256=row['checkpoint_sha256'],
                prediction_dir=row['prediction_dir'],normal_validation_mse=validation[0],
                artifacts=prediction_artifacts,native_id=row['id'])
    expected={(v,m,s) for v in ('B','controller','copy_original') for m in cp.MASKS for s in cp.SEEDS} if block=='copy' else \
             {(v,'frequency',s) for v in ('none','physical','generic','shuffle19017') for s in cp.SEEDS}
    require(len(result)==len(expected) and {(r['variant'],r['mask'],r['seed']) for r in result.values()}==expected,
            'Reference matrix is incomplete')
    require(all(set(r['choices'])==set(CHOICES) for r in result.values()),'Reference best/terminal missing')
    return list(result.values())


def freeze(package,data_dir,main_receipt,enhancement_receipt):
    package=Path(package).resolve();data_dir=Path(data_dir).resolve()
    if (package/'source_freeze.json').exists():
        frozen=load(package)
        require(frozen['data_dir']==str(data_dir) and frozen['main_package']['path']==str(Path(main_receipt).resolve()) and
                frozen['enhancement_package']['path']==str(Path(enhancement_receipt).resolve()),'Existing source freeze belongs to another request')
        require((package/'fit_plan.json').exists(),'Source freeze lacks its fit plan; preserve and diagnose')
        return frozen
    require(not package.exists(),'Optional package exists; preserve its freeze')
    source=source_freeze()
    main_gate,main_members=package_members(main_receipt,'complete_main_package')
    enhanced_gate,enhanced_members=package_members(enhancement_receipt,'complete_enhancement_package')
    members={**main_members,**enhanced_members}
    checkpoint=locate(main_members,'inference/all/checkpoint_freeze.json')
    base=member(checkpoint,main_members)
    common=dict(length=256,updates=8000,batch_size=32,draws=8,data_manifest_sha256=sha(data_dir/'manifest.json'))
    require(base['common']==common,'Original normal-selected common settings differ')
    require(str(data_dir/'manifest.json') in members and members[str(data_dir/'manifest.json')]==common['data_manifest_sha256'],
            'Prepared data are not bound by the completed packages')
    bindings={str(Path(main_receipt).resolve()):sha(main_receipt),str(Path(enhancement_receipt).resolve()):sha(enhancement_receipt),
              str(data_dir/'manifest.json'):common['data_manifest_sha256'],str(checkpoint):sha(checkpoint)}
    reference=[]
    for block,prefix in (('copy','inference/all'),('prior','enhancement-v1/prior')):
        catalogs={}
        for choice in CHOICES:
            path=locate(members,f'{prefix}/catalog-{choice}.json');catalogs[choice]=member(path,members);bindings[str(path)]=sha(path)
        reference+=reference_rows(catalogs,block,members)
    for row in reference:
        for name in ('fit.json','status.json','config.json','history.json'):
            path=Path(row['fit_dir'])/name;bindings[str(path)]=sha(path)
        require(read(Path(row['fit_dir'])/'fit.json')['contract']['data_manifest_sha256']==common['data_manifest_sha256'],
                'Reference fit uses another prepared manifest')
        if row['block']=='prior' and row['variant'] in ('physical','shuffle19017'):
            fit=read(Path(row['fit_dir'])/'fit.json')
            require(fit['prior']['strength']==cp.PRIOR_STRENGTH,'Original physical/shuffled strength differs')
    rows=cp.new_candidates()
    for row in rows:
        ref=next(x for x in reference if x['block']=='copy' and x['variant']==('copy_original' if row['block']=='copy' else 'B')
                 and x['mask']==row['mask'] and x['seed']==row['seed'])
        row.update(fit_dir=str(package/'fits'/row['id']),reference_fit=ref['fit_dir'],
                   reference_fit_sha256=sha(Path(ref['fit_dir'])/'fit.json'))
    # This audits only original normal fit/validation values; no source is replaced based on outcomes.
    audit=cp.normal_audit(data_dir)
    package.mkdir(parents=True)
    write(package/'normal_input_audit.json',audit,once=True)
    bindings[str(package/'normal_input_audit.json')]=sha(package/'normal_input_audit.json')
    result=dict(status='FROZEN',schema=cp.SCHEMA,package_dir=str(package),data_dir=str(data_dir),common=common,
        source_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=cp.ROOT,text=True).strip(),
        specification=cp.specification(),source_sha256=source,binding_sha256=bindings,
        main_package=dict(path=main_gate['path'],sha256=main_gate['sha256']),
        enhancement_package=dict(path=enhanced_gate['path'],sha256=enhanced_gate['sha256']),
        new_candidates=rows,references=reference,reference_member_sha256=members,
        new_fit_count=18,reused_reference_identities=30,
        historical_results_already_observed=True,selection_uses_new_attack_results=False,
        attack_inference_authorized=False)
    write(package/'source_freeze.json',result,once=True)
    plan=[]
    for i,row in enumerate(rows):
        plan.append(dict(candidate=row['id'],gpu=str(i%2),job_name=job_name('fit',row['id']),
                         command=worker_command(package,'fit',row['id'])))
    write(package/'fit_plan.json',dict(jobs=plan,submissions_made=False),once=True)
    return result


def load(package):
    package=Path(package).resolve();frozen=cp.checked_freeze(package/'source_freeze.json')
    require(frozen['package_dir']==str(package),'Optional package path differs')
    require(set(frozen['source_sha256'])=={str(p) for p in sources()},'Optional source set is incomplete')
    for key,scope in (('main_package','complete_main_package'),('enhancement_package','complete_enhancement_package')):
        receipt=read(frozen[key]['path'])
        require(sha(frozen[key]['path'])==frozen[key]['sha256'] and receipt.get('status')=='COMPLETED' and receipt.get('scope')==scope,
                'Completed reference package identity differs')
    return frozen


def job_name(stage,identifier=None,choice=None,block=None):
    values=['opt-copyprior',stage]
    values += [x for x in (block,identifier,choice) if x]
    return '-'.join(values)+'-v2'


def worker_command(package,stage,identifier=None,choice=None,block=None):
    python=str(ROOT/'.venv/bin/python')
    if stage=='fit':
        require(identifier is not None,'Fit needs a candidate')
        return [python,'-B','-m','experiments.optional20261118.copy_prior','train','--freeze',str(Path(package)/'source_freeze.json'),
                '--candidate',identifier,'--device','cuda:0']
    command=[python,'-B','-m','experiments.optional20261118.copy_prior_evaluate',stage,'--package-dir',str(package)]
    if identifier:command+=['--candidate',identifier]
    if choice:command+=['--choice',choice]
    if block:command+=['--block',block]
    if stage in ('normal','attack'):command+=['--device','cuda:0']
    return command


def job_completed(package,stage,identifier=None,choice=None,block=None):
    name=job_name(stage,identifier,choice,block)
    path=ROOT/'results/redesign20261118/jobs'/name/'receipt.json'
    receipt=read(path)
    require(receipt.get('name')==name and receipt.get('status')=='COMPLETED' and receipt.get('exit_code')==0 and receipt.get('threads')==2,
            f'Outer job incomplete: {name}')
    require(receipt['command']==worker_command(package,stage,identifier,choice,block),'Outer job belongs to another payload')
    return {str(path):sha(path)}


def validate_fit(row,common,freeze_path):
    folder=Path(row['fit_dir']);fit=read(folder/'fit.json');status=read(folder/'status.json');history=read(folder/'history.json')
    require(status.get('status')=='COMPLETED' and status.get('fit_sha256')==sha(folder/'fit.json'),'Optional fit/postprocessing incomplete')
    require(fit['normal_only'] is True and fit['attack_arrays_read'] is False,'Optional fit used attack arrays')
    for key,value in dict(input=row['input'],mask=row['mask'],access='ordinary',seed=row['seed'],length=common['length'],updates=common['updates']).items():
        require(fit[key]==value,f'Optional fit {key} differs')
    contract=fit['contract']
    require(contract['data_manifest_sha256']==common['data_manifest_sha256'] and contract['batch_size']==32 and
            contract['validation_every']==200 and contract['validation_draws']==8,'Optional fit normal contract differs')
    config=read(folder/'config.json')
    columns=cp.copy_columns(row['variant']) if row['block']=='copy' else list(cp.data.BASE_COLUMNS)
    require(config['columns']==columns and config['canonical_pairing']==[[name,i] for i,name in enumerate(columns)],
            'Optional input columns/canonical slots differ')
    require(config['validation_window_sha256']==read(Path(row['reference_fit'])/'config.json')['validation_window_sha256'],
            'Paired normal validation windows differ')
    # Hash paths are relative to the original prepared root in the trainer contract.
    prepared=read(freeze_path)['data_dir']
    expected_inputs={str(Path(path).relative_to(prepared)):value for path,value in cp.data_guards(prepared,cp.NORMAL_RECORDS).items()}
    require(contract['normal_input_sha256']==expected_inputs,'Optional fitted inputs differ from authenticated B/timestamps')
    require([x['update'] for x in history]==list(range(200,8001,200)) and
            all(math.isfinite(x['validation_mse']) for x in history),'Full normal validation history required')
    best=min(history,key=lambda x:(x['validation_mse'],x['update']))
    require(fit['best_update']==best['update'] and fit['best_validation_mse']==best['validation_mse'],'Best is not earliest normal minimum')
    require(fit['optional']==read(folder/'optional.json') and fit['optional']['candidate']==next(x for x in cp.new_candidates() if x['id']==row['id']),
            'Optional scientific specification differs')
    require(fit['optional']['freeze_sha256']==sha(freeze_path) and fit['optional']['design']==cp.specification() and
            fit['optional']['reference_fit_sha256']==row['reference_fit_sha256'],'Optional source/design freeze differs')
    require(fit['contract']['source_sha256']['optional_copy_prior.py']==sha(HERE/'copy_prior.py') and
            fit['contract']['source_sha256']['optional_specification']==cp.digest(fit['optional']),'Optional fitted source differs')
    for name in ('model.py','train.py','inference.py','data.py'):
        require(contract['source_sha256'][name]==sha(OLD/name),'Frozen training source differs')
    reference=read(Path(row['reference_fit'])/'fit.json')
    for key in ('initial_state_sha256','order_target_chain_sha256','samples','updates','parameters'):
        require(fit[key]==reference[key],f'Paired fit differs: {key}')
    products={str(folder/name):sha(folder/name) for name in ('fit.json','status.json','history.json','config.json','steps.jsonl','optional.json')}
    choices={}
    for choice,prefix,update in (('best','best',best['update']),('terminal','final',8000)):
        path=folder/fit[prefix+'_checkpoint']
        require(path.name==f'checkpoint_{update:06d}.pt' and sha(path)==fit[prefix+'_checkpoint_sha256'],'Checkpoint identity differs')
        products[str(path)]=sha(path)
        choices[choice]=dict(checkpoint=str(path),checkpoint_sha256=sha(path),update=update,
                            normal_validation_mse=next(x['validation_mse'] for x in history if x['update']==update))
    if row['block']=='prior':
        require(fit['validation_density']==read(folder/'density.json'),'Normal density postprocessing is incomplete')
        products[str(folder/'density.json')]=sha(folder/'density.json')
    return fit,choices,products


def freeze_checkpoints(package):
    package=Path(package).resolve();frozen=load(package)
    target=package/'checkpoint_freeze.json'
    if target.exists():
        _,saved=checkpoints(package);require((package/'prediction_plan.json').exists(),'Checkpoint freeze lacks its prediction plan')
        return saved
    products={};catalogs={(b,c):[] for b in BLOCKS for c in CHOICES};rows=[]
    for row in frozen['new_candidates']:
        products.update(job_completed(package,'fit',row['id']))
        fit,choices,hashes=validate_fit(row,frozen['common'],package/'source_freeze.json');products.update(hashes)
        rows.append(dict(**row,checkpoints=choices))
        for choice,selected in choices.items():
            catalogs[row['block'],choice].append(dict(id=row['id'],variant=row['variant'],family='optional_'+row['block'],
                input=row['input'],mask=row['mask'],access='ordinary',seed=row['seed'],checkpoint_choice=choice,
                **selected,fit_dir=row['fit_dir'],reused=False,block=row['block'],
                prediction_dir=str(package/'predictions'/row['id']/selected['checkpoint_sha256'][:16])))
    for row in frozen['references']:
        for choice,selected in row['choices'].items():
            catalogs[row['block'],choice].append(dict(id=row['id'],variant=row['variant'],family='optional_'+row['block'],
                input=row['input'],mask=row['mask'],access='ordinary',seed=row['seed'],checkpoint_choice=choice,
                fit_dir=row['fit_dir'],reused=True,block=row['block'],**{k:v for k,v in selected.items() if k not in ('artifacts','native_id')}))
    catalog_hashes={}
    for (block,choice),entries in catalogs.items():
        require(len(entries)==(30 if block=='copy' else 18),'Optional catalog is incomplete')
        path=package/block/f'catalog-{choice}.json'
        write(path,dict(length=256,checkpoint_choice=choice,block=block,candidates=entries),once=True);catalog_hashes[str(path)]=sha(path)
    result=dict(status='FROZEN',source_freeze_sha256=sha(package/'source_freeze.json'),artifacts=products,
        catalog_sha256=catalog_hashes,new_fits=rows,eligible_checkpoint_sha256=sorted({x['checkpoint_sha256'] for values in catalogs.values() for x in values}),
        choices=list(CHOICES),new_fit_count=18,attack_inference_authorized=False)
    write(target,result,once=True)
    plan=[]
    for i,row in enumerate(unique_new(package)):
        for stage in ('normal','attack'):
            plan.append(dict(stage=stage,candidate=row['id'],choice=row['checkpoint_choice'],gpu=str(i%2),
                job_name=job_name(stage,row['id'],row['checkpoint_choice']),
                command=worker_command(package,stage,row['id'],row['checkpoint_choice']),
                prerequisite='checkpoint_freeze.json' if stage=='normal' else 'attack_freeze.json'))
    write(package/'prediction_plan.json',dict(jobs=plan,submissions_made=False),once=True)
    return result


def checkpoints(package):
    frozen=load(package);receipt=read(Path(package)/'checkpoint_freeze.json')
    require(receipt.get('status')=='FROZEN' and receipt['source_freeze_sha256']==sha(Path(package)/'source_freeze.json'),
            'Checkpoint freeze differs')
    check_hashes(receipt['artifacts']);check_hashes(receipt['catalog_sha256'])
    return frozen,receipt


def catalogs(package):
    return {(b,c):read(Path(package)/b/f'catalog-{c}.json') for b in BLOCKS for c in CHOICES}


def unique_new(package):
    found={}
    for values in catalogs(package).values():
        for row in values['candidates']:
            if not row['reused']:found.setdefault((row['id'],row['checkpoint_sha256']),row)
    return list(found.values())


def chosen(package,identifier,choice):
    matches=[row for (block,c),values in catalogs(package).items() if c==choice for row in values['candidates'] if row['id']==identifier]
    require(len(matches)==1 and not matches[0]['reused'],'A unique new optional candidate is required')
    row=matches[0]
    # Equal best/terminal bytes use one canonical worker, never a duplicate GPU inference.
    return next(x for x in unique_new(package) if (x['id'],x['checkpoint_sha256'])==(row['id'],row['checkpoint_sha256']))


def worker_folder(package,row,stage):
    return Path(package)/stage/row['id']/row['checkpoint_sha256'][:16]


def predict_record(frozen,row,record,split,barrier,device):
    import torch
    from experiments.redesign20261118.inference import load_model
    from experiments.redesign20261118.predict import predict_schedules
    from experiments.redesign20261118.evaluate import offline_schedule,report_schedule
    torch.set_num_threads(2);torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
    root=Path(frozen['data_dir']);out=Path(row['prediction_dir'])
    require((record,split) in (*cp.NORMAL_PREDICTIONS,*cp.ATTACK_PREDICTIONS),'Unexpected optional prediction split')
    inputs=cp.data_guards(root,(record,))
    require(sha(row['checkpoint'])==row['checkpoint_sha256'],'Prediction checkpoint changed')
    model,payload=load_model(row['checkpoint'],device)
    require(payload['contract']['data_manifest_sha256']==frozen['common']['data_manifest_sha256'] and
            payload['seed']==row['seed'] and model.config.seq_len==256 and model.config.mask_mode==row['mask'] and
            model.config.access=='ordinary' and model.config.n_vars==(32 if row['block']=='copy' else 29),
            'Prediction checkpoint scientific contract differs')
    source={name:sha(OLD/name) for name in ('model.py','inference.py','data.py','train.py')}
    require(all(payload['contract']['source_sha256'][k]==v for k,v in source.items()),'Fitted main source differs')
    require(payload['contract']['source_sha256']['optional_copy_prior.py']==sha(HERE/'copy_prior.py'),'Fitted optional source differs')
    declaration=read(Path(row['fit_dir'])/'optional.json')
    require(payload['contract']['source_sha256']['optional_specification']==cp.digest(declaration),'Fitted optional transform differs')
    base=cp.data.load_view(root,record,'B');array=cp.transform_copy(base,row['variant']) if row['block']=='copy' else base
    timestamps=np.load(root/record/'timestamps.npy',mmap_mode='r',allow_pickle=False)
    require(array.shape==(len(timestamps),model.config.n_vars),'Prediction input shape differs')
    manifest=cp.data.load_manifest(root);segments=cp.data.split_segments(manifest,record,split)
    schedules={'offline':offline_schedule(segments,256),'R128':report_schedule(segments,256,128),'R256':report_schedule(segments,256,256)}
    contract=dict(record=record,split=split,checkpoint_sha256=row['checkpoint_sha256'],seed=row['seed'],input=row['input'],
        mask=row['mask'],access='ordinary',length=256,draws=8,modes=list(schedules),
        input_sha256=inputs,data_manifest_sha256=frozen['common']['data_manifest_sha256'],
        source_freeze_sha256=sha(Path(frozen['package_dir'])/'source_freeze.json'),barrier_sha256=sha(barrier),
        optional_id=row['id'],variant=row['variant'],optional_specification_sha256=cp.digest(declaration),
        input_transform='exact fit-standardized B29 plus the three predeclared source copies' if row['block']=='copy' else 'unchanged B29',
        columns=cp.copy_columns(row['variant']) if row['block']=='copy' else list(cp.data.BASE_COLUMNS),
        underlying_input_view='B',source_sha256=frozen['source_sha256'])
    anchor=out/f'{record}_{split}_prediction_manifest.json'
    if anchor.exists():
        previous=read(anchor)
        require(previous.get('status')=='COMPLETED' and previous.get('contract')==contract,'Existing prediction differs/incomplete; preserve and diagnose')
        check_hashes({str(out/x['path']):x['sha256'] for x in previous['artifacts']});return previous
    out.mkdir(parents=True,exist_ok=True);write(anchor,dict(status='RUNNING',contract=contract))
    try:
        values,diagnostics=predict_schedules(model,array,timestamps,record,schedules,row['seed'],draws=8,batch_size=32,window_batch_size=32)
        products=[]
        for mode,arrays in values.items():
            path=out/f'{record}_{split}_{mode}.npz';tmp=path.with_suffix('.npz.tmp')
            with tmp.open('wb') as stream:np.savez(stream,**arrays)
            tmp.replace(path)
            products.append(dict(path=path.name,mode=mode,record=record,split=split,sha256=sha(path),points=len(arrays['row_index'])))
        return write(anchor,dict(status='COMPLETED',contract=contract,artifacts=products,diagnostics=diagnostics,label_arrays_read=False))
    except BaseException:
        write(anchor,dict(status='FAILED',contract=contract,traceback=traceback.format_exc()));raise


def prediction_products(frozen,row,pairs,barrier):
    products={};folder=Path(row['prediction_dir'])
    for record,split in pairs:
        anchor=folder/f'{record}_{split}_prediction_manifest.json';receipt=read(anchor);contract=receipt['contract']
        require(receipt.get('status')=='COMPLETED' and receipt.get('label_arrays_read') is False,'Optional prediction incomplete')
        expected=dict(record=record,split=split,checkpoint_sha256=row['checkpoint_sha256'],seed=row['seed'],input=row['input'],mask=row['mask'],
            access='ordinary',length=256,draws=8,data_manifest_sha256=frozen['common']['data_manifest_sha256'],optional_id=row['id'],variant=row['variant'],
            source_freeze_sha256=sha(Path(frozen['package_dir'])/'source_freeze.json'),barrier_sha256=sha(barrier),
            optional_specification_sha256=cp.digest(read(Path(row['fit_dir'])/'optional.json')),
            source_sha256=frozen['source_sha256'],underlying_input_view='B',
            columns=cp.copy_columns(row['variant']) if row['block']=='copy' else list(cp.data.BASE_COLUMNS))
        require(all(contract.get(k)==v for k,v in expected.items()),'Optional prediction identity/barrier differs')
        require(contract['input_sha256']==cp.data_guards(frozen['data_dir'],(record,)),'Optional prediction input bytes differ')
        require(receipt['diagnostics']['R_equals_L_replay']['exact_on_common_support'] is True,'Optional R=L replay failed')
        require(len(receipt['artifacts'])==3 and {x['mode'] for x in receipt['artifacts']}=={'offline','R128','R256'},'Optional modes missing')
        products[str(anchor)]=sha(anchor)
        for item in receipt['artifacts']:
            path=folder/f'{record}_{split}_{item["mode"]}.npz'
            require(item['path']==path.name,'Unexpected prediction artifact path')
            products[str(path)]=item['sha256']
    check_hashes(products);return products


def reference_products(frozen,stage):
    records={r for r,_ in (cp.NORMAL_PREDICTIONS if stage=='normal' else cp.ATTACK_PREDICTIONS)}
    result={}
    for row in frozen['references']:
        for selected in row['choices'].values():
            for path,value in selected['artifacts'].items():
                if any(Path(path).name.startswith(r+'_') for r in records):result[path]=value
    check_hashes(result);return result


def worker_receipt(package,frozen,row,stage,*,check_job=True):
    folder=worker_folder(package,row,stage);receipt=read(folder/'receipt.json')
    require(receipt.get('status')=='COMPLETED' and receipt['checkpoint_sha256']==row['checkpoint_sha256'] and
            receipt['checkpoint_freeze_sha256']==sha(Path(package)/'checkpoint_freeze.json'),'Optional worker incomplete/different')
    barrier=Path(package)/('checkpoint_freeze.json' if stage=='normal' else 'attack_freeze.json')
    expected=prediction_products(frozen,row,cp.NORMAL_PREDICTIONS if stage=='normal' else cp.ATTACK_PREDICTIONS,barrier)
    if stage=='normal':
        require(receipt.get('normal_only') is True and receipt.get('attack_arrays_read') is False,'Normal worker consumed attacks')
        if row['block']=='prior':
            graph=read(folder/'graph.json');require(graph['normal_only'] is True and graph['checkpoint_sha256']==row['checkpoint_sha256'],'Graph identity differs')
            expected[str(folder/'graph.json')]=sha(folder/'graph.json')
    else:require(receipt.get('label_arrays_read') is False and receipt['attack_freeze_sha256']==sha(barrier),'Attack worker barrier differs')
    require(receipt['artifacts']==expected,'Worker artifact set differs')
    result={str(folder/'receipt.json'):sha(folder/'receipt.json'),**expected}
    if check_job:result.update(job_completed(package,stage,row['id'],row['checkpoint_choice']))
    return result


def normal(package,identifier,choice,device):
    package=Path(package).resolve();frozen,_=checkpoints(package);row=chosen(package,identifier,choice)
    folder=worker_folder(package,row,'normal')
    if (folder/'receipt.json').exists():
        worker_receipt(package,frozen,row,'normal',check_job=False);return read(folder/'receipt.json')
    require(not folder.exists(),'Incomplete normal worker exists; preserve and diagnose')
    folder.mkdir(parents=True);write(folder/'status.json',dict(status='RUNNING'))
    try:
        for record,split in cp.NORMAL_PREDICTIONS:predict_record(frozen,row,record,split,package/'checkpoint_freeze.json',device)
        products=prediction_products(frozen,row,cp.NORMAL_PREDICTIONS,package/'checkpoint_freeze.json')
        if row['block']=='prior':
            from experiments.redesign20261118.secondary_inference import normal_graph
            graph=normal_graph(frozen,row,device)
            fit=read(Path(row['fit_dir'])/'fit.json')
            if row['checkpoint_sha256']==fit['best_checkpoint_sha256']:
                require(abs(graph['expected_offdiagonal_density']-fit['validation_density']['expected_offdiagonal_density'])<=1e-8,
                        'Selected normal graph density differs from the fit receipt')
            write(folder/'graph.json',graph,once=True)
            products[str(folder/'graph.json')]=sha(folder/'graph.json')
        result=dict(status='COMPLETED',normal_only=True,attack_arrays_read=False,checkpoint_sha256=row['checkpoint_sha256'],
                    checkpoint_freeze_sha256=sha(package/'checkpoint_freeze.json'),artifacts=products)
        write(folder/'receipt.json',result,once=True);write(folder/'status.json',dict(status='COMPLETED'));return result
    except BaseException:
        write(folder/'status.json',dict(status='FAILED',traceback=traceback.format_exc()));raise


def all_normal(package,frozen):
    products=reference_products(frozen,'normal')
    for row in unique_new(package):products.update(worker_receipt(package,frozen,row,'normal'))
    return products


def calibrate(package):
    from experiments.redesign20261118.evaluate import calibrate_catalog
    package=Path(package).resolve();frozen,_=checkpoints(package)
    if (package/'calibration_receipt.json').exists():
        saved=read(package/'calibration_receipt.json')
        require(saved.get('status')=='COMPLETED' and saved.get('normal_only') is True and saved.get('attack_arrays_read') is False and
                saved['checkpoint_freeze_sha256']==sha(package/'checkpoint_freeze.json'),'Existing calibration differs')
        check_hashes(saved['input_sha256']);check_hashes(saved['artifacts']);return saved
    products=all_normal(package,frozen);outputs={}
    for block in BLOCKS:
        for choice in CHOICES:
            path=package/block/f'calibration-{choice}.json';require(not path.exists(),'Partial calibration exists; preserve and diagnose')
            calibrate_catalog(frozen['data_dir'],package/block/f'catalog-{choice}.json',path)
            require(read(path)['primary']['primary_quantile']==.95,'Report support unexpectedly changed')
            outputs[str(path)]=sha(path)
    return write(package/'calibration_receipt.json',dict(status='COMPLETED',normal_only=True,attack_arrays_read=False,
        checkpoint_freeze_sha256=sha(package/'checkpoint_freeze.json'),input_sha256=products,artifacts=outputs),once=True)


def freeze_attacks(package):
    package=Path(package).resolve();frozen,check=checkpoints(package)
    if (package/'attack_freeze.json').exists():return attack_barrier(package,frozen)
    calibration=read(package/'calibration_receipt.json');require(calibration['status']=='COMPLETED' and calibration['normal_only'] is True and
        calibration['attack_arrays_read'] is False and calibration['checkpoint_freeze_sha256']==sha(package/'checkpoint_freeze.json'),'Calibration is not complete')
    check_hashes(calibration['input_sha256']);check_hashes(calibration['artifacts'])
    jobs=job_completed(package,'calibrate');jobs.update(job_completed(package,'freeze-checkpoints'))
    result=dict(status='FROZEN',allow_attack_inference=True,checkpoint_freeze_sha256=sha(package/'checkpoint_freeze.json'),
        source_freeze_sha256=sha(package/'source_freeze.json'),data_manifest_sha256=frozen['common']['data_manifest_sha256'],
        calibration_receipt_sha256=sha(package/'calibration_receipt.json'),catalog_sha256=check['catalog_sha256'],
        calibration_sha256=calibration['artifacts'],eligible_checkpoint_sha256=check['eligible_checkpoint_sha256'],prerequisite_job_sha256=jobs,
        new_fit_count=18,all_new_normal_predictions_complete=True)
    for block in BLOCKS:
        for choice in CHOICES:
            write(package/block/f'evaluation-freeze-{choice}.json',dict(allow_attack_evaluation=True,
                data_manifest_sha256=frozen['common']['data_manifest_sha256'],catalog_sha256=sha(package/block/f'catalog-{choice}.json'),
                calibration_sha256=sha(package/block/f'calibration-{choice}.json')),once=True)
    return write(package/'attack_freeze.json',result,once=True)


def attack_barrier(package,frozen):
    barrier=read(Path(package)/'attack_freeze.json')
    require(barrier.get('status')=='FROZEN' and barrier.get('allow_attack_inference') is True and
            barrier['new_fit_count']==18 and barrier['all_new_normal_predictions_complete'] is True,'No complete optional attack barrier')
    require(barrier['source_freeze_sha256']==sha(Path(package)/'source_freeze.json') and
            barrier['checkpoint_freeze_sha256']==sha(Path(package)/'checkpoint_freeze.json') and
            barrier['calibration_receipt_sha256']==sha(Path(package)/'calibration_receipt.json') and
            barrier['data_manifest_sha256']==frozen['common']['data_manifest_sha256'],'Attack barrier identity differs')
    check_hashes(barrier['catalog_sha256']);check_hashes(barrier['calibration_sha256']);check_hashes(barrier['prerequisite_job_sha256'])
    job_completed(package,'freeze-attacks')
    return barrier


def attack(package,identifier,choice,device):
    package=Path(package).resolve();frozen,_=checkpoints(package);attack_barrier(package,frozen)
    row=chosen(package,identifier,choice);worker_receipt(package,frozen,row,'normal')
    folder=worker_folder(package,row,'attack')
    if (folder/'receipt.json').exists():
        worker_receipt(package,frozen,row,'attack',check_job=False);return read(folder/'receipt.json')
    require(not folder.exists(),'Incomplete attack worker exists; preserve and diagnose')
    folder.mkdir(parents=True);write(folder/'status.json',dict(status='RUNNING'))
    try:
        for record,split in cp.ATTACK_PREDICTIONS:predict_record(frozen,row,record,split,package/'attack_freeze.json',device)
        products=prediction_products(frozen,row,cp.ATTACK_PREDICTIONS,package/'attack_freeze.json')
        result=dict(status='COMPLETED',label_arrays_read=False,checkpoint_sha256=row['checkpoint_sha256'],
                    checkpoint_freeze_sha256=sha(package/'checkpoint_freeze.json'),attack_freeze_sha256=sha(package/'attack_freeze.json'),artifacts=products)
        write(folder/'receipt.json',result,once=True);write(folder/'status.json',dict(status='COMPLETED'));return result
    except BaseException:
        write(folder/'status.json',dict(status='FAILED',traceback=traceback.format_exc()));raise


def all_attack(package,frozen):
    products=reference_products(frozen,'attack')
    for row in unique_new(package):products.update(worker_receipt(package,frozen,row,'attack'))
    return products


def evaluate(package,block,choice):
    from experiments.redesign20261118.evaluate import evaluate_catalog
    package=Path(package).resolve();require(block in BLOCKS and choice in CHOICES,'Unknown evaluation branch')
    frozen,_=checkpoints(package);attack_barrier(package,frozen)
    products=all_attack(package,frozen) # Both blocks and both choices before any new label parsing.
    products.update(cp.data_guards(frozen['data_dir'],('train3','train4','test1','test2'),labels=True))
    folder=package/block/f'evaluation-{choice}';anchor=package/block/f'evaluation-receipt-{choice}.json'
    if anchor.exists():
        previous=read(anchor)
        require(previous.get('status')=='COMPLETED' and previous['block']==block and previous['checkpoint_choice']==choice and
                previous['attack_freeze_sha256']==sha(package/'attack_freeze.json') and previous['input_sha256']==products,
                'Existing evaluation receipt differs')
        check_hashes(previous['artifacts']);return previous
    require(not folder.exists(),'Incomplete evaluation output exists; preserve it')
    evaluate_catalog(frozen['data_dir'],package/block/f'catalog-{choice}.json',package/block/f'calibration-{choice}.json',
                     package/block/f'evaluation-freeze-{choice}.json',folder)
    receipt=read(folder/'evaluation_receipt.json')
    require(receipt['expected_events']==52 and receipt['expected_eligible_events']==13,'Event population changed')
    outputs={str(folder/f'{name}.csv'):value for name,value in receipt['table_sha256'].items()}
    outputs[str(folder/'evaluation_receipt.json')]=sha(folder/'evaluation_receipt.json');check_hashes(outputs)
    return write(anchor,dict(status='COMPLETED',block=block,checkpoint_choice=choice,
        attack_freeze_sha256=sha(package/'attack_freeze.json'),all_new_predictions_precede_label_load=True,
        input_sha256=products,artifacts=outputs),once=True)


def paired_statistics(rows,keys):
    groups=defaultdict(list)
    for row in rows:groups[tuple(row[k] for k in keys)].append(row)
    result=[]
    for key,group in groups.items():
        require(len(group)==3 and {int(x['seed']) for x in group}==set(cp.SEEDS),'Need three paired seeds per statistic')
        values=[float(x['value']) for x in group];require(all(math.isfinite(v) for v in values),'Nonfinite paired difference')
        result.append(dict(zip(keys,key),mean=statistics.mean(values),sample_sd=statistics.stdev(values),
            positive=sum(v>0 for v in values),zero=sum(v==0 for v in values),negative=sum(v<0 for v in values)))
    return result


def point_contrasts(points):
    """Keep permutation repeats nested within training seed, never claim n=9 seeds."""
    index={}
    for row in points:
        key=(row['block'],row['checkpoint_choice'],row['variant'],row['mask'],int(row['seed']),row['record'])
        require(key not in index,'Duplicate optional point identity');index[key]=row
    result=[]
    for choice in CHOICES:
        for seed in cp.SEEDS:
            for record in ('test1','test2'):
                def ap(block,variant,mask='frequency'):
                    return float(index[block,choice,variant,mask,seed,record]['ap'])
                for variant in ('copy_original',*cp.NEW_COPY_SETS):
                    deltas={}
                    for mask in cp.MASKS:
                        deltas[mask]=ap('copy','controller',mask)-ap('copy',variant,mask)
                        values={'controller_minus_copy':deltas[mask],
                            'copy_minus_B':ap('copy',variant,mask)-ap('copy','B',mask),
                            'copy_minus_original_copy':ap('copy',variant,mask)-ap('copy','copy_original',mask)}
                        for metric,value in values.items():result.append(dict(block='copy',checkpoint_choice=choice,seed=seed,record=record,
                            variant=variant,mask=mask,metric=metric,value=value))
                    interaction=deltas['frequency']-deltas['shared']
                    original=(ap('copy','controller','frequency')-ap('copy','copy_original','frequency'))-(ap('copy','controller','shared')-ap('copy','copy_original','shared'))
                    for metric,value in (('mask_interaction',interaction),('interaction_minus_original',interaction-original)):
                        result.append(dict(block='copy',checkpoint_choice=choice,seed=seed,record=record,variant=variant,mask='both',metric=metric,value=value))
                for variant in ('none','generic','shuffle19017','shuffle19018','shuffle19019'):
                    result.append(dict(block='prior',checkpoint_choice=choice,seed=seed,record=record,variant=variant,mask='frequency',
                        metric='physical_minus_comparator',value=ap('prior','physical')-ap('prior',variant)))
                mean_shuffle=statistics.mean(ap('prior',f'shuffle{s}') for s in (19017,19018,19019))
                result.append(dict(block='prior',checkpoint_choice=choice,seed=seed,record=record,variant='mean_three_fixed_shuffles',mask='frequency',
                    metric='physical_minus_comparator',value=ap('prior','physical')-mean_shuffle))
    grouped=defaultdict(list)
    for row in result:
        grouped[tuple(row[k] for k in ('block','checkpoint_choice','seed','variant','mask','metric'))].append(row)
    for key,group in grouped.items():
        require(len(group)==2 and {x['record'] for x in group}=={'test1','test2'},'Both records are required')
        result.append(dict(zip(('block','checkpoint_choice','seed','variant','mask','metric'),key),record='equal_record_mean',
                           value=statistics.mean(float(x['value']) for x in group)))
    return result


def metric_contrasts(rows,group_keys,metrics):
    """Paired within-seed contrasts; preserve records and each operating point."""
    groups=defaultdict(dict)
    for row in rows:
        key=tuple(row[k] for k in ('block','checkpoint_choice','seed',*group_keys))
        cell=(row['variant'],row['mask'])
        require(cell not in groups[key],'Duplicate paired metric cell');groups[key][cell]=row
    result=[]
    for key,cells in groups.items():
        identity=dict(zip(('block','checkpoint_choice','seed',*group_keys),key))
        block=identity['block']
        expected={(v,m) for v in ('B','controller','copy_original',*cp.NEW_COPY_SETS) for m in cp.MASKS} if block=='copy' else \
                 {(v,'frequency') for v in ('none','physical','generic','shuffle19017','shuffle19018','shuffle19019')}
        require(set(cells)==expected,'Incomplete paired metric matrix')
        for metric in metrics:
            if all(row.get(metric) in ('',None) for row in cells.values()):continue
            require(all(row.get(metric) not in ('',None) for row in cells.values()),'Partially missing paired metric')
            def value(variant,mask='frequency'):return float(cells[variant,mask][metric])
            if block=='copy':
                for variant in ('copy_original',*cp.NEW_COPY_SETS):
                    for mask in cp.MASKS:
                        for contrast,delta in (('controller_minus_copy',value('controller',mask)-value(variant,mask)),
                                               ('copy_minus_B',value(variant,mask)-value('B',mask))):
                            result.append(dict(identity,variant=variant,mask=mask,metric=metric,contrast=contrast,value=delta))
                    delta=(value('controller','frequency')-value(variant,'frequency'))-(value('controller','shared')-value(variant,'shared'))
                    result.append(dict(identity,variant=variant,mask='both',metric=metric,contrast='mask_interaction',value=delta))
            else:
                for variant in ('none','generic','shuffle19017','shuffle19018','shuffle19019'):
                    result.append(dict(identity,variant=variant,mask='frequency',metric=metric,
                        contrast='physical_minus_comparator',value=value('physical')-value(variant)))
                result.append(dict(identity,variant='mean_three_fixed_shuffles',mask='frequency',metric=metric,
                    contrast='physical_minus_comparator',value=value('physical')-statistics.mean(value(f'shuffle{s}') for s in (19017,19018,19019))))
    return result


def summarize(package):
    from experiments.redesign20261118.evaluate import write_csv
    package=Path(package).resolve();frozen,_=checkpoints(package);attack_barrier(package,frozen)
    out=package/'summary'
    if (out/'receipt.json').exists():
        previous=read(out/'receipt.json')
        require(previous.get('status')=='COMPLETED' and previous['scope']=='optional_copy_prior_comparison' and
                previous['source_freeze_sha256']==sha(package/'source_freeze.json') and
                previous['checkpoint_freeze_sha256']==sha(package/'checkpoint_freeze.json') and
                previous['attack_freeze_sha256']==sha(package/'attack_freeze.json'),'Existing summary identity differs')
        check_hashes(previous['input_sha256']);check_hashes({x['path']:x['sha256'] for x in previous['artifacts']});return previous
    require(not out.exists(),'Incomplete summary exists; preserve it')
    inputs={};points=[];reports=[];events=[];report_events=[];offline_localization=[];report_localization=[];normal=[];graphs={}
    secondary={name:[] for name in ('score_sensitivity_metrics','score_sensitivity_fixed_time_localization',
                                    'offline_localization_summary','report_localization_summary')}
    for (block,choice),catalog in catalogs(package).items():
        anchor=package/block/f'evaluation-receipt-{choice}.json';proof=read(anchor)
        require(proof.get('status')=='COMPLETED' and proof['block']==block and proof['checkpoint_choice']==choice and
                proof['attack_freeze_sha256']==sha(package/'attack_freeze.json'),'Evaluation receipt identity differs')
        inputs[str(anchor)]=sha(anchor);check_hashes(proof['artifacts']);inputs.update(proof['artifacts'])
        inputs.update(job_completed(package,'evaluate',choice=choice,block=block))
        lookup={x['id']:x for x in catalog['candidates']}
        for name,target in (('point_metrics',points),('report_metrics',reports),('offline_events',events),('report_events',report_events),
                            ('offline_localization',offline_localization),('report_localization',report_localization),*secondary.items()):
            rows=csv_rows(package/block/f'evaluation-{choice}'/f'{name}.csv')
            for row in rows:
                require(row['id'] in lookup,'Unknown evaluation candidate')
                target.append(dict(row,variant=lookup[row['id']]['variant'],checkpoint_choice=choice,block=block))
        own=[x for x in points if x['block']==block and x['checkpoint_choice']==choice]
        require(len(own)==len(lookup)*4 and {(x['id'],x['record']) for x in own}=={(i,r) for i in lookup for r in ('train3','train4','test1','test2')},
                'Incomplete point comparison matrix')
        for row in lookup.values():
            item=dict(block=block,checkpoint_choice=choice,id=row['id'],variant=row['variant'],mask=row['mask'],seed=row['seed'],
                validation_mse=row['normal_validation_mse'])
            if block=='prior':
                if row['reused']:
                    paths=[p for p in frozen['reference_member_sha256'] if p.endswith('/graph.json') and
                           '/normal/'+row['id'].replace('prior-reference-','prior-').replace('-frequency-','-')+'/' in p and row['checkpoint_sha256'][:16] in p]
                    # Original shuffle has native variant name "shuffled".
                    if row['variant']=='shuffle19017':
                        paths=[p for p in frozen['reference_member_sha256'] if p.endswith('/graph.json') and
                               f'/normal/prior-shuffled-{row["seed"]}/{row["checkpoint_sha256"][:16]}/' in p]
                    require(len(paths)==1,'Authenticated reference graph missing')
                    path=Path(paths[0]);require(sha(path)==frozen['reference_member_sha256'][str(path)],'Reference graph changed')
                else:path=worker_folder(package,row,'normal')/'graph.json'
                graph=read(path);inputs[str(path)]=sha(path)
                require(graph['normal_only'] is True and graph['checkpoint_sha256']==row['checkpoint_sha256'],'Normal graph identity differs')
                matrix=np.asarray(graph['expected_keep_matrix'],dtype=np.float64)
                require(matrix.shape==(29,29) and np.isfinite(matrix).all() and np.all((matrix>=0)&(matrix<=1)) and
                        np.array_equal(np.diag(matrix),np.ones(29)),'Invalid expected normal graph')
                require(abs(matrix[~np.eye(29,dtype=bool)].mean()-graph['expected_offdiagonal_density'])<=1e-12,
                        'Expected graph density arithmetic differs')
                graphs[choice,row['variant'],row['seed']]=matrix
                item.update(expected_offdiagonal_density=graph['expected_offdiagonal_density'],
                            row_degree_min=min(graph['expected_row_degree']),row_degree_max=max(graph['expected_row_degree']),graph_path=str(path))
            normal.append(item)
    # All miss/late rows remain; direct-target denominators are never conditioned on an alarm.
    for block,count in (('copy',30),('prior',18)):
        for choice in CHOICES:
            selected=[x for x in events if x['block']==block and x['checkpoint_choice']==choice]
            groups=defaultdict(list)
            for x in selected:groups[x['id']].append(x)
            require(len(groups)==count,'Missing optional event identity')
            for group in groups.values():
                require(len(group)==52 and len({(x['record'],x['attack_id']) for x in group})==52 and
                        sum(x['eligible']=='True' for x in group)==13,'Optional event population differs')
    # All six fixed operating points at both cadences, with every event retained.
    for name,rows,per_candidate in (('report metrics',reports,48),('report events',report_events,624),
                                   ('offline localization',offline_localization,26),('report localization',report_localization,156)):
        counts=defaultdict(int)
        for row in rows:counts[row['block'],row['checkpoint_choice'],row['id']]+=1
        require(len(counts)==96 and all(value==per_candidate for value in counts.values()),f'Incomplete {name} matrix')
    contrasts=point_contrasts(points)
    summary=paired_statistics(contrasts,('block','checkpoint_choice','record','variant','mask','metric'))
    report_keys=('record','cadence','threshold_kind','quantile','primary')
    report_contrasts=metric_contrasts(reports,report_keys,('timely_events','new_episodes_per_normal_hour',
                                                        'held_alarm_normal_fraction','positive_report_fraction'))
    normal_contrasts=metric_contrasts(normal,(),('validation_mse',))
    edges=[]
    from experiments.redesign20261118.physical import design
    masks,_=design()
    for seed in (19017,19018,19019):masks[f'shuffle{seed}']=cp.permutation_design(seed)[0]
    for choice in CHOICES:
        for seed in cp.SEEDS:
            for comparator in ('none','generic','shuffle19017','shuffle19018','shuffle19019'):
                delta=graphs[choice,'physical',seed]-graphs[choice,comparator,seed]
                for i,source in enumerate(cp.data.BASE_COLUMNS):
                    for j,target in enumerate(cp.data.BASE_COLUMNS):
                        if i!=j:edges.append(dict(checkpoint_choice=choice,seed=seed,comparator=comparator,query=source,key=target,
                            expected_keep_difference=float(delta[i,j]),physical_penalized=bool(masks['physical'][i,j]),
                            comparator_penalized=False if comparator=='none' else bool(masks[comparator][i,j]),
                            full_offdiagonal_edges=812,causal_interpretation=False))
    gradients=[];seen=set()
    for catalog in catalogs(package).values():
        for row in catalog['candidates']:
            if row['id'] in seen:continue
            seen.add(row['id']);path=Path(row['fit_dir'])/'history.json';inputs[str(path)]=sha(path)
            for item in read(path):
                gradients.append(dict(id=row['id'],block=row['block'],variant=row['variant'],mask=row['mask'],seed=row['seed'],
                    update=item['update'],normal_validation_mse=item['validation_mse'],training_diagnostics_scope='sampled training minibatches, not full validation graph',
                    **{k:v for k,v in item.get('train_mean',{}).items() if 'gradient_norm' in k or k in
                       ('off_diagonal_density','row_degree_min','row_degree_mean','row_degree_max','across_patch_mask_std','prior_penalty')}))
    checkpoint=[]
    groups=defaultdict(dict)
    for row in points:groups[row['block'],row['id'],row['record']][row['checkpoint_choice']]=row
    for (block,identifier,record),group in groups.items():
        require(set(group)==set(CHOICES),'Checkpoint sensitivity lacks a choice')
        for metric in ('ap','normal_fpr','f1','detected','timely'):
            if group['best'][metric]==group['terminal'][metric]=='':continue
            checkpoint.append(dict(block=block,id=identifier,variant=group['best']['variant'],seed=group['best']['seed'],mask=group['best']['mask'],
                record=record,metric=metric,value=float(group['terminal'][metric])-float(group['best'][metric])))
    tables=dict(point_metrics=points,report_metrics=reports,offline_events=events,report_events=report_events,offline_localization=offline_localization,
        report_localization=report_localization,normal_diagnostics=normal,paired_AP=contrasts,paired_AP_summary=summary,
        paired_report_metrics=report_contrasts,
        paired_report_summary=paired_statistics(report_contrasts,('block','checkpoint_choice',*report_keys,'variant','mask','metric','contrast')),
        paired_normal_metrics=normal_contrasts,
        paired_normal_summary=paired_statistics(normal_contrasts,('block','checkpoint_choice','variant','mask','metric','contrast')),
        expected_edge_differences=edges,normal_training_diagnostics=gradients,checkpoint_sensitivity=checkpoint,**secondary)
    out.mkdir()
    for name,rows in tables.items():write_csv(out/f'{name}.csv',rows)
    lines=['# Copy-source and prior-permutation follow-up','',
        'Twelve new copy fits and six new permutation fits; all original reference predictions are reused by exact checkpoint SHA.',
        'This follow-up was frozen after the earlier campaign results were known. It does not turn those records into unseen validation data.',
        'Both checkpoints, all three seeds and both records remain. AP records have equal weight; sample SD is not a confidence interval.',
        'The three predefined copy sets overlap. Three fixed prior permutations are nested within each training seed, not nine independent seeds.', '',
        '| Block | Choice | Variant / contrast | Mean | Sample SD | + / 0 / − |','|---|---|---|---:|---:|---:|']
    for row in summary:
        if row['record']=='equal_record_mean' and (row['metric']=='mask_interaction' or row['block']=='prior'):
            lines.append(f'| {row["block"]} | {row["checkpoint_choice"]} | {row["variant"]}: {row["metric"]} | {row["mean"]:.9f} | {row["sample_sd"]:.9f} | {row["positive"]} / {row["zero"]} / {row["negative"]} |')
    lines += ['', 'The raw tables retain normal burden, all 52 events and 13 direct-target localization events, partial reports and all thresholds.',
              'No scoring form, source set, prior permutation or checkpoint is selected using these results. Expected mask diagnostics are not causal graph recovery.']
    (out/'RESULTS.md').write_text('\n'.join(lines)+'\n')
    artifacts=[dict(path=str(p),sha256=sha(p)) for p in sorted(out.iterdir()) if p.is_file()]
    return write(out/'receipt.json',dict(status='COMPLETED',scope='optional_copy_prior_comparison',new_fits=18,new_copy_fits=12,new_permutation_fits=6,
        source_freeze_sha256=sha(package/'source_freeze.json'),checkpoint_freeze_sha256=sha(package/'checkpoint_freeze.json'),
        attack_freeze_sha256=sha(package/'attack_freeze.json'),main_package_sha256=frozen['main_package']['sha256'],
        enhancement_package_sha256=frozen['enhancement_package']['sha256'],source_sha256=frozen['source_sha256'],
        input_sha256=inputs,artifacts=artifacts,no_adverse_or_zero_results_dropped=True),once=True)


def submit(package,stage,gpu,identifier=None,choice=None,block=None):
    from experiments.redesign20261118 import campaign
    package=Path(package).resolve();frozen=load(package)
    require(stage in ('fit','freeze-checkpoints','normal','calibrate','freeze-attacks','attack','evaluate','summarize'),'Unknown submission stage')
    require((identifier is not None)==(stage in ('fit','normal','attack')) and
            (choice is not None)==(stage in ('normal','attack','evaluate')) and
            (block is not None)==(stage=='evaluate'),'Submission stage arguments differ')
    if stage=='evaluate':require(block in BLOCKS and choice in CHOICES,'Unknown evaluation branch')
    if stage=='fit':cp.candidate(frozen,identifier)
    elif stage in ('normal','attack'):
        checkpoints(package);row=chosen(package,identifier,choice);choice=row['checkpoint_choice']
        if stage=='attack':attack_barrier(package,frozen)
    elif stage in ('evaluate','summarize'):attack_barrier(package,frozen)
    expected_gpu=stage in ('fit','normal','attack')
    require(gpu in ('0','1') if expected_gpu else gpu=='cpu','Stage CPU/GPU placement differs')
    command=worker_command(package,stage,identifier,choice,block);name=job_name(stage,identifier,choice,block)
    ledger=campaign.OUT/'submissions'/f'{name}.json'
    if ledger.exists():
        previous=read(ledger);require(previous['command']==command and str(previous['gpu'])==gpu,'Existing job name belongs to another command/queue')
    receipt=campaign.submit(name,gpu,command,threads=2)
    require(receipt['command']==command and str(receipt['gpu'])==gpu,'Submission receipt differs')
    write(package/'submissions'/f'{name}.json',receipt,once=True)
    return receipt


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('stage',choices=('freeze','freeze-checkpoints','normal','calibrate','freeze-attacks','attack','evaluate','summarize','submit'))
    p.add_argument('--package-dir',type=Path,required=True);p.add_argument('--data-dir',type=Path)
    p.add_argument('--main-receipt',type=Path);p.add_argument('--enhancement-receipt',type=Path)
    p.add_argument('--candidate');p.add_argument('--choice',choices=CHOICES);p.add_argument('--block',choices=BLOCKS)
    p.add_argument('--device',default='cuda:0');p.add_argument('--gpu',choices=('0','1','cpu'));p.add_argument('--submit-stage')
    a=p.parse_args()
    if a.stage=='freeze':
        require(a.data_dir and a.main_receipt and a.enhancement_receipt,'freeze needs prepared data and both completed packages')
        result=freeze(a.package_dir,a.data_dir,a.main_receipt,a.enhancement_receipt)
    elif a.stage=='freeze-checkpoints':result=freeze_checkpoints(a.package_dir)
    elif a.stage in ('normal','attack'):
        require(a.candidate and a.choice,'worker needs candidate and choice')
        result=(normal if a.stage=='normal' else attack)(a.package_dir,a.candidate,a.choice,a.device)
    elif a.stage=='evaluate':result=evaluate(a.package_dir,a.block,a.choice)
    elif a.stage=='submit':result=submit(a.package_dir,a.submit_stage,a.gpu,a.candidate,a.choice,a.block)
    else:result={'calibrate':calibrate,'freeze-attacks':freeze_attacks,'summarize':summarize}[a.stage](a.package_dir)
    print(json.dumps(dict(stage=a.stage,status=result.get('status','SUBMITTED'))))


if __name__=='__main__':main()
