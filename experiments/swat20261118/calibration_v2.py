"""Versioned recorder repair; reuse frozen calibration science without editing v1.

The only change within the training recorder is bool(selected). Cross-package
numerical-failure admission is explicit; no prior checkpoint is loaded for fit.
"""
from __future__ import annotations
import argparse
import hashlib
import inspect
import json
from pathlib import Path
import sys
import textwrap

from . import calibration_common as c
from . import calibration_run as r

MODULE='experiments.swat20261118.calibration_v2'
BEFORE='selected = self.best_score is None or -float(val_loss) >= self.best_score + self.delta'
AFTER='selected = bool(self.best_score is None or -float(val_loss) >= self.best_score + self.delta)'
_BASE_PATHS=c.source_paths
_BASE_LOAD=c.load_freeze
_BASE_FREEZE=r.freeze
_BASE_ADAPTER=r.training_adapter
_BASE_FIT=r.fit
_INSTALLED=False
FIT_GATE='''    if args.mode == "stable":
        failed = read(parent / "released/receipt.json")
        job = read(failed["job"]["path"])
        require(failed.get("status") == "FAILED" and failed.get("error", "").startswith("FloatingPointError(")
                and job.get("status") == "FAILED" and job.get("exit_code") != 0,
                "Stable attempt requires a preserved, finished released numerical failure")
'''


def modified(function,before,after,extra=None):
    """One readable, exact replacement in the authenticated original function."""
    source=textwrap.dedent(inspect.getsource(function))
    c.require(source.count(before)==1,'Original adapter seam changed; refuse an approximate patch')
    patched=source.replace(before,after)
    namespace=dict(vars(r));namespace.update(extra or {})
    exec(compile(patched,str(Path(__file__).resolve())+'::'+function.__name__,'exec'),namespace)
    return namespace[function.__name__],dict(function=function.__name__,before=before,after=after,
        original_source_sha256=hashlib.sha256(source.encode()).hexdigest(),
        patched_source_sha256=hashlib.sha256(patched.encode()).hexdigest())


def recording_patch():
    return modified(_BASE_ADAPTER,BEFORE,AFTER)


def source_paths():
    return sorted(set(_BASE_PATHS()+[c.HERE/name for name in (
        'calibration_v2.py','calibration_v2_checks.py','calibration_v2_protocol.md')]))


def original_hashes():
    return {str(path.relative_to(c.ROOT)):c.sha(path) for path in _BASE_PATHS()}


def failed_attempt(previous,cell,kind):
    """Authenticate a real, terminal predecessor failure, never a placeholder."""
    folder=Path(previous['package'])/'fits'/cell['id']/'released'
    path=folder/'receipt.json';native=c.read(path);outer_path=Path(native['job']['path']);outer=c.read(outer_path)
    c.require(native.get('status')=='FAILED' and native.get('scope')==c.SCOPE and native.get('stage')=='fit'
        and native.get('cell')==cell and native.get('freeze_sha256')==c.sha(Path(previous['package'])/'freeze.json')
        and native.get('source_sha256')==previous['source']['sha256'],'Foreign predecessor failure')
    c.require(outer.get('status')=='FAILED' and outer.get('exit_code') not in (None,0)
        and all(outer.get(k)==v for k,v in native['job']['identity'].items()),'Predecessor outer failure incomplete or foreign')
    error=native.get('error','')
    if kind=='numerical':c.require(error.startswith('FloatingPointError('),'Stable admission requires actual numerical failure')
    else:
        c.require(kind=='recording' and error=="TypeError('Object of type bool is not JSON serializable')"
            and 'json.dumps(row, allow_nan=False)' in native.get('traceback',''),'Not the observed recorder failure')
    c.require(native.get('output_sha256'),'Missing original failure outputs')
    outputs=[]
    for rel,digest in native['output_sha256'].items():
        c.require(not Path(rel).is_absolute() and '..' not in Path(rel).parts,'Unsafe prior output')
        outputs.append(dict(path=str(folder/rel),sha256=digest));c.verify_descriptor(outputs[-1])
    return dict(**cell,error=error,native=c.descriptor(path),outer=c.descriptor(outer_path),outputs=outputs)


def prior_contract(path):
    path=Path(path).resolve();previous=c.read(path/'freeze.json')
    c.require(previous.get('status')=='FROZEN' and previous.get('scope')==c.SCOPE
        and previous.get('package')==str(path) and not previous.get('fixture'),'Wrong predecessor package')
    c.require(previous['spec']==c.SPEC and previous['cells']==c.cells()
        and previous['configs']=={p:c.config_for(p) for p in ('score','label')},'Predecessor science differs')
    c.require(previous['source']['sha256']==original_hashes(),'Original frozen producer source changed')
    c.verify_job(previous['job']);c.verify_descriptor(previous['main_receipt'])
    return previous


def amendment_members(frozen):
    a=frozen['amendment'];previous=c.read(c.verify_descriptor(a['previous_freeze']))
    members=[a['previous_freeze'],c.verify_job(previous['job']),
        c.descriptor(Path(previous['package'])/'commands.json')]
    for row in a['score_numerical_failures']+a['label_recording_failures']:
        members += [row['native'],row['outer'],*row['outputs']]
    return r.unique_descriptors(members)


def verify_amendment(frozen):
    c.require(frozen.get('version')==2,'Use the v2 package and entry point together')
    a=frozen.get('amendment',{})
    c.require(a.get('kind')=='recorder_numpy_bool_to_python_bool' and a.get('fresh_initialization') is True
        and a.get('previous_attempts_not_reused') is True and a.get('scientific_spec_unchanged') is True,
        'Wrong recording amendment')
    prior_path=c.verify_descriptor(a['previous_freeze']);previous=prior_contract(prior_path.parent)
    c.require(previous['main_receipt']==frozen['main_receipt'] and previous['cache']==frozen['cache'],
        'Main/data identity changed across versions')
    modes={x['id']:('stable' if x['profile']=='score' else 'released') for x in c.cells()}
    c.require(a['selected_modes']==modes and a['patch']==recording_patch()[1],'Recording patch or initial modes changed')
    for key,kind,expected in (
        ('score_numerical_failures','numerical',[x for x in c.cells() if x['profile']=='score']),
        ('label_recording_failures','recording',[x for x in c.cells() if x['profile']=='label' and x['seed'] in (2021,3021)])):
        c.require(len(a[key])==len(expected) and {x['id'] for x in a[key]}=={x['id'] for x in expected},'Incomplete predecessor evidence')
        for cell in expected:
            row=next(x for x in a[key] if x['id']==cell['id'])
            c.require(row==failed_attempt(previous,cell,kind),'Predecessor failure bytes or identity changed')
    return previous


def load_freeze(package):
    frozen=_BASE_LOAD(package);verify_amendment(frozen);return frozen


def verify_mode_admission(frozen,cell,mode):
    verify_amendment(frozen)
    c.require(mode==frozen['amendment']['selected_modes'][cell['id']],
        'v2 modes fixed: prior-admitted stable score; released label')
    # This is input authentication, not a checkpoint load for training.
    if mode=='stable':
        row=next(x for x in frozen['amendment']['score_numerical_failures'] if x['id']==cell['id'])
        c.verify_descriptor(row['native']);c.verify_descriptor(row['outer'])


def freeze(args):
    previous=prior_contract(args.previous_package)
    c.require(args.package_dir.resolve()!=Path(previous['package']),'A fresh v2 package is required')
    c.require(args.cache.resolve()==Path(previous['cache']).resolve()
        and c.descriptor(args.main_receipt)==previous['main_receipt'],'Preserve original data/main identity')
    numerical=[failed_attempt(previous,x,'numerical') for x in c.cells() if x['profile']=='score']
    recording=[failed_attempt(previous,x,'recording') for x in c.cells() if x['profile']=='label' and x['seed'] in (2021,3021)]
    # The original freeze validates the full main package, cache, normal roles,
    # exact published configurations and committed original+v2 source bytes.
    _BASE_FREEZE(args)
    package=args.package_dir.resolve();value=c.read(package/'freeze.json')
    value.update(version=2,amendment=dict(kind='recorder_numpy_bool_to_python_bool',
        previous_freeze=c.descriptor(Path(previous['package'])/'freeze.json'),patch=recording_patch()[1],
        fresh_initialization=True,previous_attempts_not_reused=True,scientific_spec_unchanged=True,
        selected_modes={x['id']:('stable' if x['profile']=='score' else 'released') for x in c.cells()},
        score_numerical_failures=numerical,label_recording_failures=recording))
    c.write(package/'freeze.json',value);bundle=c.read(package/'commands.json')
    for row in bundle['commands']:
        old=row['job_name'];name=old[:-2]+'v2'
        if row['stage']=='fit':
            cell=c.cell_for(value,row['id']);mode=value['amendment']['selected_modes'][cell['id']]
            if mode=='stable':name=name.replace('-fit-v2','-fit-stable-v2')
            row['command'] += ['--mode',mode];row['mode']=mode
        row['job_name']=name;row['command'][row['command'].index('--job-name')+1]=name
    bundle.update(freeze=c.descriptor(package/'freeze.json'),version=2,
        fallback='Prior v1 numerical-failure admission for score only; no automatic retry or local failure placeholder')
    c.write(package/'commands.json',bundle)
    return dict(freeze=c.descriptor(package/'freeze.json'),commands=c.descriptor(package/'commands.json'))


def freeze_models(frozen,args):
    job=c.wrapper_guard(args.job_name,'cpu');records=[];members=amendment_members(frozen)
    for cell in frozen['cells']:
        folder,receipt,info=r.completed_fit(frozen,cell)
        verify_mode_admission(frozen,cell,info['mode'])
        members += r.native_members(folder,receipt)
        records.append(dict(**cell,mode=info['mode'],fit_dir=str(folder),best=c.descriptor(folder/'best.pt'),
            terminal=c.descriptor(folder/'terminal.pt'),scaler=c.descriptor(folder/'scaler.pkl'),
            rng=c.descriptor(folder/'post_training_rng.pt'),epochs=info['epochs'],best_epoch=info['best_epoch']))
    return r.write_metadata(Path(frozen['package'])/'model_freeze.json',frozen,'models',job,records,
        r.unique_descriptors(members),dict(allow_normal_calibration=True,allow_test=False,
        primary_choice='best',formal_fits=6,version=2,previous_weights_loaded_for_fit=False))


def install():
    global _INSTALLED
    if _INSTALLED:return
    c.MODULE=MODULE;r.MODULE=MODULE;c.source_paths=source_paths
    c.load_freeze=load_freeze;r.load_freeze=load_freeze
    r.training_adapter=recording_patch()[0]
    r.fit=modified(_BASE_FIT,FIT_GATE,'    verify_mode_admission(frozen, cell, args.mode)\n',
        {'verify_mode_admission':verify_mode_admission})[0]
    r.freeze_models=freeze_models
    _INSTALLED=True


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=('freeze','fit','freeze-models','calibrate','freeze-tests','evaluate'))
    parser.add_argument('--package-dir',type=Path,required=True);parser.add_argument('--job-name',required=True)
    parser.add_argument('--threads',type=int,choices=(2,),default=2)
    parser.add_argument('--id',choices=tuple(x['id'] for x in c.cells()))
    parser.add_argument('--mode',choices=('released','stable'),default='released')
    parser.add_argument('--main-receipt',type=Path);parser.add_argument('--previous-package',type=Path)
    parser.add_argument('--cache',type=Path,default=c.ROOT/'.cache/swat');args=parser.parse_args();install()
    if args.stage=='freeze':
        c.require(args.main_receipt is not None and args.previous_package is not None,'v2 freeze requires previous package and final main')
        result=freeze(args)
    else:
        frozen=load_freeze(args.package_dir)
        if args.stage in ('fit','calibrate','evaluate'):
            c.require(args.id is not None,'Compute stage requires --id')
            result={'fit':r.fit,'calibrate':r.calibrate,'evaluate':r.evaluate}[args.stage](frozen,c.cell_for(frozen,args.id),args)
        else:result={'freeze-models':freeze_models,'freeze-tests':r.freeze_tests}[args.stage](frozen,args)
    print(json.dumps(result,indent=2,allow_nan=False),flush=True)


if __name__=='__main__':main()
