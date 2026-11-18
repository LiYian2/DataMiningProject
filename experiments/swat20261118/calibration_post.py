"""Durable downstream-only controller; never submits fits or changes queue capacity."""
from __future__ import annotations
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback

from experiments.redesign20261118.secondary_control import checked_submit
from . import calibration_common as c
from . import calibration_run as r
from . import calibration_summary as s

SUMMARY_MODULE='experiments.swat20261118.calibration_summary'
AUDIT_MODULE='experiments.swat20261118.audit'


def post_plan(frozen,bundle):
    package=Path(frozen['package']);python=str(c.ROOT/'.venv/bin/python');commands=bundle['commands']
    c.require(bundle['freeze']==c.descriptor(package/'freeze.json'),'Frozen command manifest identity differs')
    plan=[]
    for stage in ('freeze-models','calibrate','freeze-tests','evaluate'):
        selected=[row for row in commands if row['stage']==stage]
        expected=6 if stage in ('calibrate','evaluate') else 1
        c.require(len(selected)==expected,'Wrong frozen command count')
        if expected==6:
            c.require({x['id'] for x in selected}=={x['id'] for x in frozen['cells']},'Wrong six-cell command matrix')
        for i,row in enumerate(selected):
            command=row['command']
            c.require(command[:4]==[python,'-B','-m',c.MODULE] and command[4]==stage,'Unexpected frozen child command')
            c.require('--job-name' in command and command[command.index('--job-name')+1]==row['job_name'],'Job name/command mismatch')
            plan.append(dict(stage=stage,id=row.get('id'),name=row['job_name'],gpu=str(i%2) if expected==6 else 'cpu',command=command))
    for stage,module,tail in (
        ('summarize',SUMMARY_MODULE,[]),
        ('audit',AUDIT_MODULE,['--out',str(package/'independent-audit')]),
        ('complete',SUMMARY_MODULE,['--audit-receipt',str(package/'independent-audit/receipt.json')])):
        name='swat-calibration-independent-audit-v1' if stage=='audit' else f'swat-calibration-{stage}-v1'
        subcommand='calibration' if stage=='audit' else stage
        command=[python,'-B','-m',module,subcommand,'--package-dir',str(package),
                 '--job-name',name,'--threads','2',*tail]
        plan.append(dict(stage=stage,id=None,name=name,gpu='cpu',command=command))
    c.require(not any(x['stage']=='fit' for x in plan) and len(plan)==17,'Downstream-only plan changed')
    return plan


def immutable(path,value):
    path=Path(path)
    if path.exists():c.require(c.read(path)==value,f'Existing immutable administrative intent differs: {path}')
    else:
        path.parent.mkdir(parents=True,exist_ok=True);c.write(path,value)


def outer_state(path):
    path=Path(path)
    if not path.exists():return 'PENDING'
    row=c.read(path);state=row.get('status')
    c.require(state in ('RUNNING','COMPLETED','FAILED'),'Unknown outer job status')
    if state=='FAILED' or (state=='COMPLETED' and row.get('exit_code')!=0):
        raise RuntimeError(f'Preserve failed job; no automatic retry: {path}')
    return state


def controller_sources():
    names=[Path(__file__),Path(s.__file__)]
    names += sorted(c.HERE.glob('audit*.py'))
    names += [c.HERE/'audit_PROTOCOL.md']
    c.require((c.HERE/'audit.py').is_file(),'Independent audit source must be committed/synced before controller launch')
    commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=c.ROOT,text=True).strip()
    hashes={}
    for path in names:
        name=str(path.resolve().relative_to(c.ROOT));digest=c.sha(path)
        original=subprocess.check_output(['git','show',f'{commit}:{name}'],cwd=c.ROOT)
        c.require(hashlib.sha256(original).hexdigest()==digest,f'Commit downstream dependency before launch: {name}')
        hashes[name]=digest
    return hashes


class Controller:
    def __init__(self,args):
        self.package=args.package_dir.resolve();self.control=args.control_dir.resolve();self.poll=args.poll_seconds
        c.require(self.control!=self.package and not self.control.is_relative_to(self.package), 'Keep mutable administration outside the scientific package')
        self.control.mkdir(parents=True,exist_ok=True)
        self.lock=(self.control/'controller.lock').open('a+')
        fcntl.flock(self.lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        self.frozen=c.load_freeze(self.package);self.sources=controller_sources()
        self.bundle=c.read(self.package/'commands.json');self.plan=post_plan(self.frozen,self.bundle)
        contract=dict(package=str(self.package),freeze=c.descriptor(self.package/'freeze.json'),
            commands=c.descriptor(self.package/'commands.json'),source_sha256=self.sources,
            policy='No fitting, capacity changes, scientific retries or output overwrites; downstream stages only')
        immutable(self.control/'contract.json',contract);immutable(self.control/'commands.json',self.plan)
        self.last_signature=None;self.phase='WAIT_FITS'
        self.event('START',dict(pid=os.getpid(),source_sha256=self.sources))

    def event(self,name,details):
        value=dict(utc=c.utc(),event=name,phase=self.phase,details=details)
        with (self.control/'journal.jsonl').open('a') as stream:stream.write(json.dumps(value,allow_nan=False)+'\n')
        print(json.dumps(value,allow_nan=False),flush=True)

    def guard(self):
        for name,digest in self.sources.items():c.require(c.sha(c.ROOT/name)==digest,f'Downstream source changed: {name}')
        c.require(c.source_hashes()==self.frozen['source']['sha256'],'Frozen scientific source changed')

    def status(self,details,done=False):
        c.write(self.control/'status.json',dict(status='COMPLETED' if done else 'RUNNING',phase=self.phase,
            observed_utc=c.utc(),pid=os.getpid(),freeze_sha256=c.sha(self.package/'freeze.json'),details=details))
        signature=json.dumps(details,sort_keys=True)
        if signature!=self.last_signature:
            self.event('PROGRESS',details);self.last_signature=signature

    def wait_fits(self):
        expected={x['id']:x for x in self.bundle['commands'] if x['stage']=='fit'}
        c.require(set(expected)=={x['id'] for x in self.frozen['cells']},'Missing original fit commands')
        while True:
            self.guard();rows=[]
            for cell in self.frozen['cells']:
                task=expected[cell['id']]
                ledger=c.ROOT/'results/redesign20261118/submissions'/f"{task['job_name']}.json"
                c.require(ledger.is_file(),'Root must queue all six fits before this controller starts')
                c.require(c.read(ledger)['command']==task['command'],'Original fit submission differs from frozen plan')
                parent=self.package/'fits'/cell['id'];success=[]
                for mode in ('released','stable'):
                    native=parent/mode/'receipt.json'
                    if native.exists() and c.read(native).get('status')=='COMPLETED':success.append(native)
                c.require(len(success)<=1,'Multiple successful attempts for one fit')
                if success:
                    receipt=c.read(success[0]);state=outer_state(receipt['job']['path'])
                    if state=='COMPLETED':r.completed_fit(self.frozen,cell)
                else:
                    state=outer_state(c.ROOT/'results/redesign20261118/jobs'/task['job_name']/'receipt.json')
                    c.require(state!='COMPLETED','Outer fit ended successfully without completed native fit')
                rows.append(dict(id=cell['id'],status=state))
            self.status(dict(completed=sum(x['status']=='COMPLETED' for x in rows),total=6,fits=rows))
            if all(x['status']=='COMPLETED' for x in rows):return
            time.sleep(self.poll)

    def submit(self,task):
        self.guard();intent=dict(freeze_sha256=c.sha(self.package/'freeze.json'),**task)
        immutable(self.control/'intents'/f"{task['name']}.json",intent)
        ledger=c.ROOT/'results/redesign20261118/submissions'/f"{task['name']}.json"
        if ledger.exists():
            old=c.read(ledger)
            c.require(old['command']==task['command'] and str(old['gpu'])==task['gpu'],'Existing task identity differs')
            self.event('RECOVER_SUBMISSION',dict(name=task['name'],submission=c.descriptor(ledger)))
        else:
            returned=checked_submit(task['name'],task['gpu'],task['command'])
            c.require(returned['command']==task['command'] and str(returned['gpu'])==task['gpu'],'Scheduler returned a different identity')
            self.event('SUBMITTED',dict(name=task['name'],submission=c.descriptor(ledger)))

    def verify_native(self,task):
        name=task['stage']
        if name in ('freeze-models','freeze-tests'):
            return c.metadata(self.package/('model_freeze.json' if name=='freeze-models' else 'test_freeze.json'),
                self.frozen,'models' if name=='freeze-models' else 'tests')
        if name in ('calibrate','evaluate'):
            folder=self.package/('calibration' if name=='calibrate' else 'evaluation')/task['id']
            return c.verify_receipt(folder/'receipt.json',self.frozen,name,c.cell_for(self.frozen,task['id']))
        if name=='summarize':return s.verify_summary(self.package,self.frozen)
        if name=='audit':
            p=self.package/'independent-audit/receipt.json';value=c.read(p)
            c.require(value.get('status')=='COMPLETED' and value.get('scope')=='swat_independent_numeric_audit'
                and value.get('module')=='calibration' and value.get('producer_freeze_sha256')==c.sha(self.package/'freeze.json')
                and value.get('summary_receipt_sha256')==c.sha(self.package/'summary/receipt.json'),'Independent audit identity mismatch')
            c.verify_job(value['job'])
            for row in value['inputs']:c.verify_descriptor(row)
            for rel,digest in value['output_sha256'].items():c.require(c.sha(p.parent/rel)==digest,'Independent audit output changed')
            return value
        if name=='complete':
            value=c.read(self.package/'package_receipt.json')
            c.require(value.get('status')=='COMPLETED' and value.get('scope')=='complete_swat_independent_calibration_package'
                and value.get('final_calibration_package') is True and value.get('formal_fits')==6,'Final package is incomplete')
            c.verify_job(value['complete_job'])
            for row in value['artifacts']:c.verify_descriptor(row)
            return value
        raise ValueError('Unknown stage')

    def wait_tasks(self,tasks):
        while True:
            self.guard();states={task['name']:outer_state(c.ROOT/'results/redesign20261118/jobs'/task['name']/'receipt.json') for task in tasks}
            self.status(dict(completed=sum(x=='COMPLETED' for x in states.values()),total=len(tasks),jobs=states))
            if all(value=='COMPLETED' for value in states.values()):
                for task in tasks:self.verify_native(task)
                return
            time.sleep(self.poll)

    def run(self):
        accepted=self.control/'completion_acceptance.json'
        if accepted.exists():
            old=c.read(accepted)
            c.require(old.get('status')=='COMPLETED' and old.get('source_sha256')==self.sources,'Existing completion identity differs')
            c.verify_descriptor(old['package_receipt'])
            for row in old['wrapper_receipts']+old['submission_receipts']:c.verify_descriptor(row)
            c.verify_descriptor(old['initial_freeze_job'])
            self.verify_native(next(x for x in self.plan if x['stage']=='complete'))
            self.phase='COMPLETED';self.status(dict(receipt=old['package_receipt'],acceptance=c.descriptor(accepted)),done=True)
            self.event('VERIFIED_EXISTING_COMPLETION',dict(receipt=old['package_receipt']))
            return
        self.wait_fits()
        for phase in ('freeze-models','calibrate','freeze-tests','evaluate','summarize','audit','complete'):
            self.phase=phase;self.last_signature=None;tasks=[x for x in self.plan if x['stage']==phase]
            for task in tasks:self.submit(task)
            self.wait_tasks(tasks)
            self.event('STAGE_ACCEPTED',dict(stage=phase,jobs=len(tasks)))
        self.phase='COMPLETED';receipt=c.descriptor(self.package/'package_receipt.json')
        rows=[];submissions=[];failed_attempts=[];selected_fit_names=[]
        for cell in self.frozen['cells']:
            folder,native,_=r.completed_fit(self.frozen,cell)
            selected_fit_names.append(native['job']['identity']['name'])
            if folder.name=='stable':
                failed=c.read(folder.parent/'released/receipt.json')
                original=c.read(failed['job']['path'])
                c.require(failed.get('status')=='FAILED' and failed.get('error','').startswith('FloatingPointError(')
                    and original.get('status')=='FAILED' and original.get('exit_code')!=0,'Unexpected failed attempt')
                failed_attempts += [c.descriptor(folder.parent/'released/receipt.json'),c.descriptor(failed['job']['path'])]
        names=selected_fit_names+[x['name'] for x in self.plan]
        for name in names:
            path=c.ROOT/'results/redesign20261118/jobs'/name/'receipt.json'
            c.require(outer_state(path)=='COMPLETED','Final wrapper incomplete')
            rows.append(c.descriptor(path))
            native_job=c.read(path);submissions.append(s.submission_for(dict(identity=native_job)))
        acceptance=dict(status='COMPLETED',scope='swat_calibration_downstream_controller_acceptance',
            package_receipt=receipt,completed_pipeline_wrappers_excluding_initial_freeze=len(rows),
            wrapper_receipts=rows,submission_receipts=submissions,preserved_failed_attempts=failed_attempts,initial_freeze_job=c.verify_job(self.frozen['job']),
            source_sha256=self.sources,finished_utc=c.utc(),no_fit_submissions=True,no_capacity_changes=True)
        immutable(self.control/'completion_acceptance.json',acceptance)
        self.status(dict(receipt=receipt,acceptance=c.descriptor(self.control/'completion_acceptance.json')),done=True)
        self.event('COMPLETED',dict(receipt=receipt))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--package-dir',type=Path,required=True);parser.add_argument('--control-dir',type=Path,required=True)
    parser.add_argument('--poll-seconds',type=int,default=60);parser.add_argument('--plan',action='store_true')
    args=parser.parse_args();c.require(args.poll_seconds>=20,'Avoid tight queue polling')
    if args.plan:
        frozen=c.load_freeze(args.package_dir);print(json.dumps(post_plan(frozen,c.read(args.package_dir/'commands.json')),indent=2));return
    controller=None
    try:
        controller=Controller(args);controller.run()
    except BaseException as error:
        if controller is not None:
            controller.event('FAILED',dict(error=repr(error),traceback=traceback.format_exc()))
            c.write(controller.control/'status.json',dict(status='FAILED',phase=controller.phase,
                observed_utc=c.utc(),error=repr(error),traceback=traceback.format_exc(),preserve_all_outputs=True))
        raise


if __name__=='__main__':main()
