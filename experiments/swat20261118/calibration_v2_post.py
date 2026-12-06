"""Durable downstream-only v2 entry; original fits and retired v1 stay untouched."""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import traceback

from . import calibration_common as c
from . import calibration_run as r
from . import calibration_post as base
from . import calibration_v2 as v2
from . import calibration_v2_summary as summary

_BASE_PLAN=base.post_plan
_BASE_SOURCES=base.controller_sources
_INSTALLED=False


def post_plan(frozen,bundle):
    plan=_BASE_PLAN(frozen,bundle)
    for task in plan:
        if task['stage'] not in ('summarize','audit','complete'):continue
        task['name']=task['name'][:-2]+'v2';command=task['command']
        command[command.index('--job-name')+1]=task['name']
        command[3]=summary.AUDIT_MODULE if task['stage']=='audit' else summary.MODULE
        if task['stage']=='audit':
            c.require(command[4]=='calibration','Unexpected original audit argument');del command[4]
    c.require(len(plan)==17 and len({x['name'] for x in plan})==17
        and all(x['name'].endswith('-v2') and x['stage']!='fit' for x in plan),'Wrong v2 downstream identities')
    return plan


def controller_sources():
    hashes=_BASE_SOURCES();commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=c.ROOT,text=True).strip()
    for path in (Path(__file__).resolve(),Path(summary.__file__).resolve(),
        c.HERE/'calibration_v2_post_checks.py',c.HERE/'calibration_v2_postprocess.md',
        c.HERE/'audit_calibration_v2_PROTOCOL.md'):
        name=str(path.relative_to(c.ROOT));digest=c.sha(path)
        original=subprocess.check_output(['git','show',f'{commit}:{name}'],cwd=c.ROOT)
        c.require(hashlib.sha256(original).hexdigest()==digest,'Commit v2 downstream dependency before launch')
        hashes[name]=digest
    return hashes


class Controller(base.Controller):
    def verify_native(self,task):
        value=super().verify_native(task)
        if task['stage']=='freeze-models':
            c.require(value.get('version')==2 and value.get('previous_weights_loaded_for_fit') is False,
                'V2 model freeze must bind fresh fits')
        if task['stage']=='audit':summary.require_recovery(value,self.frozen)
        if task['stage']=='complete':
            c.require(value.get('version')==2 and value.get('recovery_verification')==summary.expected_recovery(self.frozen),
                'Final v2 package lacks completed recovery audit')
        return value

    def run(self):
        accepted=self.control/'completion_acceptance.json'
        if accepted.exists():
            old=c.read(accepted)
            c.require(old.get('status')=='COMPLETED' and old.get('version')==2 and old.get('source_sha256')==self.sources,
                'Existing v2 completion identity differs')
            c.verify_descriptor(old['package_receipt'])
            for row in old['wrapper_receipts']+old['submission_receipts']+old['preserved_failed_attempts']:c.verify_descriptor(row)
            c.verify_descriptor(old['initial_freeze_job'])
            self.verify_native(next(x for x in self.plan if x['stage']=='complete'))
            self.phase='COMPLETED';self.status(dict(receipt=old['package_receipt'],acceptance=c.descriptor(accepted)),done=True)
            self.event('VERIFIED_EXISTING_COMPLETION',dict(receipt=old['package_receipt']));return
        self.wait_fits()
        for phase in ('freeze-models','calibrate','freeze-tests','evaluate','summarize','audit','complete'):
            self.phase=phase;self.last_signature=None;tasks=[x for x in self.plan if x['stage']==phase]
            for task in tasks:self.submit(task)
            self.wait_tasks(tasks);self.event('STAGE_ACCEPTED',dict(stage=phase,jobs=len(tasks)))
        self.phase='COMPLETED';receipt=c.descriptor(self.package/'package_receipt.json')
        rows=[];submissions=[];names=[]
        for cell in self.frozen['cells']:
            folder,native,info=r.completed_fit(self.frozen,cell);v2.verify_mode_admission(self.frozen,cell,info['mode'])
            names.append(native['job']['identity']['name'])
        for name in names+[x['name'] for x in self.plan]:
            path=c.ROOT/'results/redesign20261118/jobs'/name/'receipt.json'
            c.require(base.outer_state(path)=='COMPLETED','Final wrapper incomplete')
            rows.append(c.descriptor(path));submissions.append(base.s.submission_for(dict(identity=c.read(path))))
        failures=[]
        for item in self.frozen['amendment']['score_numerical_failures']+self.frozen['amendment']['label_recording_failures']:
            failures += [item['native'],item['outer']]
        c.require(len(rows)==23 and len(failures)==10,'Incomplete v2 pipeline or predecessor failure ledger')
        acceptance=dict(status='COMPLETED',scope='swat_calibration_downstream_controller_acceptance',version=2,
            package_receipt=receipt,completed_pipeline_wrappers_excluding_initial_freeze=len(rows),
            wrapper_receipts=rows,submission_receipts=submissions,preserved_failed_attempts=failures,
            initial_freeze_job=c.verify_job(self.frozen['job']),previous_package_freeze=self.frozen['amendment']['previous_freeze'],
            source_sha256=self.sources,finished_utc=c.utc(),no_fit_submissions=True,no_capacity_changes=True)
        base.immutable(accepted,acceptance)
        self.status(dict(receipt=receipt,acceptance=c.descriptor(accepted)),done=True)
        self.event('COMPLETED',dict(receipt=receipt))


def install():
    global _INSTALLED
    if _INSTALLED:return
    summary.install();base.post_plan=post_plan;base.controller_sources=controller_sources;_INSTALLED=True


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--package-dir',type=Path,required=True);parser.add_argument('--control-dir',type=Path,required=True)
    parser.add_argument('--poll-seconds',type=int,default=60);parser.add_argument('--plan',action='store_true')
    args=parser.parse_args();c.require(args.poll_seconds>=20,'Avoid tight queue polling');install()
    if args.plan:
        frozen=v2.load_freeze(args.package_dir);print(json.dumps(post_plan(frozen,c.read(args.package_dir/'commands.json')),indent=2));return
    controller=None
    try:controller=Controller(args);controller.run()
    except BaseException as error:
        if controller is not None:
            controller.event('FAILED',dict(error=repr(error),traceback=traceback.format_exc()))
            c.write(controller.control/'status.json',dict(status='FAILED',version=2,phase=controller.phase,
                observed_utc=c.utc(),error=repr(error),traceback=traceback.format_exc(),preserve_all_outputs=True))
        raise


if __name__=='__main__':main()
