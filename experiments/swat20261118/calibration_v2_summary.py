"""Versioned entry for unchanged calibration tables plus explicit recovery audit."""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys

from . import calibration_common as c
from . import calibration_run as r
from . import calibration_summary as base
from . import calibration_v2 as v2

MODULE='experiments.swat20261118.calibration_v2_summary'
AUDIT_MODULE='experiments.swat20261118.audit_calibration_v2'
_BASE_SOURCE=base.source_identity
_BASE_REPORT=base.report
_BASE_COMPLETE=base.complete
_INSTALLED=False


def source_identity():
    value=_BASE_SOURCE();commit=value['commit']
    for path in (Path(__file__).resolve(),Path(v2.__file__).resolve()):
        relative=str(path.relative_to(c.ROOT));digest=c.sha(path)
        original=subprocess.check_output(['git','show',f'{commit}:{relative}'],cwd=c.ROOT)
        c.require(hashlib.sha256(original).hexdigest()==digest,'Commit v2 summary dependency before execution')
        value['sha256'][relative]=digest
    return value


def expected_recovery(frozen):
    return dict(status='PASSED',version=2,
        previous_freeze_sha256=frozen['amendment']['previous_freeze']['sha256'],
        score_numerical_failures=3,label_recording_failures=2,fresh_fits=6,
        previous_attempts_reused=False,selected_modes=frozen['amendment']['selected_modes'],
        checked_before_result_arrays=True)


def require_recovery(audit,frozen):
    expected=expected_recovery(frozen);value=audit.get('recovery_verification',{})
    c.require(all(value.get(k)==v and (not isinstance(v,bool) or value.get(k) is v)
        for k,v in expected.items()),'Independent v2 recovery audit incomplete or foreign')
    command=audit.get('job',{}).get('identity',{}).get('command',[])
    c.require(len(command)>=4 and command[1:4]==['-B','-m',AUDIT_MODULE],
        'Independent audit must execute the exact v2 module')
    c.require(command.count('--package-dir')==1 and
        Path(command[command.index('--package-dir')+1]).resolve()==Path(frozen['package']).resolve(),
        'Independent recovery audit belongs to another package')
    return expected


def report(tables,frozen,folder):
    _BASE_REPORT(tables,frozen,folder);path=Path(folder)/'RESULTS.md';text=path.read_text()
    text=text.replace('no test-driven configuration choice or repeated fitting is performed.',
        'the six final identities were restarted only for the documented recorder correction; no test-driven configuration choice or repeated selection is performed.')
    text += '\n## Versioned recorder recovery\n\n'
    text += ('This is calibration v2. A single Python-bool conversion repairs the added validation recorder; '
        'native training, selection and scoring remain unchanged. All six admitted models start afresh from their original seeds. '
        'The three score models use the previously audited stable sampler admitted by their actual v1 released numerical failures; '
        'the label models use the released sampler. The two v1 label recording failures and all three numerical failures remain authenticated predecessor evidence. '
        'No failed/partial model is adopted, no optimizer state is reconstructed, and these restarts are not additional test-selected candidates. '
        'Root-owned retirement/cancellation records account for the other unfinished v1 attempts separately.\n\n')
    text += f"Previous freeze SHA256: `{frozen['amendment']['previous_freeze']['sha256']}`. The independent v2 audit verifies this recovery chain before loading saved result arrays.\n"
    path.write_text(text)


def complete(args,frozen):
    audit=c.read(args.audit_receipt);recovery=require_recovery(audit,frozen);c.verify_job(audit['job'])
    result=_BASE_COMPLETE(args,frozen);path=args.package_dir.resolve()/'package_receipt.json';value=c.read(path)
    value.update(version=2,recovery_verification=recovery,previous_package_freeze=frozen['amendment']['previous_freeze'])
    for name,digest in value['source']['sha256'].items():c.require(c.sha(c.ROOT/name)==digest,'V2 summary source changed')
    c.write(path,value);result['receipt']=c.descriptor(path);return result


def install():
    global _INSTALLED
    if _INSTALLED:return
    v2.install();base.source_identity=source_identity;base.report=report;base.complete=complete;_INSTALLED=True


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=('summarize','complete'))
    parser.add_argument('--package-dir',type=Path,required=True);parser.add_argument('--job-name',required=True)
    parser.add_argument('--threads',type=int,choices=(2,),default=2);parser.add_argument('--audit-receipt',type=Path)
    args=parser.parse_args();install();frozen=v2.load_freeze(args.package_dir)
    if args.stage=='complete':c.require(args.audit_receipt is not None,'complete requires --audit-receipt')
    result={'summarize':base.summarize,'complete':complete}[args.stage](args,frozen)
    print(json.dumps(result,indent=2,allow_nan=False),flush=True)


if __name__=='__main__':main()
