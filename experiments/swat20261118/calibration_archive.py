"""Read-only byte-authenticated small-original archive after final three-level acceptance.

Writes a gzip tar stream to stdout. It never reads score/weight values, changes
results or submits jobs. Arrays, checkpoints, RNG states and serialized scalers remain remote with SHA descriptors.
"""
from __future__ import annotations
import argparse
import hashlib
import io
import json
from pathlib import Path
import sys
import tarfile

from . import calibration_common as c

SMALL_SUFFIXES={'.json','.jsonl','.csv','.md','.png','.pdf','.log'}
SERIALIZED_SUFFIXES={'.pkl','.pickle'}
SERIALIZED_NAMES={'scaler_parameters.json'}


def serialized_state(path):
    return path.suffix in SERIALIZED_SUFFIXES or path.name in SERIALIZED_NAMES


def package_members(package,expected):
    """Select original small files; serialized scalers are remote metadata only."""
    files={};omitted=[]
    for path in sorted(package.rglob('*')):
        c.require(not path.is_symlink(),'Scientific package must not contain symlinks')
        if not path.is_file():continue
        relative='package/'+path.relative_to(package).as_posix()
        if path.suffix in SMALL_SUFFIXES and not serialized_state(path):files[relative]=path
        else:
            c.require(str(path) in expected,'Retained remote file lacks final package identity')
            kind='Serialized scaler/state' if serialized_state(path) else 'Bulk array/checkpoint/RNG'
            omitted.append(dict(relative=relative,remote_path=str(path),bytes=path.stat().st_size,
                sha256=expected[str(path)],reason=kind+' retained remote; identity verified at controller completion'))
    return files,omitted


def archive(args):
    package=args.package_dir.resolve();control=args.control_dir.resolve()
    receipt_path=package/'package_receipt.json'
    c.require(c.sha(receipt_path)==args.expected_package_sha,'Final package SHA differs from the observed completion')
    final=c.read(receipt_path)
    c.require(final.get('status')=='COMPLETED' and final.get('final_calibration_package') is True
        and final.get('scope')=='complete_swat_independent_calibration_package' and final.get('formal_fits')==6,
        'Not the complete six-fit independent-calibration package')
    c.verify_job(final['complete_job'])
    accepted_path=control/'completion_acceptance.json';accepted=c.read(accepted_path)
    c.require(accepted.get('status')=='COMPLETED' and accepted.get('scope')=='swat_calibration_downstream_controller_acceptance'
        and accepted.get('package_receipt')==c.descriptor(receipt_path),'Controller completion does not bind this package')
    c.require(c.read(control/'status.json').get('status')=='COMPLETED','Administrative controller still active or failed')
    for name,digest in accepted['source_sha256'].items():c.require(c.sha(c.absolute(name))==digest,'Downstream source changed since completion')
    expected={str(c.absolute(row['path'])):row['sha256'] for row in final['artifacts']}
    c.require(len(expected)==len(final['artifacts']),'Duplicate final artifact identity')
    envelopes={str(receipt_path):args.expected_package_sha,str(accepted_path):c.sha(accepted_path)}
    files,omitted=package_members(package,expected)
    for path in sorted(control.rglob('*')):
        c.require(not path.is_symlink(),'Controller evidence must not contain symlinks')
        if path.is_file() and path.name!='controller.lock':files['control/'+path.relative_to(control).as_posix()]=path
    job_paths=[c.verify_descriptor(row) for row in accepted['wrapper_receipts']]
    job_paths.append(c.verify_descriptor(accepted['initial_freeze_job']))
    failed_jobs=[]
    for row in accepted.get('preserved_failed_attempts',[]):
        path=c.verify_descriptor(row)
        if path.is_relative_to(c.ROOT/'results/redesign20261118/jobs'):failed_jobs.append(path)
    c.require(len(job_paths)==24 and len(set(job_paths))==24,'Expected exactly24 successful pipeline wrappers')
    for path in job_paths+failed_jobs:
        job=c.read(path)
        c.require(job.get('status')==('FAILED' if path in failed_jobs else 'COMPLETED'), 'Unexpected job terminal status')
        c.require(job.get('exit_code')!=0 if path in failed_jobs else job.get('exit_code')==0,'Wrong job exit status')
        name=job['name']
        for filename in ('receipt.json','stdout.log','stderr.log'):files[f'jobs/{name}/{filename}']=path.parent/filename
        ledger=c.ROOT/'results/redesign20261118/submissions'/f'{name}.json';submission=c.read(ledger)
        c.require(submission['command']==job['command'] and str(submission['gpu'])==str(job['gpu']), 'Submission/wrapper identity mismatch')
        files[f'submissions/{name}.json']=ledger
    rows=[]
    with tarfile.open(fileobj=sys.stdout.buffer,mode='w|gz') as tar:
        for relative,path in sorted(files.items()):
            c.require(not serialized_state(path),'Serialized scaler/state must remain remote')
            before=path.stat();data=path.read_bytes();after=path.stat()
            c.require((before.st_size,before.st_mtime_ns,before.st_ctime_ns)==
                (after.st_size,after.st_mtime_ns,after.st_ctime_ns),'Evidence changed during capture')
            digest=hashlib.sha256(data).hexdigest()
            if str(path) in expected:c.require(digest==expected[str(path)],f'Archived native member changed: {path}')
            if str(path) in envelopes:c.require(digest==envelopes[str(path)],f'Pinned envelope changed: {path}')
            info=tarfile.TarInfo(relative);info.size=len(data);info.mode=0o644;info.mtime=int(before.st_mtime)
            tar.addfile(info,io.BytesIO(data))
            rows.append(dict(relative=relative,remote_path=str(path),bytes=len(data),sha256=digest,
                native_package_artifact=str(path) in expected,independently_pinned_envelope=str(path) in envelopes))
        inventory=dict(status='VERIFIED_SMALL_ORIGINALS',scope='swat_independent_calibration_6',captured_utc=c.utc(),
            package_receipt_sha256=args.expected_package_sha,controller_acceptance_sha256=c.sha(accepted_path),
            original_file_count=len(rows),original_bytes=sum(x['bytes'] for x in rows),files=rows,
            excluded_bulk_files=omitted,completed_pipeline_jobs=24,preserved_failed_jobs=len(failed_jobs),
            archive_source=dict(path=str(Path(__file__).resolve()),sha256=c.sha(__file__)),
            limits='Small original bytes rehashed while copying. Bulk data/weights/RNG and serialized scalers remain remote and are not re-read here; their recorded final identities were verified at controller completion. No added experiment or measurement.')
        data=(json.dumps(inventory,indent=2,allow_nan=False)+'\n').encode()
        info=tarfile.TarInfo('archive_inventory.json');info.size=len(data);info.mode=0o644
        tar.addfile(info,io.BytesIO(data))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--package-dir',type=Path,required=True);parser.add_argument('--control-dir',type=Path,required=True)
    parser.add_argument('--expected-package-sha',required=True)
    args=parser.parse_args();c.require(len(args.expected_package_sha)==64,'Expected SHA256 required');archive(args)


if __name__=='__main__':main()
