"""Extend the completed v2 small-original archive with its authenticated v1 lineage.

This read-only consumer changes no result, scientific source or controller.
It writes one gzip tar to stdout; bulk/state payloads stay remote.
"""
from __future__ import annotations
import argparse
import contextlib
import hashlib
import io
import json
from pathlib import Path
import subprocess
import sys
import tarfile
import tempfile
from types import SimpleNamespace

from . import calibration_archive as base
from . import calibration_common as c


def index(rows):
    value={str(c.absolute(x['path'])):x['sha256'] for x in rows}
    c.require(len(value)==len(rows),'Duplicate artifact descriptor')
    return value


def bound_json(path,expected):
    path=Path(path).resolve();c.require(str(path) in expected,'Metadata is not bound by the final package')
    data=read_member(path,expected[str(path)])
    return json.loads(data)


def read_member(path,digest=None):
    path=Path(path);c.require(not path.is_symlink(),'Archive member must not be a symlink')
    before=path.stat();data=path.read_bytes();after=path.stat()
    c.require((before.st_size,before.st_mtime_ns,before.st_ctime_ns)==
        (after.st_size,after.st_mtime_ns,after.st_ctime_ns),'Member changed during capture')
    actual=hashlib.sha256(data).hexdigest()
    c.require(digest is None or actual==digest,f'Archived member SHA changed: {path}')
    return data


def lineage_members(package,final):
    """Select small previous originals without reading retained weights/state."""
    c.require(final.get('version')==2,'Only the complete v2 recovery package is supported')
    expected=index(final['artifacts']);frozen=bound_json(package/'freeze.json',expected)
    models=bound_json(package/'model_freeze.json',expected)
    c.require(frozen.get('version')==models.get('version')==2 and
        models.get('previous_weights_loaded_for_fit') is False,'V2 fresh-fit model barrier missing')
    amendment=frozen['amendment'];previous=amendment['previous_freeze'];previous_path=c.absolute(previous['path'])
    c.require(expected.get(str(previous_path))==previous['sha256'] and
        final.get('previous_package_freeze')==previous,'Previous package identity differs')
    recovery=final.get('recovery_verification',{})
    c.require(recovery.get('status')=='PASSED' and recovery.get('version')==2 and
        recovery.get('previous_freeze_sha256')==previous['sha256'] and
        recovery.get('score_numerical_failures')==3 and recovery.get('label_recording_failures')==2 and
        recovery.get('fresh_fits')==6 and recovery.get('previous_attempts_reused') is False and
        recovery.get('checked_before_result_arrays') is True and
        recovery.get('selected_modes')==amendment['selected_modes'],'Final recovery verification incomplete')
    member_index=index(models['members']);prior=bound_json(previous_path,expected);prior_dir=previous_path.parent
    failed=amendment['score_numerical_failures']+amendment['label_recording_failures']
    c.require(len(failed)==5 and len({x['id'] for x in failed})==5,'Five original failures required')
    required=[previous,dict(path=str(prior_dir/'commands.json'),sha256=expected.get(str(prior_dir/'commands.json')))]
    required += [x[k] for x in failed for k in ('native','outer')]
    prior_outer=c.absolute(prior['job']['path'])
    required += [dict(path=str(prior_outer),sha256=expected.get(str(prior_outer)))]
    for row in required:
        name=str(c.absolute(row['path']))
        c.require(row['sha256'] and member_index.get(name)==expected.get(name)==row['sha256'],
            'Model/final lineage is missing a required predecessor')
    files={};omitted=[]
    for name,digest in sorted(member_index.items()):
        path=Path(name)
        if not path.is_relative_to(prior_dir):continue
        c.require(expected.get(name)==digest,'Lineage differs from final artifact identity')
        c.require(not path.is_symlink(),'Predecessor member must not be a symlink')
        relative='previous/package/'+path.relative_to(prior_dir).as_posix()
        if path.suffix in base.SMALL_SUFFIXES and not base.serialized_state(path):files[relative]=(path,digest)
        else:
            omitted.append(dict(relative=relative,remote_path=name,bytes=path.stat().st_size,sha256=digest,
                reason='Prior bulk/state retained remote; final audit identity, not re-read by archive'))
    # The base archive already includes the five failed outer jobs and submissions.
    job=bound_json(prior_outer,expected)
    c.require(job.get('status')=='COMPLETED' and job.get('exit_code')==0,'Previous freeze wrapper is not completed')
    for filename in ('receipt.json','stdout.log','stderr.log'):
        path=prior_outer.parent/filename
        files[f"previous/jobs/{job['name']}/{filename}"]=(path,expected.get(str(path)))
    submission=c.ROOT/'results/redesign20261118/submissions'/f"{job['name']}.json"
    value=json.loads(read_member(submission,expected.get(str(submission))))
    c.require(value['command']==job['command'] and str(value['gpu'])==str(job['gpu']),
        'Previous freeze submission/wrapper command differs')
    files[f"previous/submissions/{job['name']}.json"]=(submission,expected.get(str(submission)))
    return files,omitted,previous


def add_bytes(tar,relative,data):
    parts=Path(relative).parts
    c.require(not Path(relative).is_absolute() and '..' not in parts,'Unsafe archive member')
    info=tarfile.TarInfo(relative);info.size=len(data);info.mode=0o644
    tar.addfile(info,io.BytesIO(data))


def merge(base_stream,output,files,omitted,previous,source):
    """Preserve base originals and add only authenticated lineage members."""
    base_stream.seek(0)
    with tarfile.open(fileobj=base_stream,mode='r:gz') as incoming, tarfile.open(fileobj=output,mode='w|gz') as outgoing:
        inventory_data=incoming.extractfile('archive_inventory.json').read();inventory=json.loads(inventory_data)
        expected={row['relative']:row for row in inventory['files']};rows=[]
        c.require(set(incoming.getnames())==set(expected)|{'archive_inventory.json'},'Base archive contains unexpected members')
        c.require(not set(expected)&set(files),'Duplicate lineage/base archive name')
        for name,row in sorted(expected.items()):
            member=incoming.getmember(name);c.require(member.isfile(),'Only regular files may be archived')
            data=incoming.extractfile(member).read()
            c.require(len(data)==row['bytes'] and hashlib.sha256(data).hexdigest()==row['sha256'],
                'Base original changed during archive composition')
            add_bytes(outgoing,name,data);rows.append(row)
        for relative,(path,digest) in sorted(files.items()):
            c.require(not base.serialized_state(path),'Serialized state must remain remote')
            data=read_member(path,digest);add_bytes(outgoing,relative,data)
            rows.append(dict(relative=relative,remote_path=str(path),bytes=len(data),sha256=hashlib.sha256(data).hexdigest(),
                native_package_artifact=digest is not None,independently_pinned_envelope=False))
        relative='base_archive_inventory.json';add_bytes(outgoing,relative,inventory_data)
        rows.append(dict(relative=relative,remote_path=None,bytes=len(inventory_data),sha256=hashlib.sha256(inventory_data).hexdigest(),
            generated_metadata=True,native_package_artifact=False,independently_pinned_envelope=False))
        inventory.update(scope='swat_independent_calibration_v2_with_previous_failure_lineage',version=2,
            previous_package_freeze=previous,files=rows,original_file_count=sum(x.get('remote_path') is not None for x in rows),
            original_bytes=sum(x['bytes'] for x in rows if x.get('remote_path') is not None),generated_metadata_files=1,
            excluded_bulk_files=inventory['excluded_bulk_files']+omitted,archive_source=source,
            previous_failed_native_receipts=5,previous_failed_outer_jobs=5,
            limits=inventory['limits']+' Previous failed-fit small originals are included; their bulk/state identities are retained without re-reading payloads. Root-owned administrative retirements/cancellation are separately archived, not reclassified as numerical failures or successful fits.')
        add_bytes(outgoing,'archive_inventory.json',(json.dumps(inventory,indent=2,allow_nan=False)+'\n').encode())


def source_identity():
    commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=c.ROOT,text=True).strip();hashes={}
    for path in (Path(__file__).resolve(),c.HERE/'calibration_v2_archive_checks.py',
        c.HERE/'calibration_v2_archive_protocol.md',Path(base.__file__).resolve()):
        relative=path.relative_to(c.ROOT).as_posix();digest=c.sha(path)
        committed=subprocess.check_output(['git','show',f'{commit}:{relative}'],cwd=c.ROOT)
        c.require(hashlib.sha256(committed).hexdigest()==digest,'Commit archive source before use');hashes[relative]=digest
    return dict(commit=commit,sha256=hashes)


def archive(args):
    source=source_identity()
    # The existing consumer first verifies native final + outer completion + controller acceptance.
    # Small gzip output is spooled; no bulk arrays/checkpoints are copied or deserialized.
    with tempfile.SpooledTemporaryFile(max_size=8*1024*1024) as stream:
        with contextlib.redirect_stdout(SimpleNamespace(buffer=stream)):base.archive(args)
        final_data=read_member(args.package_dir.resolve()/'package_receipt.json',args.expected_package_sha)
        files,omitted,previous=lineage_members(args.package_dir.resolve(),json.loads(final_data))
        merge(stream,sys.stdout.buffer,files,omitted,previous,source)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--package-dir',type=Path,required=True);parser.add_argument('--control-dir',type=Path,required=True)
    parser.add_argument('--expected-package-sha',required=True)
    args=parser.parse_args();c.require(len(args.expected_package_sha)==64,'Expected final SHA256 is required');archive(args)


if __name__=='__main__':main()
