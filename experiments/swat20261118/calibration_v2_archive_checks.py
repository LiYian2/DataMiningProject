"""Bounded archival contract checks; no real data, queue or model access."""
from __future__ import annotations
import hashlib
import io
import json
from pathlib import Path
import tarfile
import tempfile
import unittest
from unittest.mock import patch

from . import calibration_v2_archive as a


def put(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    data=value if isinstance(value,bytes) else (json.dumps(value)+'\n').encode();path.write_bytes(data)
    return dict(path=str(path),sha256=hashlib.sha256(data).hexdigest())


class ArchiveChecks(unittest.TestCase):
    def fixture(self,root):
        previous=root/'previous';package=root/'new';rows=[]
        job_path=root/'results/redesign20261118/jobs/old-freeze/receipt.json'
        job=dict(name='old-freeze',status='COMPLETED',exit_code=0,command=['fixture','freeze'],gpu='cpu')
        rows.append(put(job_path,job))
        for name in ('stdout.log','stderr.log'):put(job_path.parent/name,b'fixture log\n')
        put(root/'results/redesign20261118/submissions/old-freeze.json',job)
        prev=put(previous/'freeze.json',dict(job=dict(path=str(job_path))));rows.append(prev)
        rows.append(put(previous/'commands.json',dict(fixture=True)))
        failures=[]
        for i in range(5):
            native=put(previous/f'fits/cell{i}/released/receipt.json',dict(status='FAILED'));rows.append(native)
            outer=put(root/f'results/redesign20261118/jobs/failure{i}/receipt.json',dict(status='FAILED'));rows.append(outer)
            output=put(previous/f'fits/cell{i}/released/validation.jsonl',b'{"fixture":true}\n');rows.append(output)
            bulk=put(previous/f'fits/cell{i}/released/best.pt',b'bulk fixture');rows.append(bulk)
            failures.append(dict(id=f'cell{i}',native=native,outer=outer))
        modes={f'cell{i}':'stable' if i<3 else 'released' for i in range(6)}
        amendment=dict(previous_freeze=prev,selected_modes=modes,score_numerical_failures=failures[:3],label_recording_failures=failures[3:])
        rows.append(put(package/'freeze.json',dict(version=2,amendment=amendment)))
        models=put(package/'model_freeze.json',dict(version=2,previous_weights_loaded_for_fit=False,members=rows[:-1]));rows.append(models)
        final=dict(version=2,artifacts=rows,previous_package_freeze=prev,recovery_verification=dict(status='PASSED',version=2,
            previous_freeze_sha256=prev['sha256'],score_numerical_failures=3,label_recording_failures=2,fresh_fits=6,
            previous_attempts_reused=False,checked_before_result_arrays=True,selected_modes=modes))
        return package,final

    def test_lineage_selection_keeps_bulk_remote(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);package,final=self.fixture(root);original=Path.read_bytes
            def guarded(path):
                self.assertNotEqual(path.suffix,'.pt','No bulk reading allowed');return original(path)
            with patch.object(a.c,'ROOT',root),patch.object(Path,'read_bytes',guarded):
                files,omitted,previous=a.lineage_members(package,final)
            self.assertEqual(len(omitted),5);self.assertEqual(len(files),16)
            self.assertTrue(all(x['sha256'] and x['bytes']==12 for x in omitted))
            self.assertIn('previous/package/freeze.json',files)
            self.assertTrue(all(Path(x[0]).suffix!='.pt' for x in files.values()))

    def test_missing_or_foreign_predecessor_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);package,final=self.fixture(root)
            bad=next(x for x in final['artifacts'] if x['path'].endswith('failure0/receipt.json'));bad['sha256']='0'*64
            with patch.object(a.c,'ROOT',root),self.assertRaisesRegex(ValueError,'required predecessor'):
                a.lineage_members(package,final)

    def test_recovery_boolean_must_be_literal_false(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);package,final=self.fixture(root);final['recovery_verification']['previous_attempts_reused']=0
            with patch.object(a.c,'ROOT',root),self.assertRaisesRegex(ValueError,'recovery verification'):
                a.lineage_members(package,final)

    def test_tampered_small_bytes_and_symlinks_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);p=root/'small.json';row=put(p,b'original');p.write_bytes(b'changed')
            with self.assertRaisesRegex(ValueError,'SHA changed'):a.read_member(p,row['sha256'])
            alias=root/'alias.json';alias.symlink_to(p)
            with self.assertRaisesRegex(ValueError,'symlink'):a.read_member(alias)

    def test_archive_roundtrip_authenticates_all_originals(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);p=root/'prior.json';row=put(p,b'previous original')
            data=b'new original';inventory=dict(files=[dict(relative='package/example.json',remote_path='/fixture/example.json',bytes=len(data),sha256=hashlib.sha256(data).hexdigest())],excluded_bulk_files=[],limits='fixture')
            incoming=io.BytesIO()
            with tarfile.open(fileobj=incoming,mode='w:gz') as stream:
                a.add_bytes(stream,'package/example.json',data)
                a.add_bytes(stream,'archive_inventory.json',json.dumps(inventory).encode())
            output=io.BytesIO();a.merge(incoming,output,{'previous/package/prior.json':(p,row['sha256'])},[],row,dict(fixture=True))
            output.seek(0)
            with tarfile.open(fileobj=output,mode='r:gz') as stream:
                result=json.load(stream.extractfile('archive_inventory.json'))
                self.assertEqual(result['original_file_count'],2);self.assertEqual(result['generated_metadata_files'],1)
                for item in result['files']:
                    value=stream.extractfile(item['relative']).read()
                    self.assertEqual(len(value),item['bytes']);self.assertEqual(hashlib.sha256(value).hexdigest(),item['sha256'])
                self.assertEqual(len(stream.getmembers()),4)


if __name__=='__main__':unittest.main()
