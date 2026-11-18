"""Synthetic metadata regression tests for independent v2 admission only."""
import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from . import audit as a
from . import audit_calibration_v2 as v


def write(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(value));return path


def desc(path):
    path=Path(path).resolve();return dict(path=str(path),sha256=a.Evidence().digest(path))


def fixture(root):
    root=Path(root);old=root/'calibration-v1';new=root/'calibration-v2';old.mkdir();new.mkdir()
    source=root/'fixture_source.txt';source.write_text('synthetic dependency, not production data')
    sources={str(source):desc(source)['sha256']}
    main=write(root/'main.json',dict(status='COMPLETED',final_main_package=True))
    def outer(name,module,stage,package,minute,identity=None,mode=None,failed=False):
        command=['python','-B','-m',module,stage,'--package-dir',str(package),'--threads','2']
        if identity:command+=['--id',identity]
        if mode:command+=['--mode',mode]
        body=dict(name=name,threads=2,status='FAILED' if failed else 'COMPLETED',exit_code=1 if failed else 0,
            command=command,ended_utc=f'2026-11-18T00:{minute:02}:00+00:00')
        path=write(root/'jobs'/f'{name}.json',body)
        return dict(path=str(path),identity=dict(name=name))
    cells=[dict(id=f'calibration-{profile}-{seed}',profile=profile,seed=seed) for profile in ('score','label') for seed in a.SEEDS]
    common=dict(status='FROZEN',scope='swat_independent_normal_calibration_6',spec=dict(gap=2047),cells=cells,
        configs={'score':{'num_epochs':3},'label':{'num_epochs':5}},cache=str(root/'no_arrays'),main_receipt=desc(main),
        cache_sha256={'fixture':'no-real-arrays'},raw_sha256='fixture',data_manifest={'fixture':'metadata-only'})
    previous=dict(common,package=str(old),created_utc='2026-11-18T00:00:00+00:00',source={'sha256':sources},
        job=outer('old-freeze','experiments.swat20261118.calibration_run','freeze',old,1))
    old_path=write(old/'freeze.json',previous)
    old_commands=write(old/'commands.json',dict(freeze=desc(old_path)))
    failures={'score_numerical_failures':[],'label_recording_failures':[]}
    for cell in cells:
        if cell['id']=='calibration-label-4021':continue
        folder=old/'fits'/cell['id']/'released';folder.mkdir(parents=True)
        residual=folder/'best.pt';residual.write_bytes(b'synthetic checkpoint identity only; never loaded')
        error="FloatingPointError('nonfinite mask')" if cell['profile']=='score' else "TypeError('Object of type bool is not JSON serializable')"
        job=outer('failed-'+cell['id'],'experiments.swat20261118.calibration_run','fit',old,2,cell['id'],failed=True)
        native=dict(status='FAILED',scope=common['scope'],stage='fit',cell=cell,freeze_sha256=desc(old_path)['sha256'],
            source_sha256=sources,job=job,error=error,traceback='json.dumps(row, allow_nan=False)',
            output_sha256={'best.pt':desc(residual)['sha256']})
        path=write(folder/'receipt.json',native)
        key='score_numerical_failures' if cell['profile']=='score' else 'label_recording_failures'
        failures[key].append(dict(**cell,error=error,native=desc(path),outer=desc(job['path']),outputs=[desc(residual)]))
    modes={cell['id']:'stable' if cell['profile']=='score' else 'released' for cell in cells}
    amendment=dict(kind='recorder_numpy_bool_to_python_bool',previous_freeze=desc(old_path),patch=v.patch_contract(a.Evidence()),
        fresh_initialization=True,previous_attempts_not_reused=True,scientific_spec_unchanged=True,selected_modes=modes,**failures)
    new_sources=dict(sources)
    for name in ('calibration_v2.py','calibration_v2_checks.py','calibration_v2_protocol.md'):
        relative=f'experiments/swat20261118/{name}';new_sources[relative]=desc(v.ROOT/relative)['sha256']
    frozen=dict(common,version=2,package=str(new),created_utc='2026-11-18T00:03:00+00:00',source={'sha256':new_sources},amendment=amendment,
        job=outer('new-freeze',v.MODULE,'freeze',new,4))
    frozen_path=write(new/'freeze.json',frozen)
    members=[desc(old_path),desc(old_commands),desc(previous['job']['path'])]
    for rows in failures.values():
        for row in rows:members += [row['native'],row['outer'],*row['outputs']]
    selected=[]
    for cell in cells:
        mode=modes[cell['id']];folder=new/'fits'/cell['id']/mode;folder.mkdir(parents=True)
        fit_path=write(folder/'fit.json',dict(cell=cell,mode=mode,seed_function='released fix_random_seed'))
        native=dict(status='COMPLETED',scope=common['scope'],stage='fit',cell=cell,freeze_sha256=desc(frozen_path)['sha256'],
            source_sha256=sources,inputs=[desc(frozen_path)],started_utc='2026-11-18T00:05:00+00:00',
            job=outer('new-'+cell['id'],v.MODULE,'fit',new,6,cell['id'],mode),output_sha256={'fit.json':desc(fit_path)['sha256']})
        write(folder/'receipt.json',native)
        selected.append(dict(**cell,mode=mode,fit_dir=str(folder)))
    write(new/'model_freeze.json',dict(status='FROZEN',version=2,previous_weights_loaded_for_fit=False,members=members,cells=selected))
    write(new/'summary/receipt.json',dict(status='COMPLETED',job=outer('summary',v.SUMMARY_MODULE,'summarize',new,10)))
    return new


class Checks(unittest.TestCase):
    def test_exact_recovery_metadata_without_result_array_reads(self):
        with tempfile.TemporaryDirectory(prefix='swat-v2-audit-fixture-') as temp:
            package=fixture(temp)
            with patch.object(a.Evidence,'array',side_effect=AssertionError('array read during admission')):
                result=v.recovery(package,a.Evidence())
            self.assertEqual((result['score_numerical_failures'],result['label_recording_failures'],result['fresh_fits']),(3,2,6))
            self.assertTrue(result['checked_before_result_arrays']);self.assertFalse(result['previous_attempts_reused'])

    def test_missing_failure_wrong_mode_and_changed_patch_rejected(self):
        for case in ('missing','mode','patch','fresh'):
            with self.subTest(case=case),tempfile.TemporaryDirectory(prefix='swat-v2-audit-fixture-') as temp:
                package=fixture(temp);path=package/'freeze.json';body=a.read(path)
                if case=='missing':body['amendment']['score_numerical_failures'].pop()
                if case=='mode':body['amendment']['selected_modes']['calibration-score-2021']='released'
                if case=='patch':body['amendment']['patch']['after']='selected = True'
                if case=='fresh':body['amendment']['fresh_initialization']=False
                write(path,body)
                with patch.object(a.Evidence,'array',side_effect=AssertionError('premature array read')):
                    with self.assertRaises(ValueError):v.recovery(package,a.Evidence())

    def test_failed_wrapper_and_residual_bytes_are_authenticated(self):
        for kind in ('wrapper','output'):
            with self.subTest(kind=kind),tempfile.TemporaryDirectory(prefix='swat-v2-audit-fixture-') as temp:
                package=fixture(temp);row=a.read(package/'freeze.json')['amendment']['score_numerical_failures'][0]
                path=Path(row['outer']['path'] if kind=='wrapper' else row['outputs'][0]['path']);path.write_text('tampered')
                with self.assertRaisesRegex(ValueError,'SHA mismatch'):v.recovery(package,a.Evidence())

    def test_foreign_fit_cli_old_weights_input_and_incomplete_members_rejected(self):
        for kind in ('cli','old_input','mode','members'):
            with self.subTest(kind=kind),tempfile.TemporaryDirectory(prefix='swat-v2-audit-fixture-') as temp:
                package=fixture(temp);path=package/'fits/calibration-score-2021/stable/receipt.json';receipt=a.read(path)
                if kind=='cli':
                    outer=Path(receipt['job']['path']);body=a.read(outer)
                    body['command'][3]='experiments.swat20261118.calibration_run';write(outer,body)
                elif kind=='old_input':receipt['inputs'].append(a.read(package/'freeze.json')['amendment']['previous_freeze']);write(path,receipt)
                elif kind=='mode':
                    outer=Path(receipt['job']['path']);body=a.read(outer);body['command'][-1]='released';write(outer,body)
                else:
                    path=package/'model_freeze.json';body=a.read(path);body['members'].pop();write(path,body)
                with self.assertRaises(ValueError):v.recovery(package,a.Evidence())


if __name__=='__main__':unittest.main(verbosity=2)
