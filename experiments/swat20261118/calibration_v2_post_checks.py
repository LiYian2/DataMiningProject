"""V2 consumer/controller metadata fixtures; no result arrays, models or queue use."""
import copy
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from . import calibration_common as c
from . import calibration_post as old
from . import calibration_v2 as v2
from . import calibration_v2_post as post
from . import calibration_v2_summary as summary


def frozen_fixture(package):
    return dict(version=2,package=str(package),cells=c.cells(),amendment=dict(previous_freeze={'sha256':'a'*64},
        selected_modes={x['id']:('stable' if x['profile']=='score' else 'released') for x in c.cells()}))


def audit_fixture(frozen):
    return dict(recovery_verification=summary.expected_recovery(frozen),job=dict(identity=dict(command=[
        '/fixture/python','-B','-m',summary.AUDIT_MODULE,'--package-dir',frozen['package']]),path='/fixture/job.json'))


class PostChecks(unittest.TestCase):
    def test_exact_seventeen_v2_jobs_and_real_audit_cli(self):
        with tempfile.TemporaryDirectory() as directory:
            package=Path(directory).resolve();c.write(package/'freeze.json',{'fixture':True});frozen=frozen_fixture(package)
            python=str(c.ROOT/'.venv/bin/python');commands=[]
            for stage in ('fit','calibrate','evaluate','freeze-models','freeze-tests'):
                for cell in c.cells() if stage in ('fit','calibrate','evaluate') else [None]:
                    name=f"swat-{cell['id']}-{stage}-v2" if cell else f'swat-calibration-{stage}-v2'
                    row=dict(stage=stage,job_name=name,command=[python,'-B','-m',v2.MODULE,stage,
                        '--package-dir',str(package),'--job-name',name,'--threads','2'])
                    if cell:row.update(id=cell['id']);row['command'] += ['--id',cell['id']]
                    commands.append(row)
            bundle=dict(freeze=c.descriptor(package/'freeze.json'),commands=commands);original=copy.deepcopy(bundle)
            with patch.object(c,'MODULE',v2.MODULE):plan=post.post_plan(frozen,bundle)
            self.assertEqual(bundle,original);self.assertEqual(len(plan),17);self.assertEqual(len({x['name'] for x in plan}),17)
            self.assertFalse(any(x['stage']=='fit' or not x['name'].endswith('-v2') for x in plan))
            for stage in ('calibrate','evaluate'):
                self.assertEqual([x['gpu'] for x in plan if x['stage']==stage],['0','1','0','1','0','1'])
            audit=next(x for x in plan if x['stage']=='audit')
            self.assertEqual(audit['command'][1:5],['-B','-m',summary.AUDIT_MODULE,'--package-dir'])
            for task in plan:
                self.assertEqual(task['command'][task['command'].index('--job-name')+1],task['name'])
                if task['stage'] in ('summarize','complete'):self.assertEqual(task['command'][3],summary.MODULE)

    def test_recovery_receipt_is_complete_and_version_specific(self):
        frozen=frozen_fixture(Path('/fixture/package'));value=audit_fixture(frozen)
        self.assertEqual(summary.require_recovery(value,frozen),summary.expected_recovery(frozen))
        for key,replacement in [('version',1),('score_numerical_failures',2),('fresh_fits',5),
                                ('previous_attempts_reused',True),('checked_before_result_arrays',False),
                                ('previous_attempts_reused',0)]:
            changed=copy.deepcopy(value);changed['recovery_verification'][key]=replacement
            with self.subTest(key=key,value=replacement),self.assertRaises(ValueError):summary.require_recovery(changed,frozen)
        for module in ('experiments.swat20261118.audit',summary.MODULE):
            changed=copy.deepcopy(value);changed['job']['identity']['command'][3]=module
            with self.assertRaisesRegex(ValueError,'exact v2 module'):summary.require_recovery(changed,frozen)
        changed=copy.deepcopy(value);changed['job']['identity']['command'][-1]='/fixture/other'
        with self.assertRaisesRegex(ValueError,'another package'):summary.require_recovery(changed,frozen)

    def test_running_audit_wrapper_blocks_before_base_assembly(self):
        frozen=frozen_fixture(Path('/fixture/package'));value=audit_fixture(frozen)
        with (patch.object(c,'read',return_value=value),
              patch.object(c,'verify_job',side_effect=ValueError('outer incomplete')),
              patch.object(summary,'_BASE_COMPLETE',side_effect=AssertionError('must not collect results'))):
            with self.assertRaisesRegex(ValueError,'outer incomplete'):
                summary.complete(SimpleNamespace(audit_receipt=Path('/fixture/audit.json')),frozen)

    def test_v2_model_and_final_native_contracts_are_enforced(self):
        instance=object.__new__(post.Controller);instance.frozen=frozen_fixture(Path('/fixture/package'))
        for stage,value in [('freeze-models',{'version':1,'previous_weights_loaded_for_fit':False}),
                            ('freeze-models',{'version':2,'previous_weights_loaded_for_fit':True}),
                            ('complete',{'version':2,'recovery_verification':{}})]:
            with patch.object(old.Controller,'verify_native',return_value=value),self.assertRaises(ValueError):
                instance.verify_native({'stage':stage})

    def test_report_retains_raw_text_and_honest_restart_note(self):
        with tempfile.TemporaryDirectory() as directory:
            folder=Path(directory);frozen=frozen_fixture(folder)
            original='fixture AP=-0.001; unavailable=None; no test-driven configuration choice or repeated fitting is performed.\n'
            with patch.object(summary,'_BASE_REPORT',side_effect=lambda a,b,p:(p/'RESULTS.md').write_text(original)):
                summary.report({},frozen,folder)
            text=(folder/'RESULTS.md').read_text()
            self.assertIn('fixture AP=-0.001; unavailable=None;',text)
            self.assertIn('restarted only for the documented recorder correction',text)
            self.assertIn('No failed/partial model is adopted',text)


if __name__=='__main__':unittest.main(verbosity=2)
