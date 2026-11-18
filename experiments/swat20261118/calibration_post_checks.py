"""Analytic checks for downstream plan and descriptive consumer; no submissions."""
from __future__ import annotations
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from . import calibration_common as c
from . import calibration_post as p
from . import calibration_summary as s


class PostChecks(unittest.TestCase):
    def test_three_seed_summary_preserves_negative_null_and_sample_sd(self):
        rows=[dict(profile='fixture',seed=seed,score=value,unavailable=None) for seed,value in zip(c.SEEDS,(-2.,0.,1.))]
        summaries=s.summaries(rows,('profile',),('score','unavailable'))
        self.assertAlmostEqual(summaries[0]['mean'],-1/3)
        self.assertAlmostEqual(summaries[0]['sample_sd'],np.std([-2.,0.,1.],ddof=1))
        self.assertEqual(summaries[1]['available'],0);self.assertEqual(summaries[1]['unavailable'],3)
        self.assertIsNone(summaries[1]['mean']);self.assertIsNone(summaries[1]['sample_sd'])
        with self.assertRaises(ValueError):s.summaries(rows[:2],('profile',),('score',))

    def test_raw_csv_preserves_null_without_substituting_zero(self):
        with tempfile.TemporaryDirectory() as temp:
            path=Path(temp)/'fixture.csv';s.write_csv(path,[dict(id='fixture',value=None,negative=-.01)])
            self.assertIn('fixture,,-0.01',path.read_text())

    def test_downstream_plan_has_no_fits_and_balances_six_per_stage(self):
        with tempfile.TemporaryDirectory() as temp:
            package=Path(temp);(package/'freeze.json').write_text('{}\n')
            frozen=dict(package=str(package),cells=c.cells());commands=[];python=str(c.ROOT/'.venv/bin/python')
            for stage in ('fit','calibrate','evaluate'):
                for cell in c.cells():
                    name=f"swat-{cell['id']}-{stage}-v1"
                    commands.append(dict(stage=stage,id=cell['id'],job_name=name,
                        command=[python,'-B','-m',c.MODULE,stage,'--package-dir',str(package),'--id',cell['id'],'--job-name',name,'--threads','2']))
            for stage in ('freeze-models','freeze-tests'):
                name=f'swat-calibration-{stage}-v1'
                commands.append(dict(stage=stage,job_name=name,
                    command=[python,'-B','-m',c.MODULE,stage,'--package-dir',str(package),'--job-name',name,'--threads','2']))
            bundle=dict(freeze=c.descriptor(package/'freeze.json'),commands=commands)
            plan=p.post_plan(frozen,bundle)
            self.assertEqual(len(plan),17);self.assertNotIn('fit',{x['stage'] for x in plan})
            for stage in ('calibrate','evaluate'):
                self.assertEqual([x['gpu'] for x in plan if x['stage']==stage],['0','1','0','1','0','1'])
            self.assertEqual([x['stage'] for x in plan[-3:]],['summarize','audit','complete'])
            self.assertTrue(all(x['gpu']=='cpu' for x in plan[-3:]))
            commands[0]['command'][0]='wrong'
            # Fit commands are deliberately not copied or resubmitted downstream.
            self.assertEqual(len(p.post_plan(frozen,bundle)),17)
            next(x for x in commands if x['stage']=='calibrate')['command'][0]='wrong'
            with self.assertRaises(ValueError):p.post_plan(frozen,bundle)

    def test_outer_not_accepted_while_running_or_failed(self):
        with tempfile.TemporaryDirectory() as temp:
            path=Path(temp)/'receipt.json';self.assertEqual(p.outer_state(path),'PENDING')
            c.write(path,dict(status='RUNNING'));self.assertEqual(p.outer_state(path),'RUNNING')
            for status,exit_code in [('FAILED',1),('COMPLETED',1)]:
                c.write(path,dict(status=status,exit_code=exit_code))
                with self.assertRaises(RuntimeError):p.outer_state(path)
            c.write(path,dict(status='COMPLETED',exit_code=0));self.assertEqual(p.outer_state(path),'COMPLETED')

    def test_immutable_admin_intent_never_overwrites(self):
        with tempfile.TemporaryDirectory() as temp:
            path=Path(temp)/'intent.json';p.immutable(path,dict(stage='fixture'))
            before=path.read_bytes();p.immutable(path,dict(stage='fixture'));self.assertEqual(path.read_bytes(),before)
            with self.assertRaises(ValueError):p.immutable(path,dict(stage='different'))
            self.assertEqual(path.read_bytes(),before)

    def test_submission_matches_actual_wrapper_command_and_card(self):
        job=dict(identity=dict(name='fixture',command=['python','fixture.py'],gpu='1'))
        with patch.object(c,'read',return_value=dict(command=['python','fixture.py'],gpu=1)), patch.object(c,'descriptor',return_value={'fixture':True}):
            self.assertEqual(s.submission_for(job),{'fixture':True})
        for value in (dict(command=['python','different.py'],gpu=1),dict(command=['python','fixture.py'],gpu=0)):
            with patch.object(c,'read',return_value=value):
                with self.assertRaises(ValueError):s.submission_for(job)

    def test_tagged_fixture_figures_render_without_result_inputs(self):
        point=[];history=[];fits=[]
        for profile in ('score','label'):
            for i,seed in enumerate(c.SEEDS):
                for support in ('native_full_windows','common_prefix'):
                    for q in (.99,.97):
                        point.append(dict(profile=profile,seed=seed,support=support,quantile=q,
                            average_precision=.1+.1*i,roc_auc=.5+.1*i,f1=.02+.02*i,
                            affiliation_f1=None if i==0 else .5+.1*i,normal_labeled_test_fpr=.1+.1*i))
                for epoch in range(1,4):history.append(dict(profile=profile,seed=seed,epoch=epoch,validation_mse=1/(epoch+i+1)))
                fits.append(dict(profile=profile,seed=seed,best_epoch=3,best_validation_mse=1/(4+i)))
        with tempfile.TemporaryDirectory(prefix='swat-calibration-software-fixture-') as temp:
            folder=Path(temp);s.figures(dict(point_metrics=point,training=history,fit_identities=fits),folder,fixture=True)
            for name in ('calibration_results','calibration_learning_curves'):
                for suffix in ('png','pdf'):self.assertGreater((folder/f'{name}.{suffix}').stat().st_size,1000)

    def test_summary_artifact_tamper_and_incomplete_wrapper_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            package=Path(temp);folder=package/'summary';folder.mkdir();(package/'freeze.json').write_text('{}\n')
            (folder/'data.csv').write_text('fixture\n');job=package/'job.json'
            c.write(job,dict(status='RUNNING',name='fixture'))
            receipt=dict(status='COMPLETED',scope=s.SUMMARY_SCOPE,producer_freeze_sha256=c.sha(package/'freeze.json'),
                source=dict(sha256={}),inputs=[],output_sha256={'data.csv':c.sha(folder/'data.csv')},
                job=dict(path=str(job),identity=dict(name='fixture')))
            c.write(folder/'receipt.json',receipt)
            with self.assertRaises(ValueError):s.verify_summary(package,{})
            c.write(job,dict(status='COMPLETED',exit_code=0,name='fixture'));s.verify_summary(package,{})
            (folder/'data.csv').write_text('tampered\n')
            with self.assertRaises(ValueError):s.verify_summary(package,{})


if __name__=='__main__':unittest.main(verbosity=2)
