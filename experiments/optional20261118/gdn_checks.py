"""Normal-only CPU fixtures. Temporary outputs are not formal experiment results."""
from __future__ import annotations
import contextlib
import copy
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
import torch
from experiments.relations.gdn_model import check_port
from experiments.redesign20261118.evaluate import report_schedule
from . import gdn_common as c
from . import gdn_core as core
from . import gdn_run as run


def fixture_arrays():
    rng=np.random.default_rng(19018)
    return {r:torch.from_numpy(rng.normal(size=(768,32)).astype(np.float32)) for r in ('train1','train2')}


def fixture_manifest():
    return {'records':{r:{'splits':{'fit':{'segments':[[0,256]]},'validation':{'segments':[[256,512]]},'calibration':{'segments':[[512,768]]}}} for r in ('train1','train2')}}


def fixture_spec():
    return dict(c.SPEC,fixture=True,updates=4,validation_every=2,batch_size=16,inference_batch=128,dim=8,topk=3)


class CausalAndClockChecks(unittest.TestCase):
    def test_author_port_forward_attention_gradients(self):
        torch.set_num_threads(2);result=check_port();self.assertLess(result['parameter_gradient_max_error'],1e-11)

    def test_current_future_targets_and_context_never_enter_history(self):
        values=torch.arange(60*32).reshape(60,32).float();t=torch.tensor([19])
        original=core.histories(values,t);changed=values.clone();changed[19:]+=100000
        self.assertTrue(torch.equal(original,core.histories(changed,t)))
        self.assertTrue(torch.equal(original[0],values[14:19].T))

    def test_segment_and_split_history_boundaries(self):
        rows=core.eligible([(0,12),(30,42)])
        self.assertEqual(rows.tolist(),list(range(5,12))+list(range(35,42)))
        self.assertEqual(core.support([(0,12),(30,42)],length=12,warmup=8).tolist(),[8,9,10,11,38,39,40,41])
        self.assertEqual(len(core.support([(0,12)],length=256)),0)

    def test_robust_smoothing_causal_and_segment_local(self):
        segments=[(0,300),(350,650)];error=np.ones((650,15),np.float32);parameters=dict(median=[0.]*15,iqr=[1.]*15)
        first=core.score_arrays(error,segments,parameters);changed=error.copy();changed[120:300]*=9
        second=core.score_arrays(changed,segments,parameters)
        np.testing.assert_equal(first['ROBUST'][:120],second['ROBUST'][:120])
        self.assertTrue(np.isnan(first['ROBUST'][300:358]).all())
        np.testing.assert_allclose(first['ROBUST'][358:],1/1.01)

    def test_native_and_report_support_are_distinct(self):
        segments=[(0,514)];parameters=dict(median=[0.]*15,iqr=[1.]*15)
        scores=core.score_arrays(np.arange(514,dtype=np.float32)[:,None].repeat(15,1),segments,parameters)
        self.assertEqual(scores['row_index'][0],8)
        for cadence in [128,256]:
            report=core.releases(scores,segments,cadence);expected=report_schedule(segments,256,cadence)
            self.assertEqual(report['q'][0],255);self.assertFalse(report['complete_report'][0])
            self.assertEqual(report['q'].tolist(),[x['available_at'] for x in expected])
            for i,row in enumerate(expected):self.assertEqual(report['score_TIME'][i],float(scores['TIME'][row['emit_start']:row['emit_end_exclusive']].max()))
            self.assertTrue(np.isfinite(report['rank_energy']).all())

    def test_independent_calibration_and_partial_exclusion(self):
        segments={r:[(0,770)] for r in ('train1','train2')};parameters=dict(median=[0.]*15,iqr=[1.]*15);normal={}
        for k,r in enumerate(segments):
            error=np.linspace(.01,2+k,770,dtype=np.float32)[:,None].repeat(15,1);score=core.score_arrays(error,segments[r],parameters)
            normal[r]=(score,{cadence:core.releases(score,segments[r],cadence) for cadence in c.SPEC['cadences']})
        before=core.calibrate(normal,segments);after_input=copy.deepcopy(normal)
        for score,reports in after_input.values():
            for report in reports.values():
                for key in ['score_TIME','score_ROBUST']:report[key][~report['complete_report']]=1e8
        after=core.calibrate(after_input,segments)
        self.assertNotEqual(before['TIME']['point_threshold'],before['ROBUST']['point_threshold'])
        self.assertEqual(before['TIME']['calibration_points'],2*(770-8))
        for form in ['TIME','ROBUST']:
            for cadence in ['128','256']:
                self.assertEqual([x['threshold'] for x in before[form]['reports'][cadence]['operating_points']],[x['threshold'] for x in after[form]['reports'][cadence]['operating_points']])

    def test_reference_support_and_actual_availability_preserved(self):
        with tempfile.TemporaryDirectory() as temp:
            folder=Path(temp);n=600;indices=np.arange(n);availability=np.minimum((indices//256+1)*256-1,n-1)
            np.savez(folder/'train1_calibration_offline.npz',row_index=indices,available_at=availability,energy=np.ones((n,15)))
            for cadence in [128,256]:
                rows=report_schedule([(0,n)],256,cadence);np.savez(folder/f'train1_calibration_R{cadence}.npz',q=np.array([x['available_at'] for x in rows]),score=np.ones(len(rows)))
            reference={'prediction_dir':str(folder),'artifacts':{str(p):c.sha(p) for p in folder.iterdir()}}
            points,available,reports=run.common_reference(reference,'train1','calibration',[(0,n)],n)
            self.assertTrue(np.isnan(points[:8]).all());self.assertEqual(np.flatnonzero(np.isfinite(points)).tolist(),list(range(8,n)))
            self.assertEqual(available[8],255);self.assertNotEqual(available[8],8)

    def test_first_positive_availability_controls_timeliness(self):
        event=dict(record='normal_fixture',attack_id='fixture_interval',start_index=10,end_exclusive=20,label_duration_points=10,direct_scored_targets='P1_FT01Z')
        scores=np.full(30,-1.);scores[11]=1.;native=np.arange(30);window=np.full(30,25)
        self.assertTrue(run.point_events(scores,native,[event])[0]['timely'])
        self.assertFalse(run.point_events(scores,window,[event])[0]['timely'])


class NormalTrainingAndBarrierChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp=tempfile.TemporaryDirectory();cls.folder=Path(cls.temp.name);cls.arrays=fixture_arrays();cls.manifest=fixture_manifest();cls.results={}
        with contextlib.redirect_stdout(io.StringIO()):
            for view in ['B','controller']:
                arrays={r:x[:,:29].clone() if view=='B' else x.clone() for r,x in cls.arrays.items()};cell=dict(id='fixture-'+view,input=view,seed=2021)
                cls.results[view]=core.train_model(arrays,cls.manifest,cell,cls.folder/view,'cpu',fixture_spec())
            cls.results['alternate_validation']=core.train_model({r:x[:,:29].clone() for r,x in cls.arrays.items()},cls.manifest,
                dict(id='fixture-B',input='B',seed=2021),cls.folder/'alternate_validation','cpu',dict(fixture_spec(),validation_every=4))

    @classmethod
    def tearDownClass(cls):cls.temp.cleanup()

    def test_tiny_fixed_budget_and_both_checkpoint_loads(self):
        for view in ['B','controller']:
            result=self.results[view];self.assertEqual(result['updates'],4);self.assertEqual(result['validation_points'],2);self.assertTrue(result['fixture'])
            for choice in c.CHOICES:
                model=core.load_model(self.folder/view/(choice+'.pt'),'cpu')
                error=core.predict_errors(model,self.arrays['train1'][:,:29] if view=='B' else self.arrays['train1'],[(256,512)],fixture_spec())
                self.assertTrue(np.isfinite(error[264:512]).all())

    def test_example_order_paired_across_natural_widths(self):
        self.assertEqual(self.results['B']['eligible_sha256'],self.results['controller']['eligible_sha256'])
        self.assertEqual(self.results['B']['order_sha256'],self.results['controller']['order_sha256'])
        self.assertNotEqual(self.results['B']['parameters'],self.results['controller']['parameters'])

    def test_validation_does_not_change_training_state_or_rng(self):
        left=core.load_model(self.folder/'B/terminal.pt','cpu');right=core.load_model(self.folder/'alternate_validation/terminal.pt','cpu')
        self.assertEqual(core.tensor_digest(left),core.tensor_digest(right))

    def test_fixture_cannot_be_formal_freeze(self):
        folder=self.folder/'fake-package';folder.mkdir();c.write(folder/'freeze.json',dict(status='FROZEN',scope=c.SCOPE,fixture=True))
        with self.assertRaisesRegex(ValueError,'formal GDN freeze'):c.load_freeze(folder)

    def test_missing_six_member_barrier_rejected_before_test_read(self):
        folder=self.folder/'missing-members';folder.mkdir();c.write(folder/'freeze.json',{'test':'fixture'})
        c.write(folder/'attack_freeze.json',dict(status='FROZEN',scope=c.SCOPE,all_six_fits_and_both_choices_normal_complete=True,
            freeze_sha256=c.sha(folder/'freeze.json'),source_sha256={},members=[],normal_sha256={}))
        frozen={'package':str(folder),'source_sha256':{},'cells':c.cells()}
        with self.assertRaisesRegex(ValueError,'omits a fit'):run.attack_gate(frozen)

    def test_evaluation_barrier_precedes_label_or_event_load(self):
        with patch.object(run,'predictions_barrier',side_effect=ValueError('fixture missing prediction')),patch.object(run,'load_manifest') as load:
            with self.assertRaisesRegex(ValueError,'missing prediction'):run.evaluate_body(self.folder,{})
            load.assert_not_called()

    def test_complete_normal_fit_calibration_smoke(self):
        folder=self.folder/'normal-integration';data={r:torch.randn(1280,29) for r in ('train1','train2','train3','train4')}
        manifest={'records':{r:{'rows':1280,'splits':({'fit':{'segments':[[0,256]]},'validation':{'segments':[[256,768]]},'calibration':{'segments':[[768,1280]]}} if r in ('train1','train2') else {'evaluation':{'segments':[[0,1280]]}})} for r in data}}
        reference_folder=self.folder/'reference-normal';reference_folder.mkdir();reference={'id':'fixture-reference','prediction_dir':str(reference_folder),'artifacts':{}}
        for record in ('train1','train2'):
            rows=np.arange(768,1280);np.savez(reference_folder/f'{record}_calibration_offline.npz',row_index=rows,available_at=np.minimum((rows//256+1)*256-1,1279),energy=np.ones((len(rows),15)))
            for cadence in [128,256]:
                schedule=report_schedule([(768,1280)],256,cadence);value={name:np.asarray([r[name] for r in schedule]) for name in ('segment_id','emit_start','emit_end_exclusive','complete_report','partial_kind')}
                value.update(q=np.asarray([r['available_at'] for r in schedule]),score=np.ones(len(schedule)));np.savez(reference_folder/f'{record}_calibration_R{cadence}.npz',**value)
        reference['artifacts']={str(p):c.sha(p) for p in reference_folder.iterdir()}
        frozen={'data_dir':'unused-normal-fixture','references':{'fixture-B':{choice:reference for choice in c.CHOICES}}};cell={'id':'fixture-B','input':'B','seed':2021};original=core.train_model
        def loader(data_dir,unused,record,view,device):
            return data[record],np.arange(1280).astype('datetime64[s]').astype('datetime64[ns]')
        with patch.object(run,'load_manifest',return_value=manifest),patch.object(core,'load_record',side_effect=loader),patch.object(core,'train_model',side_effect=lambda arrays,m,cell,out,device:original(arrays,m,cell,out,device,fixture_spec())),contextlib.redirect_stdout(io.StringIO()):
            result=run.fit_body(folder,frozen,cell,'cpu')
        self.assertTrue(result['normal_products_complete'])
        for choice in c.CHOICES:
            calibration=c.read(folder/choice/'calibration.json')
            self.assertEqual(set(calibration['scores']),{'TIME','ROBUST','CATCH_TIME'})
            self.assertEqual({x['calibration_points'] for x in calibration['scores'].values()},{1008})
            self.assertTrue((folder/choice/'train4_evaluation_points.npz').exists())
            self.assertFalse(any('test1' in p.name or 'test2' in p.name for p in folder.rglob('*')))

    def test_compute_wrapper_requires_real_direct_parent(self):
        root=self.folder/'wrapper';p=root/'results/redesign20261118/jobs/fixture/receipt.json';p.parent.mkdir(parents=True)
        c.write(p,dict(status='RUNNING',pid=-100,threads=2))
        with patch.object(c,'ROOT',root):
            with self.assertRaisesRegex(ValueError,'direct child'):c.wrapper_guard('fixture','cpu')


if __name__=='__main__':unittest.main(verbosity=2)
