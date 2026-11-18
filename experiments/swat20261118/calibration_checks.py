"""Bounded software/normal-only fixtures; zero formal fits or real SWaT reads."""
from __future__ import annotations
import hashlib
import importlib
import json
import os
from pathlib import Path
import tempfile
import sys
from types import ModuleType
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch

from . import calibration_common as c
from . import calibration_run as r


class ContractChecks(unittest.TestCase):
    def test_six_identities_and_released_profile_differences(self):
        self.assertEqual(len(c.cells()), 6)
        self.assertEqual(len({x['id'] for x in c.cells()}), 6)
        score, label = c.config_for('score'), c.config_for('label')
        self.assertEqual((score['seq_len'], score['batch_size'], score['num_epochs'], score['n_heads'], score['auxi_lambda'], score['score_lambda']), (2048,32,3,2,0,0))
        self.assertEqual((label['seq_len'], label['batch_size'], label['num_epochs'], label['n_heads'], label['auxi_lambda'], label['score_lambda']), (192,64,5,16,.005,.05))
        self.assertNotEqual(score, label)

    def test_role_boundaries_and_nonoverlap_support(self):
        self.assertEqual(c.SPEC['fit'], [0,297000]); self.assertEqual(c.SPEC['validation'], [299047,396000])
        self.assertEqual(c.SPEC['calibration'], [398047,495000])
        self.assertEqual(c.SPEC['validation'][0]-c.SPEC['fit'][1], 2047)
        self.assertEqual(c.SPEC['calibration'][0]-c.SPEC['validation'][1], 2047)
        for bounds,L,used,tail in [([398047,495000],2048,96256,697),([398047,495000],192,96768,185),
                                 ([495000,944919],2048,448512,1407),([495000,944919],192,449856,63)]:
            s=r.support(*bounds,L); self.assertEqual((s['scored_points'],s['unscored_tail_points']),(used,tail))
            self.assertEqual(s['windows']*L,used);self.assertFalse(s['padding'])

    def test_quantiles_linear_strict_and_ties(self):
        values=np.array([0.,0.,1.,1.,3.,9.],dtype=np.float32)
        for row in r.thresholds(values):
            expected=float(np.quantile(values.astype(np.float64),row['quantile'],method='linear'))
            self.assertEqual(row['threshold'],expected)
            self.assertEqual(row['exceeded'],int(np.sum(values>expected)))
        self.assertTrue(all(x['exceeded']==0 for x in r.thresholds(np.ones(50))))
        with self.assertRaises(ValueError):r.thresholds(np.array([0,np.nan]))

    def test_float32_neighbor_quantile_comparison_promotes_to_float64(self):
        x=np.array([1.,np.nextafter(np.float32(1),np.float32(2))],dtype=np.float32)
        op=r.thresholds(x)[0]
        self.assertEqual(op['exceeded'],1)
        np.testing.assert_array_equal(r.threshold_decisions(x,op['threshold']),[False,True])
        events=r.label_run_rows(np.array([0,1]),x,[op],dict(id='fixture'),0)
        self.assertTrue(events[0]['detected']);self.assertEqual(events[0]['first_positive_index'],1)

    def test_tail_positive_population_is_not_truncated(self):
        labels=np.zeros(13,dtype=np.uint8);labels[2:4]=1;labels[10:13]=1
        op=[dict(quantile=.99,primary=True,threshold=1.)]
        rows=r.label_run_rows(labels,np.full(8,2.),op,dict(id='fixture'),100)
        self.assertEqual(len(rows),2);self.assertTrue(rows[0]['detected'])
        self.assertEqual((rows[1]['scored_points'],rows[1]['coverage'],rows[1]['detected'],rows[1]['first_positive_index']),(0,0.,False,None))
        self.assertEqual((rows[1]['start_index'],rows[1]['end_exclusive']),(110,113))
        labels[:]=0;labels[6:11]=1
        partial=r.label_run_rows(labels,np.full(8,2.),op,dict(id='fixture'),0)[0]
        self.assertEqual((partial['scored_points'],partial['duration_points'],partial['unscored_tail_points']),(2,5,3))

    def test_input_tamper_rejected_despite_same_metadata(self):
        with tempfile.TemporaryDirectory() as temp:
            p=Path(temp)/'features.npy';p.write_bytes(b'original')
            desc=c.descriptor(p);c.verify_descriptor(desc);p.write_bytes(b'changed!')
            with self.assertRaises(ValueError):c.verify_descriptor(desc)

    def test_wrapper_running_failed_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            p=Path(temp)/'job.json'
            for status,exit_code in [('RUNNING',None),('FAILED',1)]:
                c.write(p,dict(status=status,exit_code=exit_code,name='fixture'))
                with self.assertRaises(ValueError):c.verify_job(dict(path=str(p),identity={'name':'fixture'}))
            c.write(p,dict(status='COMPLETED',exit_code=0,name='fixture'))
            self.assertEqual(c.verify_job(dict(path=str(p),identity={'name':'fixture'})),c.descriptor(p))
            with self.assertRaises(ValueError):c.verify_job(dict(path=str(p),identity={'name':'wrong'}))

    def test_direct_child_guard_rejects_shell_or_wrong_parent(self):
        with patch.object(c,'read',return_value=dict(status='RUNNING',name='fixture',pid=os.getppid()+1,threads=2)):
            with self.assertRaises(ValueError):c.wrapper_guard('fixture','cpu')

    def test_native_output_tamper_and_foreign_freeze_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            p=Path(temp);(p/'freeze.json').write_text('{}\n');(p/'scores.npy').write_bytes(b'fixture')
            frozen={'package':str(p),'source':{'sha256':{'fixture':'abc'}}}
            body=dict(status='COMPLETED',scope=c.SCOPE,stage='calibrate',cell={'id':'fixture'},
                freeze_sha256=c.sha(p/'freeze.json'),source_sha256=frozen['source']['sha256'],
                output_sha256={'scores.npy':c.sha(p/'scores.npy')},inputs=[])
            c.write(p/'receipt.json',body);c.verify_receipt(p/'receipt.json',frozen,'calibrate',{'id':'fixture'},jobs=False)
            (p/'scores.npy').write_bytes(b'edited!')
            with self.assertRaises(ValueError):c.verify_receipt(p/'receipt.json',frozen,'calibrate',{'id':'fixture'},jobs=False)
            (p/'scores.npy').write_bytes(b'fixture');body['freeze_sha256']='0'*64;c.write(p/'receipt.json',body)
            with self.assertRaises(ValueError):c.verify_receipt(p/'receipt.json',frozen,'calibrate',{'id':'fixture'},jobs=False)

    def test_incomplete_model_registry_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            p=Path(temp);(p/'freeze.json').write_text('{}\n')
            frozen={'package':str(p),'source':{'sha256':{}}}
            c.write(p/'model_freeze.json',dict(status='FROZEN',scope=c.SCOPE,stage='models',
                freeze_sha256=c.sha(p/'freeze.json'),source_sha256={},cells=c.cells()[:5],members=[]))
            with self.assertRaises(ValueError):c.metadata(p/'model_freeze.json',frozen,'models')

    def test_only_final_main_receipt_passes_semantic_gate(self):
        with tempfile.TemporaryDirectory() as temp:
            p=Path(temp)/'main.json'
            for status,scope,flag in [('RUNNING','complete_main_package',True),('COMPLETED','industrial_inference_evaluation',False),('COMPLETED','complete_main_package',False)]:
                c.write(p,dict(status=status,scope=scope,final_main_package=flag,artifacts=[dict(path='fixture',sha256='0'*64)]))
                with self.assertRaises(ValueError):c.final_main(p)


class NativeNormalChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from experiments.redesign20261118 import official
        # The local fixture isolates CATCH from unrelated forecast-model imports
        # in this package initializer. The actual timefeatures.py, utils.py and
        # CATCH implementation are loaded unchanged. Formal jobs use full uv env.
        for name, unused_dependency, relative in [
            ('ts_benchmark.baselines.time_series_library','reformer_pytorch','baselines/time_series_library'),
            ('ts_benchmark.evaluation.metrics','statsmodels','evaluation/metrics')]:
            if importlib.util.find_spec(unused_dependency) is None and name not in sys.modules:
                namespace=ModuleType(name)
                namespace.__path__=[str(c.ROOT/'CATCH/ts_benchmark'/relative)]
                namespace.__package__=name
                sys.modules[name]=namespace
        cls.module=official.module_for('released')
        torch.set_num_threads(2)

    def test_last_exact_tie_matches_released_early_stopping(self):
        module=self.module;original=module.EarlyStopping
        with tempfile.TemporaryDirectory() as temp:
            folder=Path(temp);model=torch.nn.Linear(2,2)
            with r.training_adapter(module,folder,[0,2],[3,5],5) as audit:
                stop=module.EarlyStopping(patience=3)
                stop(1.,model);stop(.5,model);stop(.5,model)
                self.assertEqual(audit['best_epoch'],3)
                self.assertEqual([x['selected'] for x in audit['history']],[True,True,True])
            self.assertIs(module.EarlyStopping,original)

    def test_adapter_restores_module_after_failure_and_excludes_gap(self):
        module=self.module;original=module.train_val_split
        frame=pd.DataFrame({'x':np.arange(10)})
        with tempfile.TemporaryDirectory() as temp:
            try:
                with r.training_adapter(module,Path(temp),[0,5],[7,10],10):
                    a,b=module.train_val_split(frame,.8,None)
                    self.assertEqual(a.x.tolist(),[0,1,2,3,4]);self.assertEqual(b.x.tolist(),[7,8,9])
                    raise RuntimeError('fixture')
            except RuntimeError:pass
            self.assertIs(module.train_val_split,original)

    def test_real_normal_loop_adapter_preserves_weights_rng_and_fit_scaler(self):
        from ts_benchmark.utils.random_utils import fix_random_seed
        module=self.module
        values=np.random.default_rng(999).normal(size=(240,4))
        values[160:176]+=10000;values[176:]+=7
        frame=pd.DataFrame(values,columns=['x0','x1','x2','x3'])
        config=dict(seq_len=32,batch_size=4,num_epochs=1,e_layers=1,n_heads=2,cf_dim=8,d_ff=16,
            d_model=8,head_dim=4,patch_size=8,patch_stride=8,inference_patch_size=8,inference_patch_stride=1,
            dropout=.2,head_dropout=.1,auxi_lambda=.005,score_lambda=.05)
        with tempfile.TemporaryDirectory() as temp, patch.object(torch.cuda,'is_available',return_value=False), patch.object(torch.cuda,'get_rng_state_all',return_value=[]):
            p=Path(temp);fix_random_seed(999)
            with patch.object(module,'train_val_split',side_effect=lambda x,ratio,length:(x.iloc[:160],x.iloc[176:])):
                baseline=module.CATCH(**config);baseline.detect_fit(frame,None)
            expected_rng=torch.get_rng_state().clone()
            expected={k:v.detach().clone() for k,v in baseline.model.state_dict().items()}
            expected_best={k:v.detach().clone() for k,v in baseline.early_stopping.check_point.items()}
            fix_random_seed(999)
            adapted,info=r.train_model(module,config,frame,p,[0,160],[176,240])
            self.assertEqual(info['updates'],33);self.assertEqual(info['best_epoch'],1)
            self.assertTrue(torch.equal(expected_rng,torch.get_rng_state()))
            for k,v in expected.items():self.assertTrue(torch.equal(v,adapted.model.state_dict()[k]),k)
            for k,v in expected_best.items():self.assertTrue(torch.equal(v,adapted.early_stopping.check_point[k]),k)
            np.testing.assert_allclose(adapted.scaler.mean_,values[:160].mean(0),rtol=0,atol=1e-14)
            self.assertEqual(adapted.scaler.n_samples_seen_,160)
            test_frame=frame.iloc[:85]
            before=torch.get_rng_state().clone();native=adapted.detect_score(test_frame)[0]
            torch.set_rng_state(before);wrapped=r.native_scores(adapted,test_frame,64)
            np.testing.assert_array_equal(native,wrapped)
            self.assertEqual(len(wrapped),64);self.assertTrue(np.isfinite(wrapped).all())

    def test_point_metrics_use_saved_threshold_and_no_adjustment(self):
        labels=np.array([0,1,1,0,1,0],dtype=np.uint8);scores=np.array([0.,2.,0.,0.,2.,2.])
        op=[dict(quantile=.99,primary=True,threshold=1.,observed_fraction=.01)]
        rows=r.metric_rows(labels,scores,op,dict(id='fixture'),4)
        self.assertEqual((rows[0]['true_positive_points'],rows[0]['false_positive_points']),(2,1))
        self.assertAlmostEqual(rows[0]['recall'],2/3);self.assertFalse(rows[0]['point_adjustment'])
        self.assertEqual(rows[1]['points'],4)
        none=r.metric_rows(labels,scores,[op[0] | dict(threshold=99.)],dict(id='fixture'),4)
        self.assertIsNone(none[0]['affiliation_f1']);self.assertEqual(none[0]['recall'],0.)
        neighbors=np.array([1.,np.nextafter(np.float32(1),np.float32(2))],dtype=np.float32)
        exact=r.metric_rows(np.array([0,1]),neighbors,r.thresholds(neighbors),dict(id='fixture'),2)
        self.assertEqual(exact[0]['true_positive_points'],1);self.assertEqual(exact[0]['recall'],1.)


if __name__ == '__main__':
    unittest.main(verbosity=2)
