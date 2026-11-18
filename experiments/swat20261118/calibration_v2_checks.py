"""Recorder repair and predecessor-admission fixtures; zero real SWaT reads."""
import ast
import inspect
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch

from . import calibration_common as c
from . import calibration_run as r
from . import calibration_v2 as v2
from . import calibration_checks as original_checks


class RepairChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        original_checks.NativeNormalChecks.setUpClass();cls.module=original_checks.NativeNormalChecks.module

    def test_exact_single_line_patch_and_original_fit_body_ast(self):
        original=inspect.getsource(v2._BASE_ADAPTER)
        self.assertEqual(original.count(v2.BEFORE),1)
        fixed,info=v2.recording_patch()
        self.assertEqual(info['before'],v2.BEFORE);self.assertEqual(info['after'],v2.AFTER)
        self.assertNotEqual(info['original_source_sha256'],info['patched_source_sha256'])
        fitted,_=v2.modified(v2._BASE_FIT,v2.FIT_GATE,'    verify_mode_admission(frozen, cell, args.mode)\n',
            {'verify_mode_admission':v2.verify_mode_admission})
        source=inspect.getsource(v2._BASE_FIT)
        patched=source.replace(v2.FIT_GATE,'    verify_mode_admission(frozen, cell, args.mode)\n')
        nested=lambda text:next(x for x in ast.walk(ast.parse(text)) if isinstance(x,ast.FunctionDef) and x.name=='body')
        self.assertEqual(ast.dump(nested(source),include_attributes=False),ast.dump(nested(patched),include_attributes=False))

    def test_original_numpy_bool_failure_is_reproduced(self):
        with tempfile.TemporaryDirectory() as directory:
            folder=Path(directory);model=torch.nn.Linear(2,2)
            with v2._BASE_ADAPTER(self.module,folder,[0,2],[3,5],5) as audit:
                stopping=self.module.EarlyStopping(patience=3)
                stopping(np.float32(1),model)
                with self.assertRaisesRegex(TypeError,'not JSON serializable'):
                    stopping(np.float32(.5),model)
                self.assertEqual(audit['best_epoch'],2)
                self.assertIs(type(audit['history'][-1]['selected']),np.bool_)
                self.assertEqual(len((folder/'validation.jsonl').read_text().splitlines()),1)
                self.assertEqual(float(stopping.val_loss_min),.5)
                self.assertTrue((folder/'best.pt').exists())

    def test_numpy_validation_improvement_tie_worse_preserves_native_selection(self):
        module=self.module;original=module.EarlyStopping;model=torch.nn.Linear(2,2)
        for dtype in (np.float32,np.float64):
            with self.subTest(dtype=dtype),tempfile.TemporaryDirectory() as directory:
                folder=Path(directory);native=original(patience=3);before=torch.get_rng_state().clone()
                with v2.recording_patch()[0](module,folder,[0,2],[3,5],5) as audit:
                    fixed=module.EarlyStopping(patience=3)
                    for loss in map(dtype,[1.,.5,.5,.75]):
                        native(loss,model);fixed(loss,model)
                        self.assertEqual(native.counter,fixed.counter);self.assertEqual(native.early_stop,fixed.early_stop)
                        for k,value in native.check_point.items():self.assertTrue(torch.equal(value,fixed.check_point[k]))
                    self.assertEqual(audit['best_epoch'],3)
                    self.assertEqual([x['selected'] for x in audit['history']],[True,True,True,False])
                    self.assertTrue(all(type(x['selected']) is bool for x in audit['history']))
                    self.assertEqual(len((folder/'validation.jsonl').read_text().splitlines()),4)
                    json.dumps(audit['history'],allow_nan=False)
                self.assertTrue(torch.equal(before,torch.get_rng_state()))

    def test_real_three_epoch_normal_loop_weights_rng_scaler(self):
        from ts_benchmark.utils.random_utils import fix_random_seed
        module=self.module;values=np.random.default_rng(999).normal(size=(240,4))
        values[160:176]+=10000;values[176:]+=7
        frame=pd.DataFrame(values,columns=['x0','x1','x2','x3'])
        config=dict(seq_len=32,batch_size=4,num_epochs=3,e_layers=1,n_heads=2,cf_dim=8,d_ff=16,
            d_model=8,head_dim=4,patch_size=8,patch_stride=8,inference_patch_size=8,inference_patch_stride=1,
            dropout=.2,head_dropout=.1,auxi_lambda=.005,score_lambda=.05)
        with tempfile.TemporaryDirectory() as directory,patch.object(torch.cuda,'is_available',return_value=False),patch.object(torch.cuda,'get_rng_state_all',return_value=[]):
            fix_random_seed(999)
            with patch.object(module,'train_val_split',side_effect=lambda x,ratio,length:(x.iloc[:160],x.iloc[176:])):
                native=module.CATCH(**config);native.detect_fit(frame,None)
            expected_rng=torch.get_rng_state().clone()
            expected={k:v.detach().clone() for k,v in native.model.state_dict().items()}
            best={k:v.detach().clone() for k,v in native.early_stopping.check_point.items()}
            fix_random_seed(999)
            with patch.object(r,'training_adapter',v2.recording_patch()[0]):
                fitted,info=r.train_model(module,config,frame,Path(directory),[0,160],[176,240])
            self.assertEqual(info['epochs'],3);self.assertEqual(info['updates'],99)
            self.assertTrue(torch.equal(expected_rng,torch.get_rng_state()))
            for key,value in expected.items():self.assertTrue(torch.equal(value,fitted.model.state_dict()[key]),key)
            for key,value in best.items():self.assertTrue(torch.equal(value,fitted.early_stopping.check_point[key]),key)
            np.testing.assert_allclose(fitted.scaler.mean_,values[:160].mean(0),rtol=0,atol=1e-14)
            self.assertEqual(fitted.scaler.n_samples_seen_,160)
            history=c.read(Path(directory)/'history.json')
            self.assertEqual(len(history),3);self.assertTrue(all(type(x['selected']) is bool for x in history))
            self.assertEqual(info['best_epoch'],max(x['epoch'] for x in history if x['validation_mse']==min(y['validation_mse'] for y in history)))
            for name in ('terminal.pt','best.pt','post_training_rng.pt','scaler.pkl','scaler_parameters.json'):
                self.assertTrue((Path(directory)/name).is_file())


class AdmissionChecks(unittest.TestCase):
    def fixture(self,root,error="FloatingPointError('fixture')",outer_status='FAILED'):
        cell=c.cells()[0];previous=dict(package=str(root),source={'sha256':{'fixture':'source'}})
        c.write(root/'freeze.json',previous);folder=root/'fits'/cell['id']/'released';folder.mkdir(parents=True)
        job=root/'job.json';c.write(job,dict(name='fixture',status=outer_status,exit_code=1 if outer_status=='FAILED' else None))
        (folder/'best.pt').write_bytes(b'normal-fixture-not-a-model')
        c.write(folder/'receipt.json',dict(status='FAILED',scope=c.SCOPE,stage='fit',cell=cell,
            freeze_sha256=c.sha(root/'freeze.json'),source_sha256=previous['source']['sha256'],
            job=dict(path=str(job),identity={'name':'fixture'}),error=error,
            output_sha256={'best.pt':c.sha(folder/'best.pt')}))
        return previous,cell,folder

    def test_cross_package_admission_requires_actual_terminal_numerical_failure(self):
        with tempfile.TemporaryDirectory() as directory:
            previous,cell,folder=self.fixture(Path(directory))
            row=v2.failed_attempt(previous,cell,'numerical')
            self.assertEqual(row['native']['path'],str(folder/'receipt.json'))
            self.assertEqual(row['outputs'][0]['sha256'],c.sha(folder/'best.pt'))
            native=c.read(folder/'receipt.json');native['error']="TypeError('fixture')";c.write(folder/'receipt.json',native)
            with self.assertRaisesRegex(ValueError,'actual numerical failure'):v2.failed_attempt(previous,cell,'numerical')

    def test_running_outer_and_tampered_prior_output_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            previous,cell,folder=self.fixture(Path(directory),outer_status='RUNNING')
            with self.assertRaisesRegex(ValueError,'outer failure incomplete'):v2.failed_attempt(previous,cell,'numerical')
            c.write(Path(directory)/'job.json',dict(name='fixture',status='FAILED',exit_code=1))
            (folder/'best.pt').write_bytes(b'tampered')
            with self.assertRaisesRegex(ValueError,'Changed input'):v2.failed_attempt(previous,cell,'numerical')

    def test_version_and_mode_are_not_implicitly_adopted(self):
        with self.assertRaisesRegex(ValueError,'v2 package'):v2.verify_amendment({'version':1})
        cell=c.cells()[0];frozen={'amendment':{'selected_modes':{cell['id']:'stable'}}}
        with patch.object(v2,'verify_amendment',return_value=None):
            with self.assertRaisesRegex(ValueError,'modes fixed'):v2.verify_mode_admission(frozen,cell,'released')


if __name__=='__main__':unittest.main(verbosity=2)
