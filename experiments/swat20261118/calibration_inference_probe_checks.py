"""Small synthetic CPU and metadata checks for the standalone inference probe."""
import json
from pathlib import Path
import os
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from . import calibration_inference_probe as p


class Checks(unittest.TestCase):
    def test_exact_profile_geometry_and_budget_math(self):
        self.assertEqual(p.geometry('score'),dict(batch=32,length=2048,channels=51,inference_patch=256,inference_stride=32,score_lambda=0,sampler='stable'))
        self.assertEqual(p.geometry('label'),dict(batch=64,length=192,channels=51,inference_patch=32,inference_stride=1,score_lambda=.05,sampler='released'))
        self.assertEqual(p.batch_plan(p.c.config_for('score')),[32,15,27])
        self.assertEqual(p.batch_plan(p.c.config_for('label')),[64,56,39])
        self.assertEqual(p.headroom(8*p.GIB,7*p.GIB)['suggested_min_free_bytes'],12*p.GIB)
        self.assertEqual(p.headroom(p.GIB,None)['suggested_min_free_bytes'],4*p.GIB)

    def test_nvml_keeps_only_own_pid_and_never_uses_total_occupancy(self):
        def query(command,**unused):
            if '--query-compute-apps=pid,gpu_uuid,used_gpu_memory' in command:
                return f'{os.getpid()}, GPU-fixture, 4000\n99999999, GPU-fixture, 30000\n'
            return 'GPU-fixture, NVIDIA A40, 580.1, 49140\n'
        with patch.object(p.subprocess,'check_output',side_effect=query):observed=p.nvidia_query()
        self.assertEqual(observed['process_samples'],[dict(pid=os.getpid(),gpu_uuid='GPU-fixture',used_memory_mib=4000)])
        self.assertEqual(observed['driver_versions'],['580.1']);self.assertNotIn('99999999',json.dumps(observed))

    def test_incomplete_or_real_data_smoke_receipt_rejected(self):
        with tempfile.TemporaryDirectory(prefix='swat-inference-probe-metadata-') as temp:
            folder=Path(temp)
            for body in ({'status':'RUNNING'}, {'status':'COMPLETED','scope':'formal_swat_fit'}):
                (folder/'receipt.json').write_text(json.dumps(body))
                with self.assertRaisesRegex(ValueError,'completed formal-shape synthetic smoke'):p.smoke_inputs(folder,'score')

    def test_each_profile_runs_three_actual_native_batches_in_separate_cpu_process(self):
        # Distinct processes are required: module_for mutates the chosen sampler
        # class in memory. No SWaT files or trained tensors are supplied here.
        with tempfile.TemporaryDirectory(prefix='swat-inference-probe-cpu-') as temp:
            for profile in ('score','label'):
                out=Path(temp)/profile
                command=[sys.executable,'-B','-m','experiments.swat20261118.calibration_inference_probe',
                         '--profile',profile,'--out',str(out),'--cpu-fixture','--threads','2']
                done=subprocess.run(command,cwd=p.c.ROOT,text=True,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,
                    env=dict(os.environ,OMP_NUM_THREADS='2',MKL_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2',NUMEXPR_NUM_THREADS='2'),timeout=90)
                self.assertEqual(done.returncode,0,done.stdout[-7000:])
                receipt=json.loads((out/'receipt.json').read_text());measure=json.loads((out/'measurements.json').read_text())
                self.assertEqual(receipt['status'],'COMPLETED');self.assertTrue(receipt['cpu_geometry_fixture'])
                self.assertEqual((receipt['actual_batches'],receipt['native_frequency_batches']),(3,3))
                self.assertEqual(receipt['output_points'],64);self.assertFalse(receipt['real_swat_values_read'])
                self.assertIsNone(receipt['peak_gpu_allocated_bytes']);self.assertEqual(measure['memory'],[])
                self.assertTrue(measure['native_function_unchanged']);self.assertTrue(measure['loader_unmodified'])
                self.assertEqual([row['shape'] for row in measure['forwards']],[[2,16,3],[1,16,3],[1,16,3]])
                self.assertEqual(measure['loader_batches_per_call'],[2,1])
                for row in measure['forwards']:
                    self.assertFalse(row['training']);self.assertFalse(row['gradients_enabled'])


if __name__=='__main__':unittest.main(verbosity=2)
