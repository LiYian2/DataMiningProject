"""Fixture-only CPU equivalence, CUDA determinism/isolation and backward checks."""
import argparse
from pathlib import Path
import numpy as np
import torch
from support import A2, ROOT, CONFIG, load_file, write, verify_source
from runtime import setup
from neural import build, predict, losses, state_hash


def checks(out):
    environment=setup(); frozen=verify_source('neural'); passed=[]
    x=A2.make_normal(999,12,'opposing').astype(np.float32)
    old=load_file('frozen_cpu_adapter',ROOT/'experiments/relation_followup/neural.py')
    for arm in CONFIG['neural']['arms']:
        cpu=build(arm,99,'cpu'); legacy=old.build(arm,99)
        assert state_hash(cpu)==state_hash(legacy)
        np.testing.assert_array_equal(predict(cpu,x,77)[0],old.predict(legacy,x,77)[0])
        passed.append(f'{arm}: unchanged CPU states and inference')
        gpu=build(arm,99)
        assert state_hash(gpu)==state_hash(cpu)
        first=predict(gpu,x,77)[0]
        np.testing.assert_array_equal(first,predict(gpu,x,77)[0])
        passed.append(f'{arm}: CUDA deterministic inference')
        if arm!='released':
            np.testing.assert_allclose(first,predict(cpu,x,77)[0],atol=2e-6,rtol=2e-5)
            for layer,_ in gpu.frequency_transformer.transformer.layers:
                assert layer.fn.last_blocked_mass==0
            passed.append(f'{arm}: fixed-mask CPU/CUDA tolerance and strict blocking')
        if arm=='independent':
            altered=x.copy();altered[:,:,1:]*=2
            np.testing.assert_array_equal(first[:,:,0],predict(gpu,altered,77)[0][:,:,0])
            passed.append('independent: no cross-channel information path')
        if arm=='oracle_mask':
            expected=np.eye(4);expected[0,1]=expected[1,0]=1
            mask=gpu.mask_generator.last_mask.cpu().numpy()
            np.testing.assert_array_equal(mask,np.broadcast_to(expected,mask.shape))
            passed.append('oracle: declared pair in every patch')
        gpu.train(); tensor=torch.from_numpy(x).cuda()
        output,spectrum,dc=gpu(tensor)
        loss,_,_=losses(gpu,tensor,output,spectrum,dc);loss.backward()
        assert torch.isfinite(loss)
        assert all(torch.isfinite(p.grad).all() for p in gpu.parameters() if p.grad is not None)
        if arm=='released':
            grad=gpu.mask_generator.generator[0].weight.grad
            assert grad is not None and float(grad.abs().sum())>0
        passed.append(f'{arm}: finite complete-loss backward')
    out.parent.mkdir(parents=True,exist_ok=True)
    write(out,dict(status='PASSED',fixture_seed=999,formal_data_used=False,source_freeze_sha256=frozen,
        checks=passed,environment=environment))
    print(f'Passed {len(passed)} fixture checks',flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--out',type=Path,required=True)
    checks(parser.parse_args().out)
