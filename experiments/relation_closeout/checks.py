"""Seed999 fixtures: construction parity, fixed graph, larger backward, CUDA replay."""
import argparse
import json
import sys
import types
from pathlib import Path
import numpy as np
import torch
import support
from support import CONFIG, ROOT, A2, load_file, write, verify_source, a2_baselines
from runtime import setup
from neural import build,predict,losses,state_hash


def checks(out):
    environment=setup();frozen=verify_source('neural');passed=[]
    import scipy, sklearn, einops
    expected={'python':'3.12.3','torch':'2.7.1+cu126','numpy':'2.2.6','scipy':'1.18.1','sklearn':'1.6.1','einops':'0.8.1'}
    actual={**{k:environment[k] for k in ['python','torch','numpy']},'scipy':scipy.__version__,'sklearn':sklearn.__version__,'einops':einops.__version__}
    assert actual==expected,(actual,expected)
    environment.update(actual)
    passed.append('declared runtime versions verified')
    values={c:A2.make_normal(999,24,c) for c in CONFIG['neural']['conditions']}
    np.testing.assert_array_equal(values['positive'],A2.ORIGINAL.make_normal(999,24,'stationary'))
    np.testing.assert_array_equal(values['mixed'],A2.ORIGINAL.make_normal(999,24,'opposing'))
    np.testing.assert_array_equal(values['negative'][:,:,1],-values['positive'][:,:,1])
    for c,x in values.items():
        np.testing.assert_allclose(abs(np.fft.rfft(x,axis=1)),abs(np.fft.rfft(values['positive'],axis=1)),atol=1e-12)
        np.testing.assert_array_equal(x*x,A2.alter(x,'relation_flip')**2)
        np.testing.assert_allclose(A2.known_score(x,c),A2.known_score(values['positive'],'positive'),atol=1e-12)
    passed.append('matched signs preserve marginal power and known residual law; old positive/mixed data exact')
    baseline=a2_baselines()(values['negative'],'negative')
    assert baseline.score(A2.alter(values['negative'],'relation_flip'))['band_ridge'].mean()>baseline.score(values['negative'])['band_ridge'].mean()*10
    passed.append('negative-sign regression positive control on fixture')
    # Load the frozen GPU adapter with its own config, restoring module bindings.
    proxy=types.ModuleType('support');proxy.__dict__.update(vars(support))
    proxy.CONFIG=json.loads((ROOT/'experiments/relation_gpu/config.json').read_text())
    previous=sys.modules['support']
    try:
        sys.modules['support']=proxy
        old=load_file('closeout_previous_gpu_adapter',ROOT/'experiments/relation_gpu/neural.py')
    finally:sys.modules['support']=previous
    x=values['mixed'].astype(np.float32)
    oldmodel=old.build('oracle_mask',99,'cpu');small=build('small',99,'cpu')
    assert state_hash(oldmodel)==state_hash(small)
    np.testing.assert_array_equal(old.predict(oldmodel,x,77)[0],predict(small,x,77)[0])
    passed.append('small adapter has exact previous CPU weights and inference')
    for arm in CONFIG['neural']['arms']:
        model=build(arm,99);prediction,_=predict(model,x,77)
        np.testing.assert_array_equal(prediction,predict(model,x,77)[0])
        expected=np.eye(4);expected[0,1]=expected[1,0]=1
        masks=model.mask_generator.last_mask.cpu().numpy()
        np.testing.assert_array_equal(masks,np.broadcast_to(expected,masks.shape))
        altered=x.copy();altered[:,:,2:]*=2
        np.testing.assert_array_equal(prediction[:,:,:2],predict(model,altered,77)[0][:,:,:2])
        for layer,_ in model.frequency_transformer.transformer.layers:assert layer.fn.last_blocked_mass==0
        cpu=build(arm,99,'cpu');np.testing.assert_allclose(prediction,predict(cpu,x,77)[0],atol=2e-6,rtol=2e-5)
        model.train();tensor=torch.from_numpy(x).cuda();output,spectrum,dc=model(tensor)
        loss,_,_=losses(model,tensor,output,spectrum,dc);loss.backward()
        assert torch.isfinite(loss) and all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
        passed.append(arm+': CUDA determinism, exact oracle graph, isolation, CPU tolerance and full-loss backward')
    out.parent.mkdir(parents=True,exist_ok=True)
    assert not out.exists(),'Do not overwrite witness receipt'
    write(out,dict(status='PASSED',fixture_seed=999,formal_data_used=False,source_freeze_sha256=frozen,checks=passed,environment=environment))
    print('WITNESS closeout fixtures PASSED',len(passed),'groups on',environment['gpu_name'],flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);checks(p.parse_args().out)
