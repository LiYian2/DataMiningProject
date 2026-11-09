"""Seed999 diagnostics only; no formal partner split access."""
import argparse
from pathlib import Path
import numpy as np
import torch
from support import write, verify_source
from runtime import setup
from neural import predict, scores, losses, state_hash
from partner_adapter import P, DATA, build_partner, graph


def checks(out):
    environment=setup();frozen=verify_source('partner');passed=[]
    x=DATA.make_normal(999,12,'switching',0).astype(np.float32)
    hashes=set()
    for arm in P['arms']:
        model=build_partner(arm,99);hashes.add(state_hash(model))
        prediction,_=predict(model,x,77)
        np.testing.assert_array_equal(prediction,predict(model,x,77)[0])
        mask=model.mask_generator.last_mask.cpu().numpy()
        np.testing.assert_array_equal(mask,np.broadcast_to(graph(arm,'cpu').numpy(),mask.shape))
        for layer,_ in model.frequency_transformer.transformer.layers:assert layer.fn.last_blocked_mass==0
        if arm!='all_open':
            altered=x.copy();altered[:,:,3]*=2
            np.testing.assert_array_equal(prediction[:,:,0],predict(model,altered,77)[0][:,:,0])
        model.train();tensor=torch.from_numpy(x).cuda();output,spectrum,dc=model(tensor)
        loss,_,_=losses(model,tensor,output,spectrum,dc);loss.backward()
        assert torch.isfinite(loss) and all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
        passed.append(arm+': exact graphs, deterministic inference, strict blocking, finite backward')
    assert len(hashes)==1
    band=graph('oracle_band','cpu').numpy();union=graph('oracle_union','cpu').numpy()
    for part in range(4):
        for positive in DATA.bins(part):
            assert band[positive//16,0,DATA.partner('switching',part)]==1
            assert band[(-positive)%128//16,0,DATA.partner('switching',part)]==1
    assert np.all(union>=band)
    passed.append('positive/negative frequency correspondence and union coverage')
    for value in scores(x[:,:,:1],x[:,:,:1]).values():assert np.all(value==0)
    passed.append('target-only score has zero residual at identity')
    out.parent.mkdir(parents=True,exist_ok=True)
    write(out,dict(status='PASSED',fixture_seed=999,formal_data_used=False,checks=passed,source_freeze_sha256=frozen,environment=environment))
    print('Passed',len(passed),'partner fixture groups',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);checks(p.parse_args().out)
