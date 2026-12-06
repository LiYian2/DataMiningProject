"""Check actual fail-fast hooks and replay artifacts on a small CATCH model."""
import json
import torch
import first_nonfinite as diagnostic

torch.set_num_threads(2)
diagnostic.OUT = diagnostic.benchmark.ROOT/'results/swat/mask-numerics/capture-check'
diagnostic.OUT.mkdir(exist_ok=False)
config = diagnostic.module.TransformerConfig(seq_len=32,patch_size=8,patch_stride=8,
    d_model=8,cf_dim=8,d_ff=16,e_layers=1,n_heads=2,head_dim=4,c_in=3,affine=0)
torch.manual_seed(2021)
model = diagnostic.InstrumentedModel(config).eval()
x = torch.ones(1,32,3)
with torch.no_grad():
    assert all(torch.isfinite(value).all() for value in model(x))
    model.mask_generator.generator[0].weight[:,0] = 1
    try:
        model(x)
    except FloatingPointError:
        report = json.loads((diagnostic.OUT/'first_nonfinite.json').read_text())
        assert report['stage']=='mask_output'
        assert report['details']['saturated_one']>0
        replay = torch.load(diagnostic.OUT/'failure_replay.pt',map_location='cpu',weights_only=True)
        assert torch.equal(replay['input'],x)
        assert (diagnostic.OUT/'mask_failure.pt').exists()
    else:
        raise AssertionError('The known non-finite mask was not stopped')
(diagnostic.OUT/'check.json').write_text(json.dumps({'passed':True,'checks':['finite normal forward','stop on non-finite mask','saved batch and model for replay']},indent=2)+'\n')
print('Fail-fast and replay capture checks passed.',flush=True)
