"""Replay the no-RevIN run; stop and save evidence at the first non-finite value.

Instrumentation changes neither RNG draws nor optimization. This is a diagnostic
run, not a repaired method. A captured failure must be replayed before choosing a
numerical fix. The previous best checkpoint cannot be overwritten by NaN loss.
"""
import importlib
import math
import os
from pathlib import Path
import sys
from types import SimpleNamespace
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import run as benchmark
from controls import IdentityRevIN

NAME = os.environ.get('CATCH_DIAGNOSTIC_RUN_NAME','catch-score-norevin-diagnostic')
OUT = benchmark.ROOT/'results/swat/full'/f'{NAME}-2021'
module = importlib.import_module('ts_benchmark.baselines.catch.CATCH')
OriginalModel = module.CATCHModel
OriginalStopping = module.EarlyStopping


def stats(tensor):
    value = tensor.detach()
    finite = torch.isfinite(value)
    good = value[finite]
    if good.is_complex(): good = good.abs()
    return {'shape':list(value.shape),'nonfinite_count':int((~finite).sum()),
            'min_finite':good.min().item() if good.numel() else None,
            'max_finite':good.max().item() if good.numel() else None}


class InstrumentedModel(OriginalModel):
    def __init__(self,config):
        super().__init__(config)
        self.revin_layer = IdentityRevIN()
        self.training_forwards = 0
        self.failed = False
        self.register_forward_pre_hook(self.begin)
        self.mask_generator.register_forward_pre_hook(self.mask_input)
        self.mask_generator.register_forward_hook(self.mask_output)
        self.register_forward_hook(self.model_output)
        for name, layer in self.named_modules():
            if layer.__class__.__name__ == 'DynamicalContrastiveLoss':
                layer.register_forward_hook(self.contrastive_output)
        for name, parameter in self.named_parameters():
            parameter.register_hook(lambda grad, name=name: self.gradient(name,grad))

    def begin(self,model,inputs):
        self.training_forwards += int(self.training)
        self.last_input = inputs[0].detach()
        self.last_rng = {'cpu':torch.get_rng_state(),'cuda':torch.cuda.get_rng_state_all()}
        if not torch.isfinite(inputs[0]).all(): self.fail('model_input',{'input':stats(inputs[0])})

    def fail(self,stage,details):
        if not self.failed:
            self.failed = True
            benchmark.write_json(OUT/'first_nonfinite.json',{
                'stage':stage,'phase':'train' if self.training else 'validation',
                'training_forwards':self.training_forwards,'details':details})
            torch.save({'model':self.state_dict(),'input':self.last_input.cpu(),
                        'rng':self.last_rng,'training':self.training},OUT/'failure_replay.pt')
        raise FloatingPointError(f'First non-finite value at {stage}; see first_nonfinite.json')

    def mask_input(self,layer,inputs):
        self.last_mask_input = inputs[0].detach()
        if not torch.isfinite(inputs[0]).all(): self.fail('mask_input',{'input':stats(inputs[0])})

    def mask_output(self,layer,inputs,output):
        if not torch.isfinite(output).all():
            with torch.no_grad():
                logits = layer.generator[0](inputs[0])
                probability = torch.sigmoid(logits)
                details = {'logits':stats(logits),'probability':stats(probability),
                           'saturated_zero':int((probability==0).sum()),
                           'saturated_one':int((probability==1).sum()),
                           'weights':stats(layer.generator[0].weight)}
                # Small standalone fixture for the exact mask failure.
                bad = (~torch.isfinite(output)).flatten(1).any(1).nonzero()[0].item()
                torch.save({'input':inputs[0][bad:bad+1].detach().cpu(),
                            'state':{k:v.cpu() for k,v in layer.state_dict().items()}},OUT/'mask_failure.pt')
            self.fail('mask_output',details)

    def contrastive_output(self,layer,inputs,output):
        if not torch.isfinite(output).all():
            self.fail('contrastive_loss',{'scores':stats(inputs[0]),'mask':stats(inputs[1]),
                                         'norm_matrix':stats(inputs[2])})

    def model_output(self,layer,inputs,output):
        for name,value in zip(('reconstruction','frequency_reconstruction','contrastive_loss'),output):
            if not torch.isfinite(value).all(): self.fail(name,{'output':stats(value)})

    def gradient(self,name,gradient):
        if not torch.isfinite(gradient).all():
            self.fail('gradient',{'parameter':name,'gradient':stats(gradient)})
        return gradient


class FiniteStopping(OriginalStopping):
    def __call__(self,loss,model):
        if not math.isfinite(float(loss)):
            model.fail('validation_loss',{'loss':str(loss)})
        super().__call__(loss,model)


if __name__ == '__main__':
    module.CATCHModel = InstrumentedModel
    module.EarlyStopping = FiniteStopping
    benchmark.PROTOCOL['test_evaluation_length'] = 446464
    try:
        benchmark.run(SimpleNamespace(model=NAME,seed=2021,pilot=False))
    finally:
        if OUT.exists(): (OUT/'first_nonfinite.py').write_text(Path(__file__).read_text())
