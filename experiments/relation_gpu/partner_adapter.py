"""Privileged graph diagnostics on the unchanged partner generator."""
import json
import sys
import types
import numpy as np
import torch
import support
from support import HERE, ROOT, load_file
from neural import build

P=json.loads((HERE/'partner_config.json').read_text())
# Bind the frozen partner module's import names only while loading it. Preserve
# this process's GPU configuration; no file or module setting is changed later.
proxy=types.ModuleType('support');proxy.__dict__.update(vars(support))
proxy.CONFIG=json.loads((ROOT/'experiments/relation_followup/config.json').read_text())
previous={name:sys.modules.get(name) for name in ['support','partner_data']}
try:
    sys.modules['support']=proxy
    DATA=load_file('frozen_partner_data',ROOT/'experiments/relation_followup/partner_data.py')
    sys.modules['partner_data']=DATA
    Models=load_file('frozen_partner_models',ROOT/'experiments/relation_followup/partner_models.py').Models
finally:
    for name,value in previous.items():
        if value is None:sys.modules.pop(name,None)
        else:sys.modules[name]=value


def data(role):
    return DATA.make_normal(P['replicate']+P['split_offsets'][role],P['split_sizes'][role],P['condition'],P['extra_nuisance']).astype(np.float32)


def graph(arm,device):
    assert arm in P['arms']
    masks=torch.eye(4,device=device).repeat(8,1,1)
    for patch,partner in enumerate(P['partner_by_patch']):
        if arm=='all_open':masks[patch]=1
        else:
            for other in ([partner] if arm=='oracle_band' else [1,2]):
                masks[patch,0,other]=masks[patch,other,0]=1
    return masks


def build_partner(arm,seed,device=None):
    model=build('oracle_mask',seed,device);generator=model.mask_generator
    masks=graph(arm,next(model.parameters()).device)
    def forward(self,x):
        probability=self.generator(x)
        self._bernoulli_gumbel_rsample(probability)  # preserve paired full-mask RNG count
        selected=masks.unsqueeze(0).expand(len(x)//8,-1,-1,-1)
        self.last_mask=selected.detach()
        return selected.reshape(-1,4,4)
    generator.forward=types.MethodType(forward,generator)
    return model
