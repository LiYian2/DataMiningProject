"""Bounded CPU scan of the real finite epoch-1 window-4096 mask checkpoint.

Only original normal fit/calibration data are used; this is not evaluation.
Stride 1024 is fixed to reduce cost. Failure to find saturation cannot rule out
later optimization-driven failures or windows not visited by this scan.
"""
import json
from pathlib import Path
import pickle
import sys
import torch
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from run import ROOT,CACHE,PROTOCOL,write_json
from ts_benchmark.baselines.catch.layers.channel_mask import channel_mask_generator

torch.set_num_threads(4)
source=ROOT/'results/swat/full/catch-score-window-4096-2021'
out=ROOT/'results/swat/checkpoint-mask-scan'
out.mkdir(exist_ok=False)
(out/'source.py').write_text(Path(__file__).read_text())
weights=torch.load(source/'checkpoint.pt',map_location='cpu',mmap=True,weights_only=True)
mask_weights=weights['mask_generator.generator.0.weight'].clone()
assert torch.isfinite(mask_weights).all()
del weights
model=channel_mask_generator(input_size=256,n_vars=51).eval()
with torch.no_grad(): model.generator[0].weight.copy_(mask_weights)
with (ROOT/'results/swat/full/catch-score-2021/scaler.pkl').open('rb') as stream: scaler=pickle.load(stream)
x=np.load(CACHE/'features.npy',mmap_mode='r')
rows=[]
for split,a,b in [('fit',0,PROTOCOL['fit_end']),('calibration',PROTOCOL['fit_end'],PROTOCOL['train_end'])]:
    starts=list(range(a,b-4096+1,1024))
    maximum=-float('inf'); minimum=float('inf'); saturated=0; bad_count=0; fixture_saved=False
    for offset in range(0,len(starts),8):
        indices=starts[offset:offset+8]
        batch=np.stack([scaler.transform(x[i:i+4096]) for i in indices]).astype('float32')
        z=torch.from_numpy(batch)
        z=(z-z.mean(1,keepdim=True))/torch.sqrt(z.var(1,keepdim=True,unbiased=False)+1e-5)
        fft=torch.fft.fft(z.permute(0,2,1))
        real=fft.real.unfold(-1,256,64).permute(0,2,1,3).reshape(-1,51,256)
        imag=fft.imag.unfold(-1,256,64).permute(0,2,1,3).reshape(-1,51,256)
        patches=torch.cat((real,imag),dim=-1)
        with torch.no_grad():
            logits=model.generator[0](patches)
            probability=torch.sigmoid(logits)
            maximum=max(maximum,logits.max().item()); minimum=min(minimum,logits.min().item())
            saturated+=int(((probability==0)|(probability==1)).sum())
            torch.manual_seed(2021)
            masks=model(patches)
            bad=(~torch.isfinite(masks)).flatten(1).any(1)
            bad_count+=int(bad.sum())
            if bad.any() and not fixture_saved:
                index=int(bad.nonzero()[0].item())
                fixture={'input':patches[index:index+1].clone(),'state':model.state_dict(),
                         'split':split,'window_start':indices[index//61],'patch_index':index%61}
                torch.save(fixture,out/f'{split}-mask-failure.pt')
                fixture_saved=True
    rows.append({'split':split,'windows_scanned':len(starts),'stride':1024,
                 'min_logit':minimum,'max_logit':maximum,'saturated_probabilities':saturated,
                 'patches_with_nonfinite_masks':bad_count})
write_json(out/'result.json',{'checkpoint':'finite epoch-1 window-4096 checkpoint','rows':rows,
    'limitation':'CPU mask-only scan, not a replay of the original first failing optimization step.'})
print(json.dumps(rows,indent=2),flush=True)
