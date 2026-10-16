"""Compare all window variants on the same 446464 points, retaining all positives."""
import json
import numpy as np
import pandas as pd
import torch
from run import ROOT, CACHE, PROTOCOL, metrics, runs, write_json

out = ROOT/'results/swat/controls'
out.mkdir(exist_ok=True)
n = 446464
y = np.load(CACHE/'labels.npy',mmap_mode='r')[PROTOCOL['train_end']:PROTOCOL['train_end']+n]
assert int(y.sum()) == 54621
names = ['catch-score-2021','catch-score-no-revin-2021','catch-score-window-1024-2021','catch-score-window-4096-2021']
rows, event_rows, missing = [], [], []
for name in names:
    folder = ROOT/'results/swat/full'/name
    status_file = folder/'status.json'
    status = json.loads(status_file.read_text()) if status_file.exists() else {'status':'NOT_STARTED'}
    if status['status'] != 'COMPLETED':
        missing.append({'run':name,'status':status['status']})
        continue
    recorded = json.loads((folder/'metrics.json').read_text())
    metadata = json.loads((folder/'metadata.json').read_text())
    threshold = recorded['threshold']
    score = np.load(folder/'test_scores.npy',mmap_mode='r')[:n]
    assert len(score) == n
    pred = score > threshold
    result = metrics(y,score,pred)
    weights = torch.load(folder/'checkpoint.pt',map_location='cpu',mmap=True,weights_only=True)
    result.update({'run':name,'threshold':threshold,'fit_seconds':recorded['fit_seconds'],
                   'parameters':sum(p.numel() for p in weights.values()),
                   'window':metadata['hyperparameters']['seq_len']})
    del weights
    rows.append(result)
    for k,(a,b) in enumerate(runs(y),1):
        edge = min(result['window'],(b-a)//2)
        interior = pred[a+edge:b-edge]
        event_rows.append({'run':name,'label_run_id':k,'duration':b-a,
                           'fraction_flagged':float(pred[a:b].mean()),
                           'interior_fraction_flagged':float(interior.mean()) if len(interior) else None})
pd.DataFrame(rows).to_csv(out/'summary.csv',index=False)
pd.DataFrame(event_rows).to_csv(out/'events.csv',index=False)
write_json(out/'completion.json',{'complete':not missing,'missing_or_failed':missing,'n_evaluated':n,
                                'note':'Single-seed exploratory comparisons. Window size changes head capacity as well as context.'})
print(pd.DataFrame(rows).to_string(index=False),flush=True)
