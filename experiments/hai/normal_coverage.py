"""Audit only the existing complete HAI train1; never open test files or labels."""
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'experiments/swat'))
from run import sha256, write_json

out=ROOT/'results/hai/normal-coverage-train1'
out.mkdir(exist_ok=False)
path=ROOT/'dataset/hai-23.05/hai-train1.csv'
download=json.loads(path.with_name('download_manifest.json').read_text())
expected=next(row['sha256'] for row in download['files'] if row['file']==path.name)
assert sha256(path)==expected
frame=pd.read_csv(path)
stamps=pd.to_datetime(frame.pop('timestamp'))
assert stamps.is_unique and stamps.diff().dropna().eq(pd.Timedelta(seconds=1)).all()
assert frame.shape[1]==86 and np.isfinite(frame.to_numpy()).all()
assert not any('label' in col.lower() or 'attack' in col.lower() for col in frame)
# Total divisible by 20480: each final 10% split is window-aligned.
n=len(frame)//20480*20480
development_end=n*8//10
fit_end=int(development_end*.8)  # upstream fixed 80/20 fit/validation split
reference_end=n*9//10
assert (reference_end-development_end)%2048==0 and (n-reference_end)%2048==0
scaler=StandardScaler().fit(frame.iloc[:fit_end])
rows=[]
for name,a,b in [('fit',0,fit_end),('validation',fit_end,development_end),
                 ('reference',development_end,reference_end),('threshold',reference_end,n)]:
    x=scaler.transform(frame.iloc[a:b]); count=len(x)//2048
    level=np.mean(x[:count*2048].reshape(count,2048,86).mean(axis=1)**2,axis=1)
    rows.append({'split':name,'start':a,'end':b,'points':b-a,'whole_windows':count,
                 'start_time':str(stamps.iloc[a]),'end_time':str(stamps.iloc[b-1]),
                 'median_window_level':float(np.median(level)),'q99_window_level':float(np.quantile(level,.99)),
                 'constant_channels':int((frame.iloc[a:b].std(ddof=0)==0).sum())})
pd.DataFrame(rows).to_csv(out/'splits.csv',index=False)
result={'source':str(path),'sha256':expected,'available_points':len(frame),'used_points':n,
        'unused_tail_points':len(frame)-n,'features':list(frame.columns),'splits':rows,
        'purpose':'Normal-only preparation. Final reference/threshold data do not select checkpoints.',
        'limitation':'One official normal recording; does not establish coverage of all plant regimes. 13-ish windows per calibration half do not give a 1% false-alarm guarantee.'}
write_json(out/'result.json',result)
(out/'normal_coverage.py').write_text(Path(__file__).read_text())
print(json.dumps(result,indent=2),flush=True)
