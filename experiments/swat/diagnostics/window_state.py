"""Retrospective data-quality/window-state audit; no model fitting or label tuning."""
import json
from pathlib import Path
import pickle
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from run import ROOT,CACHE,PROTOCOL,write_json,runs

out = ROOT/'results/swat/window-state-audit'
out.mkdir(exist_ok=False)
(out/'source.py').write_text(Path(__file__).read_text())
source = ROOT/'results/swat/full/catch-score-2021'
with (source/'scaler.pkl').open('rb') as stream: scaler = pickle.load(stream)
x = np.load(CACHE/'features.npy',mmap_mode='r')
y_all = np.load(CACHE/'labels.npy',mmap_mode='r')
columns = json.loads((CACHE/'manifest.json').read_text())['columns']
L=2048
rows=[]
for split,a,b in [('fit',0,PROTOCOL['fit_end']),
                  ('calibration',PROTOCOL['fit_end'],PROTOCOL['calibration_end']),
                  ('test',PROTOCOL['train_end'],PROTOCOL['train_end']+PROTOCOL['test_evaluation_length'])]:
    score_path = source/('test_scores.npy' if split=='test' else 'calibration_scores.npy')
    scores = np.load(score_path,mmap_mode='r') if split!='fit' else None
    for relative in range(0,b-a-L+1,L):
        raw=x[a+relative:a+relative+L]
        z=scaler.transform(raw)
        std=z.std(0)
        constant=np.ptp(raw,axis=0)==0
        # New constancy excludes channels already constant during model fitting.
        newly_constant=constant & (scaler.var_>0)
        label_fraction=float(y_all[a+relative:a+relative+L].mean())
        rows.append({'split':split,'start':relative,'label_fraction':label_fraction,
                     'constant_channels':int(constant.sum()),
                     'newly_constant_channels':int(newly_constant.sum()),
                     'low_std_channels':int((std<1e-3).sum()),
                     'mean_abs_standardized_level':float(np.abs(z.mean(0)).mean()),
                     'max_abs_standardized_level':float(np.abs(z.mean(0)).max()),
                     'mean_channel_std':float(std.mean()),
                     'catch_mean_score':float(scores[relative:relative+L].mean()) if scores is not None else None})
frame=pd.DataFrame(rows)
frame.to_csv(out/'windows.csv',index=False)
start=PROTOCOL['train_end']; n=PROTOCOL['test_evaluation_length']
y=y_all[start:start+n]
events=runs(y)
a,b=max(events,key=lambda e:e[1]-e[0])
# Preserve complete longest-label-run results and report full-window interior separately.
test=frame[frame.split=='test'].copy()
inside=test[(test.start>=a)&(test.start+L<=b)]
normal=test[test.label_fraction==0]
channel_rows=[]
for channel,name in enumerate(columns):
    fit=x[:PROTOCOL['fit_end'],channel]
    segment=x[start+a:start+b,channel]
    channel_rows.append({'channel':name,'fit_min':float(fit.min()),'fit_max':float(fit.max()),
                        'event_min':float(segment.min()),'event_max':float(segment.max()),
                        'event_unique_values':int(len(np.unique(segment))),
                        'event_fraction_outside_fit_range':float(((segment<fit.min())|(segment>fit.max())).mean())})
pd.DataFrame(channel_rows).to_csv(out/'long_event_channels.csv',index=False)
# Exact complete-row repeats can flag collection freezes, but do not prove their cause.
repeat_rows=[]
for name,a0,b0 in [('fit',0,PROTOCOL['fit_end']),('test',start,start+n)]:
    values=x[a0:b0]
    equal=np.all(values[1:]==values[:-1],axis=1)
    intervals=runs(equal)
    longest=sorted(intervals,key=lambda e:e[1]-e[0],reverse=True)[:10]
    for left,right in longest:
        repeat_rows.append({'split':name,'start':left,'end_exclusive':right+1,
                            'identical_rows':right-left+1})
pd.DataFrame(repeat_rows).to_csv(out/'identical_row_runs.csv',index=False)
summary={'window':L,'constant_fit_channels':int((scaler.var_==0).sum()),
         'long_label_run':[int(a),int(b)],'long_run_complete_windows':len(inside),
         'long_run_window_median':inside.select_dtypes('number').median().to_dict(),
         'normal_test_window_median':normal.select_dtypes('number').median().to_dict(),
         'note':'Retrospective descriptive audit. Constant values alone do not identify an attack or data collection fault.'}
write_json(out/'summary.json',summary)
fig,axes=plt.subplots(1,2,figsize=(11,4),layout='constrained')
for label,selection,color in [('normal',test.label_fraction==0,'#167d8d'),
                              ('mixed',test.label_fraction.between(0,1,inclusive='neither'),'#e09f3e'),
                              ('all labeled anomalous',test.label_fraction==1,'#c94754')]:
    subset=test[selection]
    axes[0].scatter(subset.newly_constant_channels,subset.catch_mean_score,s=22,alpha=.7,label=label,color=color)
    axes[1].scatter(subset.mean_abs_standardized_level,subset.catch_mean_score,s=22,alpha=.7,label=label,color=color)
for axis in axes:
    axis.set_yscale('log');axis.set_ylabel('Mean CATCH score per window');axis.grid(alpha=.15)
axes[0].set_xlabel('Constant channels (excluding fit-constant channels)')
axes[1].set_xlabel('Mean absolute window level in training z-units')
axes[0].legend(fontsize=8)
for ext in ('png','pdf'):fig.savefig(out/f'window-state.{ext}',dpi=160)
print(json.dumps(summary,indent=2),flush=True)
