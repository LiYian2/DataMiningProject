"""Frozen SWaT state/dynamic fusion and matched numerical-repair comparisons.

Run once on a Slurm CPU node. Scores/thresholds follow PROTOCOL.md; labels are
read only for evaluation. Original reproduction results are never overwritten.
"""
import hashlib
import json
import os
from pathlib import Path
import pickle
import sys
import time
import traceback

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'swat'))
import run as benchmark

ROOT = benchmark.ROOT
FULL = ROOT/'results/swat/full'
OUT = ROOT/'results/swat/fusion-seed2021'
WINDOW = 2048
CAL_N = 98304
HALF = 49152
FUSION_N = 448512
MATCHED_N = 446464


def read_json(path):
    return json.loads(path.read_text())


def load_run(name, count, digest):
    folder = FULL/name
    assert read_json(folder/'status.json')['status'] == 'COMPLETED', name
    meta = read_json(folder/'metadata.json')
    assert meta['dataset_sha256'] == digest
    assert meta['protocol']['fit_end'] == 396000 and meta['protocol']['train_end'] == 495000
    test = np.load(folder/'test_scores.npy', mmap_mode='r')[:count]
    cal = np.load(folder/'calibration_scores.npy', mmap_mode='r')[:CAL_N]
    assert len(test) == count and len(cal) == CAL_N
    assert np.isfinite(test).all() and np.isfinite(cal).all()
    assert (test >= 0).all() and (cal >= 0).all()
    return test, cal, read_json(folder/'metrics.json')


def event_details(labels, score, threshold, name):
    pred = score > threshold
    rows = []
    for number, (left, right) in enumerate(benchmark.runs(labels), 1):
        edge = WINDOW
        interior = pred[left+edge:right-edge] if right-left>2*edge else np.array([],dtype=bool)
        rows.append({'model':name, 'label_run_id':number, 'start':int(left), 'end':int(right),
                     'duration':int(right-left), 'hit':bool(pred[left:right].any()),
                     'fraction_flagged':float(pred[left:right].mean()),
                     'interior_fraction_flagged':float(interior.mean()) if len(interior) else None,
                     'edge_width':edge, 'mean_score':float(score[left:right].mean())})
    return rows


def evaluate(name, labels, test, cal, threshold, **extra):
    start = time.perf_counter()
    row = benchmark.metrics(labels, test, test > threshold)
    events = event_details(labels,test,threshold,name)
    longest = max(events,key=lambda event:event['duration'])
    row.update(model=name, threshold=threshold, calibration_point_fpr=float((cal > threshold).mean()),
               event_macro_coverage=float(np.mean([event['fraction_flagged'] for event in events])),
               longest_event_coverage=longest['fraction_flagged'],
               longest_event_interior_coverage=longest['interior_fraction_flagged'],
               evaluation_seconds=time.perf_counter()-start, **extra)
    return row, events


def window_level(data, start, count, scaler):
    assert count % WINDOW == 0
    output = np.empty(count,dtype=np.float64)
    for left in range(0,count,WINDOW*32):
        right = min(count,left+WINDOW*32)
        values = (np.asarray(data[start+left:start+right],dtype=np.float64)-scaler.mean_)/scaler.scale_
        means = values.reshape(-1,WINDOW,data.shape[1]).mean(axis=1)
        output[left:right] = np.repeat(np.mean(means**2,axis=1),WINDOW)
    assert np.isfinite(output).all()
    return output


def plot(frame):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    names = ['CATCH','PCA','Isolation Forest','Global level','CATCH + level','CATCH + PCA']
    fig, axes = plt.subplots(1,3,figsize=(14,5),layout='constrained')
    for ax,column,title in zip(axes,
            ['average_precision','normal_point_fpr','longest_event_interior_coverage'],
            ['Average precision','Normal-point false alarm rate','Longest event: interior coverage']):
        values = frame[column].to_numpy()
        bars = ax.barh(names,values,color=['#53789c','#818b92','#c48b3b','#548b74','#346857','#7c6c91'])
        ax.set_xlim(0,1); ax.invert_yaxis(); ax.set_title(title)
        ax.bar_label(bars,fmt='%.3f',padding=3,fontsize=9)
        ax.spines[['top','right']].set_visible(False)
    axes[1].axvline(.01,color='black',linestyle='--',linewidth=1)
    fig.suptitle('SWaT · seed 2021 · frozen equal-weight fusion · separate normal reference/threshold halves')
    fig.savefig(OUT/'fusion_comparison.png',dpi=160)
    plt.close(fig)


def main():
    started = time.perf_counter()
    OUT.mkdir(exist_ok=False)
    benchmark.write_json(OUT/'status.json',{'status':'RUNNING','job_id':os.environ.get('SLURM_JOB_ID')})
    try:
        manifest = read_json(benchmark.CACHE/'manifest.json')
        digest = manifest['sha256']
        data = np.load(benchmark.CACHE/'features.npy',mmap_mode='r')
        labels_all = np.load(benchmark.CACHE/'labels.npy',mmap_mode='r')
        assert data.shape == (944919,51) and not labels_all[:495000].any()
        # Require complete matched controls; failed original controls stay in the ledger.
        for name in ['catch-score-stable-mask-2021','catch-score-stable-mask-norevin-2021']:
            assert read_json(FULL/name/'status.json')['status'] == 'COMPLETED'
        labels = labels_all[495000:495000+FUSION_N]
        assert int(labels.sum()) == 54621
        inputs = {}; source_hashes = {}
        for key,name in [('catch','catch-score-2021'),('pca','pca-2021'),('iforest','iforest-2021')]:
            inputs[key] = load_run(name,FUSION_N,digest)
            for file in ['test_scores.npy','calibration_scores.npy','metadata.json']:
                source_hashes[f'{name}/{file}'] = benchmark.sha256(FULL/name/file)
        with (FULL/'catch-score-2021/scaler.pkl').open('rb') as stream:
            scaler = pickle.load(stream)
        assert np.all(np.asarray(scaler.n_samples_seen_) == 396000)
        state_start = time.perf_counter()
        level_cal = window_level(data,396000,CAL_N,scaler)
        level_test = window_level(data,495000,FUSION_N,scaler)
        state_seconds = time.perf_counter()-state_start
        inputs['level'] = (level_test,level_cal,{'fit_seconds':0.0,'inference_seconds':state_seconds})
        scales = {key:float(np.quantile(inputs[key][1][:HALF],.99)) for key in ['catch','pca','level']}
        benchmark.write_json(OUT/'reference_scales.json',scales)
        if any(value <= 0 for value in scales.values()):
            raise ValueError('Degenerate reference q99: inspect normal data before interpreting rescaled scores')
        fused = {}
        for key in ['level','pca']:
            begin = time.perf_counter()
            test = .5*np.log1p(inputs['catch'][0]/max(scales['catch'],1e-12))
            test = test+.5*np.log1p(inputs[key][0]/max(scales[key],1e-12))
            cal = .5*np.log1p(inputs['catch'][1]/max(scales['catch'],1e-12))
            cal = cal+.5*np.log1p(inputs[key][1]/max(scales[key],1e-12))
            fused['catch+'+key] = (test,cal,{'fusion_transform_seconds':time.perf_counter()-begin})
        rows=[]; events=[]
        for key,(test,cal,timing) in {**inputs,**fused}.items():
            threshold = float(np.quantile(cal[HALF:CAL_N],.99))
            row,event = evaluate(key,labels,test,cal[HALF:],threshold,
                                 original_fit_seconds=timing.get('fit_seconds'),
                                 original_inference_seconds=timing.get('inference_seconds'),
                                 fusion_transform_seconds=timing.get('fusion_transform_seconds'))
            rows.append(row);events.extend(event)
            np.save(OUT/f'{key}_test_scores.npy',test)
            np.save(OUT/f'{key}_calibration_scores.npy',cal)
        frame=pd.DataFrame(rows); frame.to_csv(OUT/'summary.csv',index=False)
        events_frame=pd.DataFrame(events); events_frame.to_csv(OUT/'events.csv',index=False)
        events_frame['duration_group']=pd.cut(events_frame.duration,[0,2048,8192,np.inf],
                                             labels=['<=2048','2049-8192','>8192'])
        events_frame.groupby(['model','duration_group'],observed=True).agg(
            label_runs=('hit','size'),event_hit_rate=('hit','mean'),
            macro_coverage=('fraction_flagged','mean'),
            macro_interior_coverage=('interior_fraction_flagged','mean')).to_csv(OUT/'duration_groups.csv')
        matched_rows=[]; matched_events=[]
        matched_names=['catch-score-2021','catch-score-window-1024-2021',
                       'catch-score-stable-mask-2021','catch-score-stable-mask-norevin-2021',
                       'pca-2021','iforest-2021']
        for name in matched_names:
            test,cal,record=load_run(name,MATCHED_N,digest)
            row,event=evaluate(name,labels[:MATCHED_N],test,cal,record['threshold'],
                               original_fit_seconds=record['fit_seconds'])
            row['threshold_protocol']='original whole normal calibration; separate from fusion comparison'
            matched_rows.append(row); matched_events.extend(event)
        pd.DataFrame(matched_rows).to_csv(OUT/'matched_controls.csv',index=False)
        pd.DataFrame(matched_events).to_csv(OUT/'matched_events.csv',index=False)
        benchmark.write_json(OUT/'manifest.json',{
            'dataset_sha256':digest,'source_score_hashes':source_hashes,'seed':2021,
            'fusion_n':FUSION_N,'matched_control_n':MATCHED_N,'calibration_n':CAL_N,
            'reference_half_n':HALF,'threshold_half_n':HALF,'window':WINDOW,
            'source_catch':'original valid catch-score-2021; frozen protocol uses original artifacts',
            'global_level_compute_seconds':state_seconds,
            'note':'Exploratory SWaT evidence, no test-label tuning. HAI test2 unused. Window4096 failed; excluded from numerical performance comparisons, cause unresolved.'})
        (OUT/'PROTOCOL.md').write_text(Path(__file__).with_name('PROTOCOL.md').read_text())
        (OUT/'evaluate.py').write_text(Path(__file__).read_text())
        plot(frame)
        benchmark.write_json(OUT/'status.json',{'status':'COMPLETED','job_id':os.environ.get('SLURM_JOB_ID'),
                                              'elapsed_seconds':time.perf_counter()-started})
        print(frame.to_string(index=False),flush=True)
        print(pd.DataFrame(matched_rows).to_string(index=False),flush=True)
    except Exception:
        benchmark.write_json(OUT/'status.json',{'status':'FAILED','traceback':traceback.format_exc()})
        raise


if __name__=='__main__':
    main()
