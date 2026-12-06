"""Fixed post-hoc HAI diagnosis: calibration transfer, PCA scaling and event coverage.

Uses development test1 only. Recalibration is a labeled diagnostic comparison,
not an extra tuned detector. All three predetermined protocol rows are reported.
No expanded-model evaluation on its old in-training calibration period is allowed.
"""
import json
import os
from pathlib import Path
import pickle
import sys
import traceback

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'experiments/swat'))
from run import baseline_scores, metrics, runs, write_json
from expanded import read_features

OUT = ROOT/'results/hai/expanded-diagnosis'
PILOT = ROOT/'results/hai/pilot-2021'
EXPANDED = ROOT/'results/hai/expanded-2021'


def read_json(path):
    return json.loads(path.read_text())


def coverage(labels, prediction, name):
    rows=[]
    for number,(a,b) in enumerate(runs(labels),1):
        duration=b-a
        trim=duration//4
        # A full-window interior does not exist for these short HAI events.
        interior=prediction[a+2048:b-2048] if duration>4096 else None
        rows.append({'model':name,'label_run_id':number,'start':int(a),'end':int(b),
                     'duration':int(duration),'hit':bool(prediction[a:b].any()),
                     'coverage':float(prediction[a:b].mean()),
                     'central_half_coverage':float(prediction[a+trim:b-trim].mean()),
                     'interior_2048_coverage':float(interior.mean()) if interior is not None else None})
    return rows


def main():
    OUT.mkdir(exist_ok=False)
    write_json(OUT/'status.json',{'status':'RUNNING','job_id':os.environ.get('SLURM_JOB_ID')})
    try:
        assert read_json(EXPANDED/'status.json')['status']=='COMPLETED'
        labels=np.load(EXPANDED/'labels.npy')
        assert np.array_equal(labels,np.load(PILOT/'labels.npy'))
        test,_=read_features(ROOT/'dataset/hai-23.05/hai-test1.csv')
        train,_=read_features(ROOT/'dataset/hai-23.05/hai-train1.csv',266240)
        threshold_data=train.iloc[239616:266240]
        rows=[]; channel_rows=[]; scale_rows=[]
        for name in ('pca','iforest'):
            for phase,folder in [('pilot',PILOT),('expanded',EXPANDED)]:
                record=read_json(folder/name/'metrics.json')
                scores=np.load(folder/name/'test_scores.npy')[:len(labels)]
                with (folder/name/'model.pkl').open('rb') as stream:
                    saved=pickle.load(stream)
                model,scaler=saved['model'],saved['scaler']
                recomputed=baseline_scores(model,scaler.transform(test),name=='pca')[:len(labels)]
                assert np.allclose(recomputed,scores,rtol=1e-10,atol=1e-12)
                assert int(scaler.n_samples_seen_)==(32768 if phase=='pilot' else 170393)
                row=metrics(labels,scores,scores>record['threshold'])
                row.update(model=name,protocol=phase,threshold=record['threshold'])
                rows.append(row)
                if phase=='pilot':
                    new_cal=baseline_scores(model,scaler.transform(threshold_data),name=='pca')
                    threshold=float(np.quantile(new_cal,.99))
                    row=metrics(labels,scores,scores>threshold)
                    row.update(model=name,protocol='pilot_model_expanded_threshold',threshold=threshold)
                    assert abs(row['average_precision']-record['average_precision'])<1e-12
                    rows.append(row)
                    np.save(OUT/f'{name}_pilot_model_new_normal_scores.npy',new_cal)
                if name=='pca':
                    x=scaler.transform(test.iloc[:len(labels)])
                    residual=(x-model.inverse_transform(model.transform(x)))**2
                    assert np.allclose(residual.mean(axis=1),scores,rtol=1e-10,atol=1e-12)
                    for j,col in enumerate(test.columns):
                        channel_rows.append({'phase':phase,'channel':col,
                                             'mean_squared_residual_normal':float(residual[labels==0,j].mean()),
                                             'mean_squared_residual_anomaly':float(residual[labels==1,j].mean())})
                        scale_rows.append({'phase':phase,'channel':col,'fit_mean':float(scaler.mean_[j]),
                                           'fit_variance':float(scaler.var_[j]),'effective_scale':float(scaler.scale_[j])})
        pd.DataFrame(rows).to_csv(OUT/'calibration_bridge.csv',index=False)
        pd.DataFrame(channel_rows).to_csv(OUT/'pca_residual_channels.csv',index=False)
        pd.DataFrame(scale_rows).to_csv(OUT/'pca_scaler_channels.csv',index=False)
        scores_by_model={};predictions={};event_rows=[];period_rows=[];quantile_rows=[]
        for phase,folder in [('pilot',PILOT),('expanded',EXPANDED)]:
            for name in ('pca','iforest','catch-score'):
                record=read_json(folder/name/'metrics.json')
                score=np.load(folder/name/'test_scores.npy')[:len(labels)]
                cal=np.load(folder/name/'calibration_scores.npy')
                prediction=score>record['threshold']
                tag=f'{phase}/{name}'
                event_rows.extend(coverage(labels,prediction,tag))
                parts={'test_normal':score[labels==0],'test_anomaly':score[labels==1]}
                if phase=='expanded':
                    assert len(cal)==53248
                    parts.update(reference=cal[:26624],threshold=cal[26624:])
                    predictions[name]=prediction
                    scores_by_model[name]=score
                else:
                    parts['pilot_calibration']=cal
                for period,values in parts.items():
                    quantile_rows.append({'model':tag,'period':period,'points':len(values),
                                          'median':float(np.median(values)),'q95':float(np.quantile(values,.95)),
                                          'q99':float(np.quantile(values,.99)),
                                          'fraction_above_frozen_threshold':float((values>record['threshold']).mean())})
                for a in range(0,len(labels),3600):
                    b=min(a+3600,len(labels));normal=labels[a:b]==0
                    period_rows.append({'model':tag,'test_start':a,'test_end':b,'normal_points':int(normal.sum()),
                                        'normal_point_fpr':float(prediction[a:b][normal].mean()) if normal.any() else None})
        events=pd.DataFrame(event_rows);events.to_csv(OUT/'events_corrected.csv',index=False)
        events.groupby('model').agg(events=('hit','size'),events_hit=('hit','sum'),
                                   mean_coverage=('coverage','mean'),median_coverage=('coverage','median'),
                                   central_half_mean=('central_half_coverage','mean')).to_csv(OUT/'event_summary.csv')
        pd.DataFrame(period_rows).to_csv(OUT/'hourly_normal_fpr.csv',index=False)
        pd.DataFrame(quantile_rows).to_csv(OUT/'score_periods.csv',index=False)
        pca=predictions['pca'];catch=predictions['catch-score']
        complement={
            'catch_only_true_positive_points':int((catch & ~pca & (labels==1)).sum()),
            'catch_only_false_positive_points':int((catch & ~pca & (labels==0)).sum()),
            'pca_only_true_positive_points':int((pca & ~catch & (labels==1)).sum()),
            'pca_only_false_positive_points':int((pca & ~catch & (labels==0)).sum()),
            'interpretation':'Overlap diagnosis at already-frozen standalone thresholds, not an evaluated union/optimized fusion method.'}
        write_json(OUT/'complementarity.json',complement)
        write_json(OUT/'scope.json',{
            'heldout_test2_used':False,'expanded_training_completed':True,
            'correction':'Old short-event interior field could leave one middle point for odd durations. Corrected 2048-edge interior is undefined for events <=4096. Full event coverage and all pointwise metrics unaffected. Central-half coverage is separately named.',
            'bridge':'Pilot original threshold -> SAME pilot model with new normal-only threshold -> expanded model with that same normal time period. Reverse expanded-model/old-calibration cell omitted because old calibration overlaps expanded fit.',
            'parameter_selection':'None; all bridge rows reported. No test labels change thresholds or models.'})
        (OUT/'diagnose_expanded.py').write_text(Path(__file__).read_text())
        write_json(OUT/'status.json',{'status':'COMPLETED','job_id':os.environ.get('SLURM_JOB_ID')})
        print(pd.DataFrame(rows).to_string(index=False),flush=True)
        print(events.groupby('model').coverage.agg(['mean','median']).to_string(),flush=True)
        print(json.dumps(complement,indent=2),flush=True)
    except Exception:
        write_json(OUT/'status.json',{'status':'FAILED','traceback':traceback.format_exc()})
        raise


if __name__=='__main__':
    main()
