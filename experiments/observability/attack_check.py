"""One frozen exploratory check of a simple scoring lead; predictions before labels."""
import json
import os
import pickle
import time
import traceback

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score, precision_recall_fscore_support

from common import ROOT, HERE, dataset, sha, write_json


def score(x, pca, scale, forest):
    residual=np.ascontiguousarray(x-pca.inverse_transform(pca.transform(x)),dtype=np.float32)
    raw=np.square(residual.astype(np.float64));scaled=raw/scale
    return ({'pca-q':raw.mean(1),'pca-q-raw-max':raw.max(1),
             'pca-q-rms-mean':scaled.mean(1),'pca-q-rms-max':scaled.max(1),
             'iforest':-forest.score_samples(x)}, {'pca-q':raw,'pca-q-raw-max':raw,
             'pca-q-rms-mean':scaled,'pca-q-rms-max':scaled}, residual)


def runs(labels):
    edges=np.diff(np.r_[False,labels,False].astype(int))
    return list(zip(np.flatnonzero(edges==1),np.flatnonzero(edges==-1)))


def main():
    out=ROOT/'results/observability/attack-check-v1';out.mkdir(parents=True,exist_ok=False)
    for f in ('attack_check.py','attack_check.sbatch','EXPLORATORY_ATTACK_FREEZE.md','common.py'):(out/f).write_bytes((HERE/f).read_bytes())
    write_json(out/'status.json',dict(status='RUNNING',job_id=os.environ.get('SLURM_JOB_ID')))
    begin=time.perf_counter()
    try:
        frozen={};models={};scales={};columns={};scalers={};thresholds={}
        for ds in ('hai','swat'):
            base=ROOT/'results/observability'/f'{ds}-cpu-v1'
            audit=ROOT/'results/observability/scale-audit-v1'/ds
            with (base/'models.pkl').open('rb') as f:models[ds]=pickle.load(f)
            with (base/'scaler.pkl').open('rb') as f:scalers[ds]=pickle.load(f)
            scales[ds]=np.maximum(np.load(audit/'validation_second_moments.npz')['pca-q'],1e-12)
            thresholds[ds]={k:v for k,v in json.loads((audit/'calibration.json').read_text())['thresholds'].items() if k.startswith('pca-q')}
            thresholds[ds]['iforest']=json.loads((base/'calibration.json').read_text())['thresholds']['iforest']
            data=dataset(ds);columns[ds]=data['columns'];cal=[]
            for period,(r,a,b) in data['periods'].items():
                if period.startswith('calibration') or period=='development':
                    s,_,_=score(data['arrays'][r][a:b],models[ds]['pca'],scales[ds],models[ds]['if'])
                    if period.startswith('calibration'):cal.append(s['pca-q-raw-max'])
                    if period=='development':
                        old=np.load(audit/'development_scores.npz')
                        for m in ('pca-q','pca-q-rms-mean','pca-q-rms-max'):assert np.array_equal(s[m],old[m])
            thresholds[ds]['pca-q-raw-max']=float(np.quantile(np.concatenate(cal),.99))
            frozen[ds]={str(p.relative_to(ROOT)):sha(p) for p in (base/'models.pkl',base/'scaler.pkl',
                         audit/'validation_second_moments.npz',audit/'calibration.json')}
        catch=ROOT/'results/relations/catch-context-2021/existing'
        thresholds['hai']['catch-time']=json.loads((catch/'thresholds.json').read_text())['time']
        frozen['hai'][str((catch/'thresholds.json').relative_to(ROOT))]=sha(catch/'thresholds.json')
        write_json(out/'source_freeze.json',dict(sources=frozen,thresholds=thresholds,normal_replay_exact=True,
                   protocol_sha256=sha(HERE/'EXPLORATORY_ATTACK_FREEZE.md'),attack_labels_read=False))
        predictions=[]
        for ds,record in [('hai',1),('hai',2),('swat',1)]:
            folder=out/f'{ds}-{record}';folder.mkdir()
            if ds=='hai':
                x=np.ascontiguousarray(np.load(ROOT/f'results/relations/attack-data-2021/test{record}_real.npy')[:,:15])
            else:
                raw=np.load(ROOT/'.cache/swat/features.npy',mmap_mode='r')[495000:495000+448512]
                x=np.ascontiguousarray(scalers[ds].transform(raw),dtype=np.float32)
            s,e,residual=score(x,models[ds]['pca'],scales[ds],models[ds]['if'])
            if ds=='hai':
                old=ROOT/'results/relations/attack-evaluation-2021'
                assert np.array_equal(residual,np.load(old/f'pca_test{record}_residuals.npy'))
                assert np.array_equal(s['pca-q'],np.load(old/f'pca-time_test{record}_scores.npy'))
                assert np.array_equal(s['iforest'],np.load(old/f'if_test{record}_scores.npy'))
                s['catch-time']=np.load(old/f'catch-existing-time_test{record}_scores.npy')
                ce=np.load(old/f'catch-existing_test{record}_residuals.npy').reshape(-1,15)
                e['catch-time']=np.square(ce.astype(np.float64))
                assert np.array_equal(s['catch-time'],e['catch-time'].mean(1))
            np.savez_compressed(folder/'scores.npz',**s)
            np.save(folder/'pca_residuals.npy',residual)
            predictions.append((ds,record,folder,s,e))
        write_json(out/'prediction_status.json',dict(status='ALL_PREDICTIONS_FIXED_BEFORE_LABELS'))
        eligibility=pd.read_csv(ROOT/'results/context/attack-eligibility/event_eligibility.csv',keep_default_na=False)
        all_metrics=[];all_events=[]
        for ds,record,folder,scores,energies in predictions:
            if ds=='hai':
                old_label=ROOT/('results/hai/expanded-2021' if record==1 else 'results/hai/test2-confirmation-v2-2021')
                labels=np.load(old_label/'labels.npy').astype(bool)
                event_info=eligibility[eligibility.record==record]
                events=[dict(attack_id=row.attack_id,start=int(row.start_index),end=int(row.end_exclusive),
                             eligible=bool(row.direct_eligible),truth=row.direct_scored_targets) for row in event_info.itertuples(index=False)]
                truth=np.zeros(len(labels),dtype=bool)
                for event in events:truth[event['start']:event['end']]=True
                assert np.array_equal(labels,truth)
            else:
                labels=np.load(ROOT/'.cache/swat/labels.npy',mmap_mode='r')[495000:495000+448512].astype(bool)
                events=[dict(attack_id=f'label-run-{k+1}',start=int(a),end=int(b),eligible=False,truth='') for k,(a,b) in enumerate(runs(labels))]
            np.save(folder/'labels.npy',labels)
            y=labels[8:];negative=~y
            for model,values in scores.items():
                threshold=thresholds[ds][model];alarm=values>threshold
                assert len(values)==len(labels) and np.isfinite(values).all()
                precision,recall,f1,_=precision_recall_fscore_support(y,alarm[8:],average='binary',zero_division=0)
                erows=[]
                for event in events:
                    a,b=event['start'],event['end'];covered=alarm[a:b]
                    row=dict(dataset=ds,record=record,model=model,**event,duration=b-a,
                             hit=bool(covered.any()),coverage=float(covered.mean()))
                    if event['eligible'] and model in energies:
                        ranked=np.argsort(-energies[model][a:b].mean(0),kind='stable')
                        names=[columns[ds][j] for j in ranked];truth=set(event['truth'].split(';'))
                        row['ranked_channels']=';'.join(names)
                        for k in (1,3,5):
                            hit=len(set(names[:k])&truth)
                            row[f'hit{k}']=hit>0;row[f'recall{k}']=hit/len(truth);row[f'joint{k}']=bool(covered.any() and hit>0)
                    erows.append(row);all_events.append(row)
                false_alarm=alarm[8:]&negative
                episodes=int(np.diff(np.r_[False,false_alarm].astype(int)).clip(0).sum())
                all_metrics.append(dict(dataset=ds,record=record,model=model,points=len(y),positives=int(y.sum()),
                    ap=float(average_precision_score(y,values[8:])),roc_auc=float(roc_auc_score(y,values[8:])),
                    precision=float(precision),recall=float(recall),f1=float(f1),normal_fpr=float(alarm[8:][negative].mean()),
                    episodes_per_normal_hour=episodes/(negative.sum()/3600),threshold=threshold,events=len(erows),
                    events_hit=sum(r['hit'] for r in erows),event_macro_coverage=float(np.mean([r['coverage'] for r in erows])),
                    event_median_coverage=float(np.median([r['coverage'] for r in erows]))))
        pd.DataFrame(all_metrics).to_csv(out/'metrics.csv',index=False)
        ev=pd.DataFrame(all_events);ev.to_csv(out/'events.csv',index=False)
        ev[ev.eligible&ev.model.ne('iforest')].groupby('model')[['hit1','hit3','hit5','joint1','joint3','joint5','recall1','recall3','recall5']].mean().to_csv(out/'localization_all13.csv')
        write_json(out/'manifest.json',dict(evaluation='Exploratory, attacks already observed; not held out',
                   models_fitted=0,train4_used=False,threshold_adaptations_from_attack=0,
                   elapsed_seconds=time.perf_counter()-begin,source_sha256=sha(HERE/'attack_check.py')))
        write_json(out/'status.json',dict(status='COMPLETED',job_id=os.environ.get('SLURM_JOB_ID')))
    except Exception:
        write_json(out/'status.json',dict(status='FAILED',job_id=os.environ.get('SLURM_JOB_ID'),traceback=traceback.format_exc()))
        raise


if __name__=='__main__':main()
