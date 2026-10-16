"""Saved-score/rank verification and all-eligible-event variability audit."""
import json
import os
from pathlib import Path
import pickle
import traceback

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, f1_score

from audit_normal import read_features, write_json
from tracking_common import ROOT

HERE = Path(__file__).parent
SOURCE = ROOT/'results/context/real-attack-screen-2021'
OUT = ROOT/'results/context/localization-diagnosis-2021'
OLD = {1:ROOT/'results/hai/expanded-2021',2:ROOT/'results/hai/test2-confirmation-v2-2021'}


def main():
    OUT.mkdir(parents=True,exist_ok=False)
    for name in ['diagnose_localization.py','LOCALIZATION_DIAGNOSIS.md']:
        (OUT/name).write_bytes((HERE/name).read_bytes())
    write_json(OUT/'status.json',{'status':'RUNNING','job_id':os.environ.get('SLURM_JOB_ID')})
    try:
        cfg = json.loads((HERE/'pilot_config.json').read_text())
        targets = cfg['targets']
        with (ROOT/'results/context/trained-mask-screen-2021/scaler.pkl').open('rb') as stream:
            scaler = pickle.load(stream)
        assert list(scaler.feature_names_in_[:15]) == targets
        metrics = pd.read_csv(SOURCE/'metrics.csv')
        events = pd.read_csv(SOURCE/'events_and_localization.csv',keep_default_na=False)
        assert events.direct_eligible.dtype == bool
        traces,checks,rows = [],[],[]
        for record in (1,2):
            labels = np.load(OLD[record]/'labels.npy')
            raw = read_features(ROOT/f'dataset/hai-23.05/hai-test{record}.csv',86).iloc[:len(labels)]
            for metric in metrics[metrics.record == record].itertuples(index=False):
                score = np.load(SOURCE/f'{metric.model}_test{record}_scores.npy')
                pred = score > metric.threshold_unchanged
                assert abs(average_precision_score(labels,score)-metric.ap) < 1e-12
                assert abs(f1_score(labels,pred)-metric.f1) < 1e-12
                path = SOURCE/f'{metric.model}_test{record}_residuals.npy'
                if not path.exists():
                    continue
                residual = np.load(path).astype(np.float64)
                assert residual.shape == (len(labels),15)
                difference = float(np.max(np.abs(np.square(residual).mean(1)-score)))
                assert difference == 0
                checks.append({'model':metric.model,'record':record,'score_max_difference':difference})
                for event in events[(events.model==metric.model)&(events.record==record)&events.direct_eligible].itertuples(index=False):
                    a,b = event.start,event.end_exclusive
                    assert bool(pred[a:b].any()) == bool(event.hit)
                    error = np.square(residual[a:b]).mean(0)
                    ranked = pd.Series(error,index=targets).sort_values(ascending=False,kind='stable')
                    assert list(ranked.index) == event.ranked_channels.split(';')
                    prior_start = max(0,a-(b-a))
                    prior_error = np.square(residual[prior_start:a]).mean(0)
                    prior_top = targets[int(np.argmax(prior_error))]
                    for truth in event.truth.split(';'):
                        j = targets.index(truth)
                        y = raw[truth].iloc[a:b].to_numpy()
                        before = raw[truth].iloc[prior_start:a].to_numpy()
                        counts = pd.Series(y).value_counts()
                        rows.append({'model':metric.model,'record':record,'attack_id':event.attack_id,'target':truth,
                            'duration':len(y),'event_unique_values':len(counts),
                            'event_modal_value_fraction':float(counts.iloc[0]/len(y)),
                            'event_adjacent_repeat_fraction':float((np.diff(y)==0).mean()),
                            'event_std_raw':float(y.std()),'preceding_std_raw':float(before.std()),
                            'event_std_over_fit_std':float(y.std()/scaler.scale_[j]),
                            'preceding_contains_attack':bool(labels[prior_start:a].any()),
                            'true_target_rank':list(ranked.index).index(truth)+1,
                            'true_target_mse':float(error[j]),'true_target_energy_share':float(error[j]/error.sum()),
                            'top1':ranked.index[0],'top1_mse':float(ranked.iloc[0]),
                            'preceding_top1':prior_top,'top1_unchanged_from_preceding':ranked.index[0]==prior_top,
                            'event_hit':bool(event.hit),'coverage':float(event.coverage)})
                    if metric.model in ('catch-strict-frequency','pca') and event.attack_id in ('A102','A202'):
                        stop = min(len(raw),b+(b-a))
                        sample = raw[targets].iloc[prior_start:stop].copy()
                        sample['label'] = labels[prior_start:stop]
                        sample['score'] = score[prior_start:stop]
                        sample['threshold'] = metric.threshold_unchanged
                        sample.to_csv(OUT/f'{metric.model}_{event.attack_id}_trace.csv',index_label='timestamp')
        pd.DataFrame(checks).to_csv(OUT/'score_replay.csv',index=False)
        table = pd.DataFrame(rows)
        table.to_csv(OUT/'all_eligible_target_diagnostics.csv',index=False)
        eligible_names = sorted(set(table.target))
        synthetic=[]
        for name,folder in [('finite',ROOT/'results/context/trained-mask-screen-2021'),
                            ('strict',ROOT/'results/context/strict-mask-screen-2021')]:
            for path in folder.glob('*/partial_shift_cases.csv'):
                data = pd.read_csv(path)
                data = data[data.target.isin(eligible_names)].copy()
                data['semantics'] = name
                synthetic.append(data)
        synthetic=pd.concat(synthetic,ignore_index=True)
        synthetic.groupby(['semantics','model','record']).agg(cases=('hit','size'),hit1=('target_hit1','mean'),
            joint1=('joint_hit1','mean'),new_coverage=('new_alarm_coverage','mean')).to_csv(OUT/'matched_target_synthetic_summary.csv')
        write_json(OUT/'summary.json',{'score_replays':len(checks),'score_max_difference':max(x['score_max_difference'] for x in checks),
            'rank_replay':'all8 residual-based candidates x13 eligible events matched exactly',
            'eligible_target_names':eligible_names,'no_models_or_thresholds_changed':True,
            'interpretation':'Descriptive variability and background comparison; no physical-cause attribution.'})
        write_json(OUT/'status.json',{'status':'COMPLETED','job_id':os.environ.get('SLURM_JOB_ID')})
        print(table[table.model=='catch-strict-frequency'][['attack_id','target','event_unique_values','event_std_raw','preceding_std_raw','true_target_rank','top1','preceding_top1']].to_string(index=False),flush=True)
    except Exception:
        write_json(OUT/'status.json',{'status':'FAILED','traceback':traceback.format_exc()})
        raise


if __name__=='__main__':
    main()
