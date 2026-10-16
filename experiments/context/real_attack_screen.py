"""Frozen all-candidate exploratory attack evaluation; no fitting or selection."""
import gc
import json
import os
from pathlib import Path
import pickle
import time
import traceback
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score, roc_auc_score, precision_recall_fscore_support

from audit_normal import read_features, write_json
from tracking_common import ROOT, COMMANDS, sha
from tracking_if import features
from trained_mask import CATCHModel, infer
from trained_mask_model import MODES, install_control
from strict_mask_screen import strict_attention

HERE = Path(__file__).parent
SOFT = ROOT / 'results/context/trained-mask-screen-2021'
STRICT = ROOT / 'results/context/strict-mask-screen-2021'
IF = ROOT / 'results/context/tracking-if-2021'
PILOT = ROOT / 'results/context/conditional-pilot-2021'
OUT = ROOT / 'results/context/real-attack-screen-2021'
OLD = {1: ROOT / 'results/hai/expanded-2021', 2: ROOT / 'results/hai/test2-confirmation-v2-2021'}
N = {1: 53248, 2: 229376}


def threshold(table, mode, column='threshold'):
    row = table[table.model == mode]
    if 'period' in row.columns:
        row = row[row.period == 'threshold']
    assert len(row) == 1
    return float(row.iloc[0][column])


def main():
    OUT.mkdir(parents=True, exist_ok=False)
    for name in ['real_attack_screen.py', 'REAL_ATTACK_SCREEN_PROTOCOL.md', 'ATTACK_ELIGIBILITY_PROTOCOL.md', 'attack_catalog.csv']:
        (OUT/name).write_bytes((HERE/name).read_bytes())
    write_json(OUT/'status.json', {'status':'RUNNING','job_id':os.environ.get('SLURM_JOB_ID')})
    try:
        begin = time.perf_counter()
        torch.set_num_threads(4)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        for source in [SOFT,STRICT,IF,PILOT,ROOT/'results/context/attack-eligibility']:
            assert json.loads((source/'status.json').read_text())['status'] == 'COMPLETED'
        cfg = json.loads((SOFT/'pilot_config.json').read_text())
        config = SimpleNamespace(**json.loads((SOFT/'backbone_config.json').read_text()))
        with (SOFT/'scaler.pkl').open('rb') as stream: scaler = pickle.load(stream)
        with (IF/'models.pkl').open('rb') as stream: forests = pickle.load(stream)
        with (PILOT/'models.pkl').open('rb') as stream: cpu = pickle.load(stream)
        source_hashes = {}
        neural = [(mode,SOFT/mode,False) for mode in MODES]
        neural += [('strict-'+mode,STRICT/mode,True) for mode in ['frequency','shared','independent']]
        limits = {}
        for name, folder, strict in neural:
            meta = json.loads((folder/'manifest.json').read_text())
            checkpoint = folder/'checkpoint.pt'
            digest = sha(checkpoint); assert digest == meta['checkpoint_sha256']
            source_hashes[str(checkpoint.relative_to(ROOT))] = digest
            table = pd.read_csv(folder/'normal_transfer.csv')
            limits['catch-'+name] = threshold(table,meta['mode'])
        for mode in forests['models']:
            limits['if-'+mode] = float(forests['thresholds'][mode])
        limits['pca'] = threshold(pd.read_csv(PILOT/'normal_transfer.csv'),'pca')
        for path in [IF/'models.pkl',PILOT/'models.pkl',SOFT/'scaler.pkl',SOFT/'backbone_config.json',
                     ROOT/'results/context/attack-eligibility/event_eligibility.csv']:
            source_hashes[str(path.relative_to(ROOT))] = sha(path)
        assert len(limits) == 13
        write_json(OUT/'source_freeze.json', {'sources':source_hashes,'thresholds':limits,
            'protocol_sha256':sha(HERE/'REAL_ATTACK_SCREEN_PROTOCOL.md'),'test_noise_seeds':{1:22021,2:22022},
            'candidate_count':13,'training_updates':0,'threshold_updates':0})
        frames, data, metadata = {}, {}, {}
        for record in (1,2):
            meta = json.loads((OLD[record]/'data_manifest.json').read_text())
            path = ROOT/f'dataset/hai-23.05/hai-test{record}.csv'
            expected = next(x['sha256'] for x in meta['download']['files'] if x['file'] == path.name)
            assert sha(path) == expected
            frame = read_features(path,86)
            assert list(frame.columns) == meta['features']
            assert str(frame.index[0]) == meta['test_time' if record == 1 else 'time_range'][0]
            frames[record] = frame.iloc[:N[record]]
            data[record] = scaler.transform(frames[record][cfg['targets']+COMMANDS]).astype(np.float32)
            metadata[record] = {'points':N[record],'source_points':len(frame),'feature_sha256':expected,
                'start':str(frame.index[0]),'evaluated_end':str(frames[record].index[-1])}
        # All predictions are written before any labels are loaded below.
        for name,folder,is_strict in neural:
            model = CATCHModel(config).cuda().eval()
            install_control(model,name.removeprefix('strict-'))
            handles = strict_attention(model) if is_strict else []
            model.load_state_dict(torch.load(folder/'checkpoint.pt',map_location='cpu',weights_only=True))
            for record, values in data.items():
                residual = []
                for w in range(len(values)//2048):
                    error,_,_ = infer(model,values[w*2048:(w+1)*2048],2021+1000000*record+w)
                    residual.append(error)
                residual = np.concatenate(residual)
                score = np.square(residual).mean(1)
                assert np.isfinite(score).all()
                np.save(OUT/f'catch-{name}_test{record}_scores.npy',score)
                # The network residual originated in float32; this preserves it exactly.
                np.save(OUT/f'catch-{name}_test{record}_residuals.npy',residual.astype(np.float32))
            for h in handles: h.remove()
            del model; gc.collect(); torch.cuda.empty_cache()
            print('Scored',name,flush=True)
        for record,frame in frames.items():
            raw = frame[cfg['targets']].to_numpy()
            command = frame[COMMANDS].to_numpy()
            noise = np.random.default_rng(22020+record).normal(size=(len(frame),6))
            for mode,fit in forests['models'].items():
                x = features(mode,raw,command,noise,{'target_scaler':forests['target_scaler']},
                             forests['models'],forests['positions'])
                score = -fit['forest'].score_samples(x)
                assert np.isfinite(score).all()
                np.save(OUT/f'if-{mode}_test{record}_scores.npy',score)
            y = cpu['target_scaler'].transform(frame[cfg['targets']])
            residual = y-cpu['pca'].inverse_transform(cpu['pca'].transform(y))
            np.save(OUT/f'pca_test{record}_scores.npy',np.square(residual).mean(1))
            np.save(OUT/f'pca_test{record}_residuals.npy',residual)
        write_json(OUT/'prediction_status.json',{'status':'ALL13_PREDICTED_BEFORE_LABEL_LOAD'})

        eligibility = pd.read_csv(ROOT/'results/context/attack-eligibility/event_eligibility.csv',keep_default_na=False)
        rows,events = [], []
        for record in (1,2):
            labels = np.load(OLD[record]/'labels.npy')
            assert len(labels) == N[record] and set(np.unique(labels)) == {0,1}
            record_events = eligibility[eligibility.record == record]
            truth = np.zeros(len(labels),bool)
            for event in record_events.itertuples(index=False):
                truth[event.start_index:event.end_exclusive] = True
            assert np.array_equal(truth,labels.astype(bool))
            for name,limit in limits.items():
                score = np.load(OUT/f'{name}_test{record}_scores.npy')
                assert len(score) == len(labels) and np.isfinite(score).all()
                prediction = score > limit
                precision,recall,f1,_ = precision_recall_fscore_support(labels,prediction,average='binary',zero_division=0)
                fp = prediction & ~truth
                episodes = int(np.diff(np.r_[False,fp].astype(int)).clip(0).sum())
                residual_path = OUT/f'{name}_test{record}_residuals.npy'
                residual = np.load(residual_path).astype(np.float64) if residual_path.exists() else None
                model_events = []
                for event in record_events.itertuples(index=False):
                    a,b = event.start_index,event.end_exclusive
                    hit = bool(prediction[a:b].any())
                    row = {'model':name,'record':record,'attack_id':event.attack_id,'start':a,'end_exclusive':b,
                        'duration':b-a,'hit':hit,'coverage':float(prediction[a:b].mean()),
                        'direct_eligible':bool(event.direct_eligible),'truth':event.direct_scored_targets}
                    if residual is not None and event.direct_eligible:
                        targets = set(event.direct_scored_targets.split(';'))
                        order = np.argsort(-np.square(residual[a:b]).mean(0),kind='stable')
                        ranking = [cfg['targets'][j] for j in order]
                        row['ranked_channels'] = ';'.join(ranking)
                        for k in (1,3,5):
                            found = len(set(ranking[:k]) & targets)
                            row[f'hit{k}'] = found > 0
                            row[f'recall{k}'] = found/len(targets)
                            row[f'joint{k}'] = hit and found > 0
                    events.append(row); model_events.append(row)
                rows.append({'model':name,'record':record,'points':len(labels),'positives':int(labels.sum()),
                    'ap':float(average_precision_score(labels,score)),'roc_auc':float(roc_auc_score(labels,score)),
                    'precision':float(precision),'recall':float(recall),'f1':float(f1),
                    'normal_fpr':float(prediction[~truth].mean()),
                    'false_alarm_episodes_per_normal_hour':episodes/(int((~truth).sum())/3600),
                    'threshold_unchanged':limit,'events':len(model_events),
                    'events_hit':sum(x['hit'] for x in model_events),
                    'event_macro_coverage':float(np.mean([x['coverage'] for x in model_events])),
                    'event_median_coverage':float(np.median([x['coverage'] for x in model_events]))})
        table = pd.DataFrame(events)
        table.to_csv(OUT/'events_and_localization.csv',index=False)
        eligible = table[table.direct_eligible & table.model.str.startswith(('catch-','pca'))]
        aggregations = {'eligible_events':('attack_id','size')}
        for k in (1,3,5):
            for field in [f'hit{k}',f'recall{k}',f'joint{k}']:
                aggregations[field]=(field,'mean')
        eligible.groupby(['model','record']).agg(**aggregations).to_csv(OUT/'localization_by_record.csv')
        eligible.groupby('model').agg(**aggregations).to_csv(OUT/'localization_all13.csv')
        pd.DataFrame(rows).to_csv(OUT/'metrics.csv',index=False)
        write_json(OUT/'manifest.json',{'data':metadata,'elapsed_seconds':time.perf_counter()-begin,
            'candidate_count':13,'train4_used':False,'training_updates':0,'threshold_updates':0,
            'evaluation_role':'Exploratory on already-observed attacks; no fresh attack holdout.',
            'localization_scope':'13 partly covered events, exact named measurement intersection; not complete root cause.'})
        write_json(OUT/'status.json',{'status':'COMPLETED','job_id':os.environ.get('SLURM_JOB_ID')})
        print(pd.DataFrame(rows)[['model','record','ap','f1','normal_fpr','events_hit','event_median_coverage']].to_string(index=False),flush=True)
    except Exception:
        write_json(OUT/'status.json',{'status':'FAILED','traceback':traceback.format_exc()})
        raise


if __name__ == '__main__':
    main()
