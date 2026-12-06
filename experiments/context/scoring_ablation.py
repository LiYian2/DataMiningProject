"""Fixed time/frequency/joint scoring of saved residuals; no model fitting."""
import json
import os
from pathlib import Path
import pickle
import sys
import time
import traceback
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score, f1_score

from audit_normal import write_json
from tracking_common import ROOT, normal_record, sha

sys.path.insert(0,str(ROOT/'CATCH'))
from ts_benchmark.baselines.catch.utils.fre_rec_loss import frequency_criterion

HERE = Path(__file__).parent
SOFT = ROOT/'results/context/trained-mask-screen-2021'
STRICT = ROOT/'results/context/strict-mask-screen-2021'
ATTACK = ROOT/'results/context/real-attack-screen-2021'
OUT = ROOT/'results/context/scoring-ablation-v2-2021'
OLD = {1:ROOT/'results/hai/expanded-2021',2:ROOT/'results/hai/test2-confirmation-v2-2021'}


def frequency_energy(residual):
    assert len(residual)%2048 == 0
    windows = residual.reshape(-1,2048,15)
    result = np.zeros_like(windows,dtype=np.float64)
    count = np.zeros(2048,dtype=int)
    starts = range(0,2048-256+1,32)
    for a in starts: count[a:a+256] += 1
    assert (count > 0).all()
    zero_patches = 0
    for first in range(0,len(windows),8):
        block = windows[first:first+8]
        target = result[first:first+8]
        for a in starts:
            energy = np.abs(np.fft.fft(block[:,a:a+256],axis=1)).mean(1)
            zero_patches += int((energy == 0).sum())
            target[:,a:a+256] += energy[:,None,:]
        target /= count[None,:,None]
    assert np.isfinite(result).all()
    return result.reshape(residual.shape),zero_patches


def original_normal_time_score(residual):
    """Recreate the window/Fortran layout used before normal residuals were saved.

    np.save packs the non-contiguous three-dimensional stack in C order. Restore
    the original reduction order for exact replay; no tolerance is relaxed.
    """
    windows = residual.reshape(-1,2048,15)
    original_layout = np.stack([np.asfortranarray(window) for window in windows])
    return np.square(original_layout).mean(2).ravel()


def main():
    OUT.mkdir(parents=True,exist_ok=False)
    for name in ['scoring_ablation.py','SCORING_ABLATION_PROTOCOL.md']:
        (OUT/name).write_bytes((HERE/name).read_bytes())
    write_json(OUT/'status.json',{'status':'RUNNING','job_id':os.environ.get('SLURM_JOB_ID')})
    try:
        begin = time.perf_counter()
        torch.set_num_threads(4)
        cfg = json.loads((SOFT/'pilot_config.json').read_text())
        config = SimpleNamespace(**json.loads((SOFT/'backbone_config.json').read_text()))
        # High-precision check; the upstream criterion's temporary zeros use the
        # default dtype, which must match this float64 reference fixture.
        torch.set_default_dtype(torch.float64)
        fixture = np.random.default_rng(2021).normal(size=(2048,15))
        expected = frequency_criterion(config)(torch.from_numpy(fixture[None]),torch.zeros(1,2048,15)).numpy()[0]
        actual,_ = frequency_energy(fixture)
        difference = float(np.max(np.abs(actual-expected)))
        assert difference < 1e-10
        zero,_ = frequency_energy(np.zeros_like(fixture)); assert np.all(zero == 0)
        upstream_zero = frequency_criterion(config)(torch.zeros(1,2048,15),torch.zeros(1,2048,15))
        write_json(OUT/'fixture_checks.json',{'random_fixture_max_difference':difference,
            'zero_reconstruction_score':0,'upstream_zero_all_finite':bool(torch.isfinite(upstream_zero).all()),
            'denominator':'geometric covering patch count; no NaN replacement'})
        torch.set_default_dtype(torch.float32)
        with (ROOT/'results/context/conditional-pilot-2021/models.pkl').open('rb') as stream: pca=pickle.load(stream)
        raw = {i:normal_record(i) for i in (1,2,3)}
        normal_residual = {}
        for period,frame in [('threshold',raw[1].iloc[cfg['threshold_start']:cfg['threshold_end']]),
                             ('train2',raw[2]),('train3',raw[3])]:
            frame=frame.iloc[:len(frame)//2048*2048]
            y=pca['target_scaler'].transform(frame[cfg['targets']])
            normal_residual[period]=y-pca['pca'].inverse_transform(pca['pca'].transform(y))
        del raw
        candidates=[('catch-'+m,SOFT/m) for m in ['frequency','shared','independent','dependent']]
        candidates += [('catch-strict-'+m,STRICT/m) for m in ['frequency','shared','independent']]
        candidates += [('pca',None)]
        labels={i:np.load(OLD[i]/'labels.npy') for i in (1,2)}
        event_table=pd.read_csv(ROOT/'results/context/attack-eligibility/event_eligibility.csv',keep_default_na=False)
        previous=pd.read_csv(ATTACK/'metrics.csv')
        normal_rows,metric_rows,event_rows,zero_rows,source_hashes=[],[],[],[],{}
        replay_rows=[]
        for name,folder in candidates:
            limits={}
            for period in ['threshold','train2','train3','test1','test2']:
                if period.startswith('test'):
                    path=ATTACK/f'{name}_{period}_residuals.npy'
                    residual=np.load(path).astype(np.float64)
                    source_hashes[str(path.relative_to(ROOT))]=sha(path)
                elif name=='pca': residual=normal_residual[period]
                else:
                    path=folder/f'{period}_residuals.npy'
                    residual=np.load(path).reshape(-1,15).astype(np.float64)
                    source_hashes[str(path.relative_to(ROOT))]=sha(path)
                time_energy=np.square(residual)
                freq,zero_count=frequency_energy(residual)
                zero_rows.append({'model':name,'period':period,'zero_energy_patches':zero_count})
                for scoring,energy in [('time',time_energy),('frequency',freq),('joint',time_energy+.05*freq)]:
                    score=energy.mean(1)
                    if scoring=='time' and not period.startswith('test') and name!='pca':
                        original=original_normal_time_score(residual)
                        expected=np.load(folder/f'{period}_scores.npy')
                        replay_rows.append({'model':name,'period':period,
                            'flattened_layout_max_difference':float(np.max(np.abs(score-expected))),
                            'restored_layout_max_difference':float(np.max(np.abs(original-expected)))})
                        pd.DataFrame(replay_rows).to_csv(OUT/'normal_reduction_replay.csv',index=False)
                        score=original
                    if period=='threshold': limits[scoring]=float(np.quantile(score,.99))
                    pred=score>limits[scoring]
                    np.save(OUT/f'{name}_{scoring}_{period}_scores.npy',score)
                    if not period.startswith('test'):
                        normal_rows.append({'model':name,'scoring':scoring,'period':period,'points':len(score),
                            'normal_fpr':float(pred.mean()),'threshold':limits[scoring],
                            'false_alarm_episodes_per_hour':int(np.diff(np.r_[False,pred].astype(int)).clip(0).sum())/(len(score)/3600)})
                        if scoring=='time' and name!='pca':
                            assert np.array_equal(score,np.load(folder/f'{period}_scores.npy'))
                        continue
                    record=int(period[-1]); y=labels[record]
                    assert len(score)==len(y)
                    if scoring=='time':
                        assert np.array_equal(score,np.load(ATTACK/f'{name}_{period}_scores.npy'))
                        expected_threshold=float(previous[(previous.model==name)&(previous.record==record)].iloc[0].threshold_unchanged)
                        assert abs(limits[scoring]-expected_threshold)<1e-12
                    fp=pred & (y==0)
                    local=[]
                    for event in event_table[event_table.record==record].itertuples(index=False):
                        a,b=event.start_index,event.end_exclusive
                        hit=bool(pred[a:b].any())
                        row={'model':name,'scoring':scoring,'record':record,'attack_id':event.attack_id,
                             'hit':hit,'coverage':float(pred[a:b].mean()),'direct_eligible':bool(event.direct_eligible)}
                        if event.direct_eligible:
                            truth=set(event.direct_scored_targets.split(';'))
                            rank=np.argsort(-energy[a:b].mean(0),kind='stable')
                            names=[cfg['targets'][j] for j in rank]
                            row['ranked_channels']=';'.join(names)
                            for k in (1,3,5):
                                found=len(set(names[:k])&truth)
                                row[f'hit{k}']=bool(found)
                                row[f'recall{k}']=found/len(truth)
                                row[f'joint{k}']=hit and bool(found)
                        event_rows.append(row); local.append(row)
                    metric_rows.append({'model':name,'scoring':scoring,'record':record,
                        'ap':float(average_precision_score(y,score)),'f1':float(f1_score(y,pred)),
                        'normal_fpr':float(pred[y==0].mean()),'threshold':limits[scoring],
                        'false_alarm_episodes_per_normal_hour':int(np.diff(np.r_[False,fp].astype(int)).clip(0).sum())/((y==0).sum()/3600),
                        'events_hit':sum(x['hit'] for x in local),'events':len(local),
                        'event_macro_coverage':float(np.mean([x['coverage'] for x in local])),
                        'event_median_coverage':float(np.median([x['coverage'] for x in local]))})
            print('Scored all forms:',name,flush=True)
        pd.DataFrame(normal_rows).to_csv(OUT/'normal_transfer.csv',index=False)
        pd.DataFrame(metric_rows).to_csv(OUT/'metrics.csv',index=False)
        events=pd.DataFrame(event_rows)
        events.to_csv(OUT/'events_and_localization.csv',index=False)
        fields={'eligible_events':('attack_id','size')}
        for k in (1,3,5):
            for key in [f'hit{k}',f'recall{k}',f'joint{k}']: fields[key]=(key,'mean')
        events[events.direct_eligible].groupby(['model','scoring']).agg(**fields).to_csv(OUT/'localization_all13.csv')
        pd.DataFrame(zero_rows).to_csv(OUT/'zero_patch_counts.csv',index=False)
        write_json(OUT/'manifest.json',{'source_residual_sha256':source_hashes,'joint_weight':.05,
            'frequency_patch':256,'frequency_stride':32,'training_updates':0,'train4_used':False,
            'elapsed_seconds':time.perf_counter()-begin,'protocol_sha256':sha(HERE/'SCORING_ABLATION_PROTOCOL.md'),
            'time_scores_and_thresholds_replay':'exact scores, threshold tolerance1e-12',
            'v2_change':'Restore original normal-window reduction layout; failed13094295 retained, no tolerance relaxation.',
            'evaluation_role':'exploratory; all8models x3score forms reported without label selection'})
        write_json(OUT/'status.json',{'status':'COMPLETED','job_id':os.environ.get('SLURM_JOB_ID')})
    except Exception:
        write_json(OUT/'status.json',{'status':'FAILED','traceback':traceback.format_exc()})
        raise


if __name__=='__main__': main()
