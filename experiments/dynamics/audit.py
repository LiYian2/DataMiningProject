"""Post-pilot normal-only decomposition; never changes a detector or threshold."""
import json
import os
from pathlib import Path
import pickle
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'experiments/relations'))
from common import DATA, SPLITS, load_arrays, period_segments, sha, write_json


def main():
    source=ROOT/'results/dynamics/self-cross-v2-2021'
    out=ROOT/'results/dynamics/pilot-audit-2021'
    out.mkdir(parents=True,exist_ok=False)
    (out/'audit.py').write_bytes(Path(__file__).read_bytes())
    real,_=load_arrays()
    columns=json.loads((DATA/'columns.json').read_text())['all']
    with (DATA/'scaler.pkl').open('rb') as f: scaler=pickle.load(f)
    channel_rows, ablation_rows, union_rows, tracking_rows=[],[],[],[]
    for mode in ('dense','sparse','physical','shuffled'):
        folder=source/mode
        calibration=json.loads((folder/'calibration.json').read_text())
        threshold=calibration['thresholds'];reference=calibration['reference']
        for role,r,a,b in period_segments(real):
            for form in ('cross','corrected'):
                error=np.load(folder/f'{role}_{form}_residuals.npy').astype(float)
                energy=np.square(error)
                target=np.asarray(real[r][max(a,5):b,:15],dtype=float)
                total=energy.mean(0).sum()
                for i in range(15):
                    channel_rows.append(dict(model=mode,scoring=form,period=role,target=columns[i],
                        mean_residual=float(error[:,i].mean()),residual_sd=float(error[:,i].std()),
                        mse=float(energy[:,i].mean()),mse_share=float(energy[:,i].mean()/total),
                        bias_energy_share=float(error[:,i].mean()**2/energy[:,i].mean()),
                        raw_target_mean=float(target[:,i].mean()*scaler.scale_[i]+scaler.mean_[i]),
                        raw_prediction_mean=float((target[:,i]-error[:,i]).mean()*scaler.scale_[i]+scaler.mean_[i]),
                        raw_residual_mean=float(error[:,i].mean()*scaler.scale_[i])))
                if role=='train3':
                    original=energy.mean(1)
                    for i in range(15):
                        # Post-hoc influence diagnostic only: same15 denominator,
                        # same original threshold. This is NOT a selected method.
                        without=(energy.sum(1)-energy[:,i])/15
                        ablation_rows.append(dict(model=mode,scoring=form,removed_target=columns[i],
                            original_fpr=float((original>threshold[form]).mean()),
                            fixed_threshold_fpr_without_channel=float((without>threshold[form]).mean())))
        scores={key:np.load(folder/f'train3_{key}_scores.npy') for key in ('self','cross','dual')}
        a=scores['self']>threshold['dual']*reference['self']
        b=scores['cross']>threshold['dual']*reference['cross']
        assert np.array_equal(a|b,scores['dual']>threshold['dual'])
        union_rows.append(dict(model=mode,self_effective_threshold=threshold['dual']*reference['self'],
            cross_effective_threshold=threshold['dual']*reference['cross'],
            self_threshold_ratio=threshold['dual']*reference['self']/threshold['self'],
            cross_threshold_ratio=threshold['dual']*reference['cross']/threshold['cross'],
            self_only_alarm=float((a&~b).mean()),cross_only_alarm=float((b&~a).mean()),
            both_alarm=float((a&b).mean()),dual_fpr=float((a|b).mean())))
    valves=['FCV01','FCV02','FCV03','LCV01','PCV01','PCV02']
    for role,r,a,b in [('fit1',1,0,SPLITS['fit'][1]),('fit2',2,0,SPLITS['fit'][1]),*period_segments(real)]:
        for valve in valves:
            indices=[columns.index(f'P1_{valve}{suffix}') for suffix in ('D','Z')]
            raw=np.asarray(real[r][a:b,indices],dtype=float)*scaler.scale_[indices]+scaler.mean_[indices]
            tracking_rows.append(dict(period=role,valve=valve,command_mean=float(raw[:,0].mean()),
                command_sd=float(raw[:,0].std()),position_mean=float(raw[:,1].mean()),position_sd=float(raw[:,1].std()),
                tracking_mean=float((raw[:,1]-raw[:,0]).mean()),tracking_sd=float((raw[:,1]-raw[:,0]).std()),
                tracking_abs_q99=float(np.quantile(np.abs(raw[:,1]-raw[:,0]),.99))))
    pd.DataFrame(channel_rows).to_csv(out/'channel_decomposition.csv',index=False)
    pd.DataFrame(ablation_rows).to_csv(out/'posthoc_channel_influence.csv',index=False)
    pd.DataFrame(union_rows).to_csv(out/'dual_threshold_decomposition.csv',index=False)
    pd.DataFrame(tracking_rows).to_csv(out/'raw_tracking.csv',index=False)
    shifts=pd.read_csv(source/'target_shift_cases.csv')
    shifts['target_group']=np.where(shifts.channel.isin([0,1,2,6,8,9]),'valve','other')
    shifts.groupby(['model','scoring','duration','target_group'])[
        ['new_alarm_coverage','interior_new_coverage','joint_hit1','out_of_valve_bounds_fraction']
    ].mean().reset_index().to_csv(out/'shift_groups.csv',index=False)
    semantic=pd.read_csv(source/'valve_semantic_cases.csv')
    semantic.groupby(['model','scoring','kind','target'])[
        ['new_alarm_coverage','paired_position_rank','cross_output_rms','raw_delta']
    ].mean().reset_index().to_csv(out/'semantic_targets.csv',index=False)
    write_json(out/'status.json',dict(status='COMPLETED',job_id=os.environ.get('SLURM_JOB_ID'),
        source_manifest_sha256=sha(source/'manifest.json'),training=False,detectors_changed=False,
        all_channel_removals_posthoc_diagnostics=True,attack_data_used=False,train4_used=False))


if __name__=='__main__': main()
