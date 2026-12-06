"""Post-hoc score/threshold decomposition; no new or rescued detector."""
import json
from pathlib import Path
import sys
import traceback

import numpy as np
import pandas as pd

from context_utility import ROOT, sha, write_json


def main():
    source=ROOT/'results/evidence_paths/context-utility-v1'
    out=ROOT/'results/evidence_paths/context-diagnosis-v1'
    out.mkdir(parents=True,exist_ok=False)
    write_json(out/'status.json',dict(status='RUNNING'))
    try:
        assert json.loads((source/'status.json').read_text())['status']=='COMPLETED'
        manifest=json.loads((source/'manifest.json').read_text())
        thresholds=json.loads((source/'thresholds.json').read_text())
        frozen={};cross=[];channel=[];counts=[]
        for period in manifest['periods']:
            errors={}; scores={}
            for mode in ('zero','real'):
                p=source/mode/f'{period}_residuals.npy';frozen[str(p.relative_to(ROOT))]=sha(p)
                errors[mode]=np.load(p); scores[mode]=np.square(errors[mode]).mean(1)
                assert np.array_equal(scores[mode],np.load(source/mode/f'{period}_scores.npy'))
                for rule in ('zero','real'):
                    cross.append(dict(period=period,score_source=mode,threshold_source=rule,
                        threshold=thresholds[rule],diagnostic_fpr=float((scores[mode]>thresholds[rule]).mean())))
            alarms={m:scores[m]>thresholds[m] for m in ('zero','real')}
            masks=dict(all=np.ones(len(scores['real']),dtype=bool),
                original_zero_alarm=alarms['zero'],original_real_alarm=alarms['real'],
                added_real_alarm=alarms['real']&~alarms['zero'],removed_zero_alarm=alarms['zero']&~alarms['real'])
            counts.append(dict(period=period,**{k:int(v.sum()) for k,v in masks.items()}))
            for subset,mask in masks.items():
                if not mask.any():continue
                for mode in ('zero','real'):
                    e=errors[mode][mask];energy=np.square(e);mean=energy.mean(0);bias=e.mean(0)
                    winners=energy.argmax(1)
                    for j,name in enumerate(manifest['target_names']):
                        channel.append(dict(period=period,subset=subset,mode=mode,target=name,points=int(mask.sum()),
                            mse=float(mean[j]),bias=float(bias[j]),bias_fraction=float(bias[j]**2/mean[j]) if mean[j] else None,
                            energy_fraction=float(mean[j]/mean.sum()),maximum_winner_fraction=float((winners==j).mean())))
        pd.DataFrame(cross).to_csv(out/'score_threshold_cross.csv',index=False)
        pd.DataFrame(channel).to_csv(out/'channel_decomposition.csv',index=False)
        pd.DataFrame(counts).to_csv(out/'alarm_sets.csv',index=False)
        (out/'context_diagnose.py').write_bytes(Path(__file__).read_bytes())
        write_json(out/'manifest.json',dict(source_manifest=sha(source/'manifest.json'),input_hashes=frozen,
            source_sha256=sha(Path(__file__)),python=sys.version,training=False,threshold_updates=0,
            interpretation='Descriptive cross-threshold counterfactuals only; original candidates/alarms unchanged.',
            attack_data_used=False,train4_used=False))
        write_json(out/'status.json',dict(status='COMPLETED'))
    except Exception:
        write_json(out/'status.json',dict(status='FAILED',traceback=traceback.format_exc()));raise


if __name__=='__main__':main()
