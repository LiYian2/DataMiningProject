"""One fixed held-out HAI evaluation. No model training or threshold estimation."""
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

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'experiments/swat'))
from run import baseline_scores, metrics, sha256, write_json
from provenance import read_provenance
from stable_mask import install_stable_mask
from ts_benchmark.baselines.catch.models.CATCH_model import CATCHModel
from ts_benchmark.utils.random_utils import fix_random_seed
from expanded import read_features
from diagnose_expanded import coverage
from residual_scoring import catch_residuals

SOURCE=ROOT/'results/hai/expanded-2021'
OUT=ROOT/'results/hai/test2-confirmation-v2-2021'


def read_json(path):return json.loads(path.read_text())


def main():
    OUT.mkdir(exist_ok=False)
    (OUT/Path(__file__).name).write_text(Path(__file__).read_text())
    write_json(OUT/'status.json',{'status':'RUNNING','job_id':os.environ.get('SLURM_JOB_ID')})
    try:
        torch.set_num_threads(int(os.environ.get('SLURM_CPUS_PER_TASK',4)))
        assert torch.cuda.is_available()
        freeze=Path(__file__).with_name('TEST2_FREEZE.md')
        directory=ROOT/'dataset/hai-23.05'
        download=read_json(directory/'test2_download_manifest.json')
        assert sha256(freeze)==download['frozen_protocol_sha256']
        for entry in download['files']:
            assert (directory/entry['file']).stat().st_size==entry['bytes']
            assert sha256(directory/entry['file'])==entry['sha256']
        test,stamps=read_features(directory/'hai-test2.csv')
        labels_frame=pd.read_csv(directory/'label-test2.csv')
        label_time=pd.to_datetime(labels_frame.timestamp)
        assert len(labels_frame)==len(test) and label_time.is_monotonic_increasing
        assert np.array_equal(label_time.to_numpy(),stamps.dt.floor('min').to_numpy())
        alignment=read_json(ROOT/'results/hai/test2-alignment-audit/alignment.json')
        assert alignment['every_row_matches_feature_timestamp_floored_to_minute']
        assert alignment['feature_rows']==alignment['label_rows']==len(test)
        write_json(OUT/'alignment.json',alignment)
        addendum=Path(__file__).with_name('TEST2_ALIGNMENT_ADDENDUM.md')
        (OUT/addendum.name).write_text(addendum.read_text())
        assert set(labels_frame.label.unique())=={0,1}
        training=read_json(SOURCE/'data_manifest.json')
        assert list(test.columns)==training['features']
        train_start,train_end=map(pd.Timestamp,training['train_time'])
        assert not stamps.between(train_start,train_end).any()
        n=len(test)//2048*2048
        write_json(OUT/'data_manifest.json',{'download':download,'full_points':len(test),
            'evaluated_points':n,'excluded_tail_points':len(test)-n,
            'excluded_tail_positive_points':int(labels_frame.label.iloc[n:].sum()),
            'features':list(test.columns),'time_range':[str(stamps.iloc[0]),str(stamps.iloc[-1])],
            'label_alignment':'Original row order; all230400 timestamps match at provided minute precision. Sub-minute ordering cannot be independently certified.'})
        provenance=read_provenance()
        catch_manifest=read_json(ROOT/'results/hai/channel-tail-2021/manifest.json')
        assert sha256(SOURCE/'catch-score/checkpoint.pt')==catch_manifest['checkpoint_sha256']
        rows=[];events=[]
        for name in ('pca','iforest','catch-score'):
            folder=OUT/name;folder.mkdir()
            threshold=read_json(SOURCE/name/'metrics.json')['threshold']
            source_meta=read_json(SOURCE/name/'metadata.json')
            begin=time.perf_counter()
            if name=='catch-score':
                fix_random_seed(2021)
                config=SimpleNamespace(**source_meta['hyperparameters'])
                assert config.score_lambda==0
                model=CATCHModel(config).cuda().eval()
                install_stable_mask(model.mask_generator)
                model.load_state_dict(torch.load(SOURCE/name/'checkpoint.pt',map_location='cpu',weights_only=True))
                with (SOURCE/name/'scaler.pkl').open('rb') as stream:scaler=pickle.load(stream)
                rng=torch.load(SOURCE/name/'inference_rng.pt',map_location='cpu',weights_only=True)
                torch.set_rng_state(rng['cpu']);torch.cuda.set_rng_state_all(rng['cuda'])
                residual,scores=catch_residuals(test,scaler,model,config)
                np.save(folder/'residuals.npy',residual)
            else:
                with (SOURCE/name/'model.pkl').open('rb') as stream:saved=pickle.load(stream)
                scores=baseline_scores(saved['model'],saved['scaler'].transform(test),name=='pca')
            elapsed=time.perf_counter()-begin
            assert len(scores)>=n and np.isfinite(scores).all()
            scores=scores[:n]
            labels=labels_frame.label.to_numpy()[:n]
            pred=scores>threshold
            result=metrics(labels,scores,pred)
            current=coverage(labels,pred,name)
            result.update(model=name,threshold=threshold,
                          macro_event_coverage=float(np.mean([row['coverage'] for row in current])),
                          median_event_coverage=float(np.median([row['coverage'] for row in current])),
                          load_and_inference_seconds=elapsed)
            np.save(folder/'test_scores.npy',scores)
            write_json(folder/'metrics.json',result)
            write_json(folder/'source_metadata.json',source_meta)
            rows.append(result);events.extend(current)
            pd.DataFrame(rows).to_csv(OUT/'summary.csv',index=False)
            print(json.dumps(result,indent=2),flush=True)
        pd.DataFrame(events).to_csv(OUT/'events.csv',index=False)
        np.save(OUT/'labels.npy',labels)
        write_json(OUT/'provenance.json',{'upstream_commit':provenance['commit'],
                 'frozen_protocol_sha256':sha256(freeze),'source_run':str(SOURCE),
                 'alignment_addendum_sha256':sha256(addendum),
                 'selection':'All three frozen models reported; no test2 fitting, tuning or recalibration.'})
        (OUT/freeze.name).write_text(freeze.read_text())
        (OUT/Path(__file__).name).write_text(Path(__file__).read_text())
        write_json(OUT/'status.json',{'status':'COMPLETED','job_id':os.environ.get('SLURM_JOB_ID')})
    except Exception:
        write_json(OUT/'status.json',{'status':'FAILED','traceback':traceback.format_exc()})
        raise


if __name__=='__main__':main()
