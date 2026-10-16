"""Expanded HAI development run with disjoint fit/validation/reference/threshold periods.

Only test1 is evaluated. This is a protocol-expansion check, not a pure causal
comparison with the short pilot. Preserve the pilot and all negative results.
"""
import argparse
import importlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import pickle
import sys
import time
import traceback

import numpy as np
import pandas as pd
import torch
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT/'experiments/swat'))
from run import metrics, baseline_scores, upstream_config, write_json, sha256, runs
from ts_benchmark.utils.random_utils import fix_random_seed

PROTOCOL = json.loads(Path(__file__).with_name('expanded_protocol.json').read_text())


def read_features(path, limit=None):
    frame = pd.read_csv(path,nrows=limit)
    stamps = pd.to_datetime(frame.pop('timestamp'))
    assert stamps.is_unique and stamps.diff().dropna().eq(pd.Timedelta(seconds=1)).all()
    assert frame.shape[1] == 86 and not any('label' in c.lower() or 'attack' in c.lower() for c in frame)
    assert np.isfinite(frame.to_numpy()).all()
    return frame, stamps


def main():
    threads = int(os.environ.get('SLURM_CPUS_PER_TASK',4))
    torch.set_num_threads(threads)
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--audit-only', action='store_true')
    mode.add_argument('--baselines-only', action='store_true')
    args = parser.parse_args()
    name = 'expanded-audit' if args.audit_only else ('expanded-baselines-2021' if args.baselines_only else 'expanded-2021')
    out = ROOT/'results/hai'/name
    out.mkdir(parents=True,exist_ok=False)
    write_json(out/'status.json',{'status':'RUNNING','job_id':os.environ.get('SLURM_JOB_ID')})
    (out/'expanded.py').write_text(Path(__file__).read_text())
    write_json(out/'protocol.json',PROTOCOL)
    try:
        directory = ROOT/'dataset/hai-23.05'
        download = json.loads((directory/'download_manifest.json').read_text())
        assert download['commit'] == PROTOCOL['commit']
        for entry in download['files']: assert sha256(directory/entry['file']) == entry['sha256']
        train, train_time = read_features(directory/PROTOCOL['train_file'],PROTOCOL['train_prefix'])
        test, test_time = read_features(directory/PROTOCOL['test_file'])
        labels = pd.read_csv(directory/PROTOCOL['label_file'])
        assert np.array_equal(pd.to_datetime(labels['timestamp']).to_numpy(),test_time.to_numpy())
        assert set(labels.label.unique()) == {0,1}
        assert list(train.columns) == list(test.columns) and len(train) == PROTOCOL['train_prefix']
        assert not set(train_time).intersection(set(test_time))
        fit_end = PROTOCOL['fit_end']
        development_end = PROTOCOL['development_end']
        assert fit_end == int(development_end*.8)
        cal = train.iloc[development_end:]
        threshold_start = PROTOCOL['reference_end']-development_end
        n = len(test)//2048*2048
        # Tail exclusion depends only on window divisibility, not labels.
        y = labels.label.to_numpy()[:n]
        manifest = {'download':download,'features':list(train.columns),'train_points':len(train),
                    'fit_points':fit_end,'validation_points':development_end-fit_end,
                    'reference_points':threshold_start,'threshold_points':len(cal)-threshold_start,
                    'calibration_points':len(cal),'full_test_points':len(test),
                    'evaluated_test_points':n,'excluded_tail_points':len(test)-n,
                    'excluded_tail_positive_points':int(labels.label.iloc[n:].sum()),
                    'positive_points':int(y.sum()),
                    'train_time':[str(train_time.iloc[0]),str(train_time.iloc[-1])],
                    'test_time':[str(test_time.iloc[0]),str(test_time.iloc[-1])],
                    'normal_training_basis':'Official hai-train1 designation; no attack labels in training CSV.'}
        write_json(out/'data_manifest.json',manifest)
        np.save(out/'labels.npy',y)
        if args.audit_only:
            write_json(out/'status.json', {'status':'COMPLETED', 'kind':'data audit only'})
            print(json.dumps(manifest,indent=2),flush=True)
            return
        summary = []
        models = ('pca','iforest') if args.baselines_only else ('pca','iforest','catch-score')
        for name in models:
            fix_random_seed(PROTOCOL['seed'])
            folder = out/name
            folder.mkdir()
            metadata = {'model':name,'seed':PROTOCOL['seed'],'job_id':os.environ.get('SLURM_JOB_ID'),
                        'versions':{p:importlib.metadata.version(p) for p in ('torch','numpy','pandas','scikit-learn')}}
            started = time.perf_counter()
            if name == 'catch-score':
                assert torch.cuda.is_available()
                module = importlib.import_module('ts_benchmark.baselines.catch.CATCH')
                sys.path.insert(0,str(ROOT/'experiments/swat/diagnostics'))
                import first_nonfinite as diagnostic
                from stable_mask import install_stable_mask
                from provenance import read_provenance
                from ts_benchmark.baselines.catch.layers.RevIN import RevIN
                diagnostic.OUT = folder
                original_stopping = diagnostic.FiniteStopping
                class StableModel(diagnostic.InstrumentedModel):
                    def __init__(self, config):
                        super().__init__(config)
                        assert not config.affine
                        self.revin_layer = RevIN(config.c_in, affine=config.affine,
                                                 subtract_last=config.subtract_last)
                        install_stable_mask(self.mask_generator)
                module.CATCHModel = StableModel
                provenance = read_provenance()
                write_json(folder/'upstream_source_sha256.json',provenance['source_sha256'])
                (folder/'upstream.patch').write_text(provenance['patch'])
                metadata['upstream_commit'] = provenance['commit']
                for source in (Path(diagnostic.__file__),ROOT/'experiments/swat/stable_mask.py'):
                    (folder/source.name).write_text(source.read_text())
                class RecordedStopping(original_stopping):
                    def __call__(self,loss,model):
                        if not math.isfinite(float(loss)):
                            raise FloatingPointError('Non-finite validation loss; best checkpoint preserved')
                        super().__call__(loss,model)
                        with (folder/'validation.jsonl').open('a') as stream:
                            stream.write(json.dumps({'loss':float(loss),'best':float(self.val_loss_min)})+'\n')
                    def save_checkpoint(self,loss,model):
                        super().save_checkpoint(loss,model)
                        torch.save(self.check_point,folder/'checkpoint.pt')
                module.EarlyStopping = RecordedStopping
                _, config = upstream_config('score')
                model = module.CATCH(**config)
                metadata['hyperparameters'] = {**vars(model.config),'c_in':train.shape[1]}
                write_json(folder/'metadata.json',metadata)
                model.detect_fit(train.iloc[:development_end],None)
                fit_seconds = time.perf_counter()-started
                metadata['hyperparameters'] = vars(model.config).copy()
                metadata['gpu'] = torch.cuda.get_device_name(0)
                metadata['parameters'] = sum(p.numel() for p in model.model.parameters())
                with (folder/'scaler.pkl').open('wb') as stream: pickle.dump(model.scaler,stream)
                torch.save({'cpu':torch.get_rng_state(),'cuda':torch.cuda.get_rng_state_all()},folder/'inference_rng.pt')
                started = time.perf_counter()
                scores,_ = model.detect_score(test)
                calibration,_ = model.detect_score(cal)
            else:
                scaler = StandardScaler().fit(train.iloc[:fit_end])
                xfit = scaler.transform(train.iloc[:fit_end])
                if name == 'pca':
                    model = PCA(**PROTOCOL['pca']).fit(xfit)
                    metadata['retained_components'] = int(model.n_components_)
                else:
                    model = IsolationForest(**PROTOCOL['isolation_forest'],random_state=PROTOCOL['seed'],n_jobs=threads).fit(xfit)
                fit_seconds = time.perf_counter()-started
                with (folder/'model.pkl').open('wb') as stream: pickle.dump({'scaler':scaler,'model':model},stream)
                started = time.perf_counter()
                scores = baseline_scores(model,scaler.transform(test),name=='pca')
                calibration = baseline_scores(model,scaler.transform(cal),name=='pca')
            inference_seconds = time.perf_counter()-started
            assert len(scores)>=n and len(calibration)==len(cal)
            assert np.isfinite(scores).all() and np.isfinite(calibration).all()
            threshold = float(np.quantile(calibration[threshold_start:],.99))
            result = metrics(y,scores[:n],scores[:n]>threshold)
            event_rows = []
            pred = scores[:n] > threshold
            for number,(a,b) in enumerate(runs(y),1):
                interior = pred[a+2048:b-2048] if b-a>4096 else np.array([],dtype=bool)
                event_rows.append({'label_run_id':number,'start':int(a),'end':int(b),
                                   'duration':int(b-a),'hit':bool(pred[a:b].any()),
                                   'fraction_flagged':float(pred[a:b].mean()),
                                   'interior_fraction_flagged':float(interior.mean()) if len(interior) else None})
            pd.DataFrame(event_rows).to_csv(folder/'events.csv',index=False)
            result['event_macro_coverage'] = float(np.mean([e['fraction_flagged'] for e in event_rows]))
            result.update({'model':name,'threshold':threshold,'calibration_fpr':float((calibration[threshold_start:]>threshold).mean()),
                           'fit_seconds':fit_seconds,'inference_and_calibration_seconds':inference_seconds})
            np.save(folder/'test_scores.npy',scores)
            np.save(folder/'calibration_scores.npy',calibration)
            write_json(folder/'metrics.json',result)
            write_json(folder/'metadata.json',metadata)
            summary.append(result)
            pd.DataFrame(summary).to_csv(out/'summary.csv',index=False)
            print(json.dumps(result,indent=2),flush=True)
        write_json(out/'status.json',{'status':'COMPLETED','models':len(summary)})
    except Exception:
        write_json(out/'status.json',{'status':'FAILED','traceback':traceback.format_exc()})
        raise

if __name__ == '__main__': main()
