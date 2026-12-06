"""Fixed HAI 23.05 development pilot, with shared data and normal-only thresholds."""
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
from run import metrics, baseline_scores, upstream_config, write_json, sha256
from ts_benchmark.utils.random_utils import fix_random_seed

PROTOCOL = json.loads(Path(__file__).with_name('protocol.json').read_text())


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
    name = 'data-audit' if args.audit_only else ('pilot-baselines-2021' if args.baselines_only else 'pilot-2021')
    out = ROOT/'results/hai'/name
    out.mkdir(parents=True,exist_ok=False)
    write_json(out/'status.json',{'status':'RUNNING','job_id':os.environ.get('SLURM_JOB_ID')})
    (out/'pilot.py').write_text(Path(__file__).read_text())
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
        cal = train.iloc[fit_end:]
        n = len(test)//2048*2048
        # Tail exclusion depends only on window divisibility, not labels.
        y = labels.label.to_numpy()[:n]
        manifest = {'download':download,'features':list(train.columns),'train_points':len(train),
                    'fit_points':fit_end,'calibration_points':len(cal),'full_test_points':len(test),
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
                original_stopping = module.EarlyStopping
                original_model = module.CATCHModel
                class FiniteModel(original_model):
                    """Stop on invalid outputs; valid forward values are unchanged."""
                    def __init__(self, config):
                        super().__init__(config)
                        self.register_forward_hook(self.check_output)
                    def check_output(self, layer, inputs, outputs):
                        for part, value in zip(('reconstruction','frequency','contrastive_loss'),outputs):
                            if not torch.isfinite(value).all():
                                write_json(folder/'first_nonfinite.json',{'stage':part,'training':self.training})
                                torch.save({'model':self.state_dict(),'input':inputs[0].detach().cpu()},folder/'failure_replay.pt')
                                raise FloatingPointError(f'Non-finite CATCH {part}; diagnostic artifact saved')
                module.CATCHModel = FiniteModel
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
                model.detect_fit(train,None)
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
            threshold = float(np.quantile(calibration,.99))
            result = metrics(y,scores[:n],scores[:n]>threshold)
            result.update({'model':name,'threshold':threshold,'validation_fpr':float((calibration>threshold).mean()),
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
