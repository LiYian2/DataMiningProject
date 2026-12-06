"""Retrospective diagnostics, not a replacement for the full SWaT benchmark."""
import argparse
import json
import os
import pickle
from types import SimpleNamespace

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from run import ROOT, CACHE, PROTOCOL, write_json
from ts_benchmark.baselines.catch.models.CATCH_model import CATCHModel
from ts_benchmark.baselines.utils import anomaly_detection_data_provider


def translation_probe(model, scaler, data, length, columns, out):
    # Synthetic translation probe on four normal validation windows; paired Gumbel randomness.
    normal = scaler.transform(data[PROTOCOL['fit_end']:PROTOCOL['fit_end']+4*length]).astype('float32')
    normal = torch.from_numpy(normal.reshape(4,length,-1)).cuda()
    def forward(value):
        with torch.random.fork_rng(devices=[0]), torch.no_grad():
            torch.manual_seed(2021)
            return model(value)[0]
    original = forward(normal)
    probe = []
    for shift in (1.,3.):
        delta = torch.zeros_like(normal)
        delta[:,:,0] = shift
        for scope in ('whole-window','second-half'):
            applied = delta.clone()
            if scope == 'second-half': applied[:,:length//2] = 0
            changed = forward(normal+applied)
            before = torch.square(original-normal).mean(-1)
            after = torch.square(changed-normal-applied).mean(-1)
            probe.append({'scope': scope,'shift_train_std': shift,'channel': columns[0],
                          'mean_original_score': before.mean().item(), 'mean_shifted_score': after.mean().item(),
                          'max_score_change': (after-before).abs().max().item(),
                          'max_reconstruction_translation_error': (changed-original-applied).abs().max().item()})
    write_json(out/'translation_probe.json', probe)
    return probe


def main():
    torch.set_num_threads(int(os.environ.get('SLURM_CPUS_PER_TASK', 4)))
    assert torch.cuda.is_available()
    source = ROOT / 'results/swat/full/catch-score-2021'
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', default='mechanism')
    parser.add_argument('--probe-only', action='store_true')
    args = parser.parse_args()
    out = ROOT / 'results/swat' / args.output
    out.mkdir(exist_ok=False)
    (out / 'source.py').write_text(open(__file__).read())
    metadata = json.loads((source / 'metadata.json').read_text())
    config = SimpleNamespace(**metadata['hyperparameters'])
    assert config.score_lambda == 0
    model = CATCHModel(config).cuda().eval()
    model.load_state_dict(torch.load(source / 'checkpoint.pt', map_location='cpu', weights_only=True))
    with (source / 'scaler.pkl').open('rb') as stream:
        scaler = pickle.load(stream)
    manifest = json.loads((CACHE / 'manifest.json').read_text())
    columns = manifest['columns']
    n, length = PROTOCOL['test_evaluation_length'], config.seq_len
    data = np.load(CACHE / 'features.npy', mmap_mode='r')
    if args.probe_only:
        result = translation_probe(model, scaler, data, length, columns, out)
        write_json(out/'status.json', {'status':'COMPLETED', 'kind':'synthetic normal-validation probe only'})
        print(json.dumps(result,indent=2),flush=True)
        return
    x = scaler.transform(data[PROTOCOL['train_end']:PROTOCOL['train_end']+n]).astype('float32')
    labels = np.load(CACHE / 'labels.npy', mmap_mode='r')[PROTOCOL['train_end']:PROTOCOL['train_end']+n]
    expected = np.load(source / 'test_scores.npy')[:n]
    threshold = json.loads((source / 'metrics.json').read_text())['threshold']
    events = pd.read_csv(source / 'events.csv')
    longest = events.loc[events.length.idxmax()]
    # Select by duration, not by favorable model behavior.
    selected = [longest]
    shorter = events.drop(events.length.idxmax())
    for quantile in (0.25, 0.5, 0.75):
        row = shorter.loc[(shorter.length-shorter.length.quantile(quantile)).abs().idxmin()]
        if int(row.label_run_id) not in [int(r.label_run_id) for r in selected]:
            selected.append(row)
    recon = np.empty_like(x)
    loader = anomaly_detection_data_provider(pd.DataFrame(x), config.batch_size, length, 1, 'thre')
    rng = torch.load(source / 'inference_rng.pt', map_location='cpu', weights_only=True)
    torch.set_rng_state(rng['cpu'])
    torch.cuda.set_rng_state_all(rng['cuda'])
    offset = 0
    with torch.no_grad():
        for batch, _ in loader:
            estimate, _, _ = model(batch.cuda())
            value = estimate.cpu().numpy().reshape(-1, x.shape[1])
            recon[offset:offset+len(value)] = value
            offset += len(value)
    assert offset == n
    score = np.square(x-recon).mean(1)
    replay = {'max_absolute_difference': float(np.max(np.abs(score-expected))),
              'mean_absolute_difference': float(np.mean(np.abs(score-expected))),
              'close': bool(np.allclose(score, expected, atol=1e-5, rtol=1e-4)),
              'gpu': torch.cuda.get_device_name(0)}
    write_json(out / 'replay.json', replay)
    assert replay['close'], f'Checkpoint replay mismatch: {replay}'
    rows = []
    for _, event in events.iterrows():
        a,b = int(event.test_start_index), int(event.test_end_index_exclusive)
        cut = min(length, (b-a)//2)
        for region, indices in [('entire', np.arange(a,b)),
                                ('edge', np.r_[np.arange(a,a+cut), np.arange(b-cut,b)]),
                                ('interior', np.arange(a+cut,b-cut))]:
            if not len(indices):
                continue
            rows.append({'label_run_id': int(event.label_run_id), 'duration': b-a,
                         'region': region, 'points': len(indices),
                         'mean_score': float(expected[indices].mean()),
                         'fraction_flagged': float((expected[indices]>threshold).mean())})
    pd.DataFrame(rows).to_csv(out / 'event_regions.csv', index=False)
    for event in selected:
        a,b = int(event.test_start_index), int(event.test_end_index_exclusive)
        # Rank channel mean displacement in global train-standardized units.
        rank = np.argsort(np.abs(x[a:b].mean(0)))[::-1]
        pd.DataFrame({'channel': columns, 'mean_standardized_value': x[a:b].mean(0),
                      'std_standardized_value': x[a:b].std(0),
                      'mean_squared_residual': np.square(x[a:b]-recon[a:b]).mean(0)}).to_csv(
                          out / f'event-{int(event.label_run_id):02d}-channels.csv', index=False)
        lo,hi = max(0,a-length), min(n,b+length)
        stride = max(1,(hi-lo)//7000)
        indices = np.arange(lo,hi,stride)
        fig, axes = plt.subplots(5,1,figsize=(12,9),sharex=True,layout='constrained')
        for ax, channel in zip(axes[:3], rank[:3]):
            ax.plot(indices,x[indices,channel],lw=.65,label='Signal')
            ax.plot(indices,recon[indices,channel],lw=.65,alpha=.8,label='Reconstruction')
            ax.set_ylabel(columns[channel].strip()+'\n(train z-score)')
            ax.axvspan(a,b,color='#d1495b',alpha=.12)
        axes[0].legend(loc='upper right',ncol=2)
        axes[3].plot(indices,expected[indices],lw=.7,color='#167d8d')
        axes[3].axhline(threshold,color='#d1495b',ls='--',label='Normal-validation 99% threshold')
        axes[3].set_yscale('symlog',linthresh=.001)
        axes[3].set_ylabel('CATCH score'); axes[3].legend(loc='upper right')
        for j,(name,color) in enumerate([('catch-score-2021','#167d8d'),('iforest-2021','#e09f3e'),('pca-2021','#6d597a')]):
            folder = source.parent/name
            s = np.load(folder/'test_scores.npy')[:n]
            t = json.loads((folder/'metrics.json').read_text())['threshold']
            axes[4].scatter(indices[s[indices]>t],np.full((s[indices]>t).sum(),j),s=2,color=color)
        axes[4].set_yticks([0,1,2],['CATCH','IF','PCA']); axes[4].set_ylabel('Alarm')
        axes[4].set_xlabel('Test-relative sample (1 Hz assumed; retrospective windows)')
        for ax in axes[3:]: ax.axvspan(a,b,color='#d1495b',alpha=.12)
        fig.suptitle(f'SWaT label run {int(event.label_run_id)} | duration {b-a:,} | channels ranked by mean displacement')
        for extension in ('png','pdf'): fig.savefig(out/f'event-{int(event.label_run_id):02d}.{extension}',dpi=160)
        plt.close(fig)
        np.savez_compressed(out/f'event-{int(event.label_run_id):02d}.npz',index=np.arange(lo,hi),
                            signal=x[lo:hi],reconstruction=recon[lo:hi],label=labels[lo:hi])
    probe = translation_probe(model, scaler, data, length, columns, out)
    write_json(out/'status.json', {'status':'COMPLETED','selected_label_runs':[int(r.label_run_id) for r in selected],
               'interpretation':'Post-hoc SWaT case study. Synthetic shift invariance is not proof of the real attack mechanism.'})
    print(json.dumps({'replay':replay,'translation_probe':probe},indent=2),flush=True)

if __name__ == '__main__': main()
