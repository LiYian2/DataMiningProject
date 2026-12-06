"""Normal-only paired observability audit. Never loads attack data or labels."""
import hashlib
import json
import os
from pathlib import Path
import re
import traceback

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'results/context/normal-audit-v2'
FIT_END = 170393
PREFIX = 266240


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + '\n')


def read_features(path, expected):
    frame = pd.read_csv(path)
    assert frame.columns[0].lower() == 'timestamp'
    stamp = pd.to_datetime(frame.pop(frame.columns[0]))
    assert stamp.is_unique and stamp.diff().dropna().eq(pd.Timedelta(seconds=1)).all()
    assert frame.shape[1] == expected and np.isfinite(frame.to_numpy()).all()
    frame.index = pd.DatetimeIndex(stamp)
    return frame


def pair(record):
    hai = read_features(ROOT / f'dataset/hai-23.05/hai-train{record}.csv', 86)
    end = read_features(ROOT / f'dataset/haiend-23.05/end-train{record}.csv', 225)
    common = hai.index.intersection(end.index, sort=False)
    assert len(common) > PREFIX and common.to_series().diff().dropna().eq(pd.Timedelta(seconds=1)).all()
    description = {'record': record, 'hai_rows': len(hai), 'end_rows': len(end),
                   'paired_rows': len(common), 'hai_unmatched_rows': len(hai) - len(common),
                   'end_unmatched_rows': len(end) - len(common),
                   'hai_range': [str(hai.index[0]), str(hai.index[-1])],
                   'end_range': [str(end.index[0]), str(end.index[-1])],
                   'paired_range': [str(common[0]), str(common[-1])],
                   'original_hai_prefix_preserved': bool(common[:PREFIX].equals(hai.index[:PREFIX])),
                   'hai_unmatched_timestamps': [str(t) for t in hai.index.difference(common)],
                   'end_unmatched_timestamps': [str(t) for t in end.index.difference(common)]}
    return hai.loc[common], end.loc[common], description


def main():
    OUT.mkdir(parents=True, exist_ok=False)
    (OUT / Path(__file__).name).write_text(Path(__file__).read_text())
    write_json(OUT / 'status.json', {'status': 'RUNNING', 'job_id': os.environ.get('SLURM_JOB_ID')})
    try:
        manifest = json.loads((ROOT / 'dataset/context_normal_download.json').read_text())
        for entry in manifest['files']:
            file = ROOT / 'dataset' / entry['file']
            assert file.stat().st_size == entry['bytes']
            with file.open('rb') as stream:
                assert hashlib.file_digest(stream, 'sha256').hexdigest() == entry['sha256']
        hai1, end1, info1 = pair(1)
        hai2, end2, info2 = pair(2)
        assert list(hai1.columns) == list(hai2.columns)
        assert list(end1.columns) == list(end2.columns)
        assert not hai1.index.intersection(hai2.index).size
        write_json(OUT / 'pair_alignment.json', [info1, info2])
        # Boundary-only exclusions are allowed; the original fit/calibration prefix
        # must remain identical. Never join the two recordings or shift row labels.
        assert info1['original_hai_prefix_preserved'], 'Preserve the previously used HAI prefix'
        fit_hai, fit_end = hai1.iloc[:FIT_END], end1.iloc[:FIT_END]
        stats = []
        for view, frame in [('hai', fit_hai), ('end', fit_end)]:
            for col in frame:
                values = frame[col]
                stats.append({'view': view, 'channel': col, 'variance': float(values.var(ddof=0)),
                              'min': float(values.min()), 'max': float(values.max()),
                              'unique_values': int(values.nunique()),
                              'explicit_alarm_or_mismatch_tag': bool(re.search(r'LSH|LSL|PIT01-HH|LCV01-MIS|PCV01-DEV|^DQ0', col))})
        stats = pd.DataFrame(stats)
        stats.to_csv(OUT / 'fit_channel_stats.csv', index=False)

        manual = json.loads(Path(__file__).with_name('manual_correspondences.json').read_text())
        hypotheses = {(row['hai'], row['end']): 'manual' for row in manual}
        # Current HAI has explicit controller tags absent from the older table.
        for col in hai1:
            match = re.fullmatch(r'x(\d+)_(\d+)_[A-Za-z]+_OUT', col)
            if match:
                hypotheses[(col, f'{match[1]}.{int(match[2])}-OUT')] = 'current-name hypothesis'
        missing = [{'hai': h, 'end': e, 'basis': basis} for (h, e), basis in hypotheses.items()
                   if h not in hai1 or e not in end1]
        hypotheses = {(h, e): basis for (h, e), basis in hypotheses.items() if h in hai1 and e in end1}
        hx = fit_hai.iloc[::8].to_numpy(dtype=np.float64)
        ex = fit_end.iloc[::8].to_numpy(dtype=np.float64)
        hc, ec = hx - hx.mean(0), ex - ex.mean(0)
        hnorm, enorm = np.linalg.norm(hc, axis=0), np.linalg.norm(ec, axis=0)
        denominator = hnorm[:, None] * enorm[None, :]
        correlations = np.divide(hc.T @ ec, denominator, out=np.zeros((86, 225)), where=denominator > 1e-12)
        for hi, ei in zip(*np.where(np.abs(correlations) >= .99999)):
            hypotheses.setdefault((hai1.columns[hi], end1.columns[ei]), 'fit affine-near-copy hypothesis')

        rows = []
        periods = [('fit', fit_hai, fit_end),
                   ('validation', hai1.iloc[FIT_END:PREFIX], end1.iloc[FIT_END:PREFIX]),
                   ('train2_unseen_normal', hai2, end2)]
        for (h, e), basis in hypotheses.items():
            x = fit_end[e].to_numpy(); y = fit_hai[h].to_numpy()
            variance = float(np.var(x))
            slope = float(np.mean((x - x.mean()) * (y - y.mean())) / variance) if variance > 1e-12 else 0.
            intercept = float(y.mean() - slope * x.mean())
            scale = max(float(y.std()), 1e-8)
            for period, hf, ef in periods:
                a, b = hf[h].to_numpy(), ef[e].to_numpy()
                corr = float(np.corrcoef(a, b)[0, 1]) if a.std() > 1e-12 and b.std() > 1e-12 else None
                rows.append({'hai': h, 'end': e, 'basis': basis, 'period': period,
                             'fit_slope': slope, 'fit_intercept': intercept,
                             'correlation': corr, 'constant_fit_end': variance <= 1e-12,
                             'identity_rmse': float(np.sqrt(np.mean((a - b) ** 2))),
                             'affine_rmse_over_fit_target_std': float(np.sqrt(np.mean((a - slope * b - intercept) ** 2)) / scale)})
        pd.DataFrame(rows).to_csv(OUT / 'correspondence_checks.csv', index=False)
        write_json(OUT / 'missing_manual_names.json', missing)
        summary = {'job_id': os.environ.get('SLURM_JOB_ID'), 'normal_only': True,
                   'data': [info1, info2], 'fit_points': FIT_END,
                   'validation_points': PREFIX - FIT_END,
                   'hai_constant_fit_channels': int(((stats['view'] == 'hai') & (stats.variance == 0)).sum()),
                   'end_constant_fit_channels': int(((stats['view'] == 'end') & (stats.variance == 0)).sum()),
                   'tested_mapping_hypotheses': len(hypotheses),
                   'manual_schema_mismatches': len(missing),
                   'explicit_alarm_tag_count_end': int(((stats['view'] == 'end') & stats.explicit_alarm_or_mismatch_tag).sum()),
                   'caveat': 'Numerical affine agreement is not semantic identity; alarm-name audit is not full internal-logic certification.'}
        write_json(OUT / 'summary.json', summary)
        write_json(OUT / 'download_manifest.json', manifest)
        for filename in ['audit_normal.py', 'AUDIT_PROTOCOL.md', 'manual_correspondences.json']:
            source = Path(__file__).with_name(filename)
            (OUT / filename).write_text(source.read_text())
        write_json(OUT / 'status.json', {'status': 'COMPLETED', 'job_id': os.environ.get('SLURM_JOB_ID')})
        print(json.dumps(summary, indent=2), flush=True)
    except Exception:
        write_json(OUT / 'status.json', {'status': 'FAILED', 'traceback': traceback.format_exc()})
        raise


if __name__ == '__main__':
    main()
