"""Shared data contract for the fixed tracking-feature experiment."""
import hashlib
import json
from pathlib import Path

from audit_normal import read_features

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / 'results/context/conditional-pilot-2021'
VALVES = ['FCV01', 'FCV02', 'FCV03', 'LCV01', 'PCV01', 'PCV02']
COMMANDS = [f'P1_{v}D' for v in VALVES]
POSITIONS = [f'P1_{v}Z' for v in VALVES]


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def normal_record(record):
    """Use the already verified exact intersection, without loading unused End data."""
    assert record in (1, 2, 3), 'train4 stays reserved'
    if record in (1, 2):
        info = json.loads((SOURCE / 'manifest.json').read_text())['data'][record - 1]
    else:
        info = json.loads((ROOT / 'results/context/train3-confirmation-2021/manifest.json').read_text())['alignment']
    path = ROOT / f'dataset/hai-23.05/hai-train{record}.csv'
    frame = read_features(path, 86)
    start, end = info['paired_range']
    aligned = frame.loc[start:end]
    assert len(aligned) == info['paired_rows']
    excluded = frame.index.difference(aligned.index)
    assert ((excluded < aligned.index[0]) | (excluded > aligned.index[-1])).all()
    return aligned


def periods(frames, cfg):
    one = frames[1]
    return {'fit': one.iloc[:cfg['fit_end']],
            'validation': one.iloc[cfg['fit_end']:cfg['validation_end']],
            'threshold': one.iloc[cfg['threshold_start']:cfg['threshold_end']],
            'train2': frames[2], 'train3': frames[3]}
