"""Audit timestamp representation only; no model scoring or label-based selection."""
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'results/hai/test2-alignment-audit'


def main():
    OUT.mkdir(exist_ok=False)
    directory = ROOT / 'dataset/hai-23.05'
    feature = pd.to_datetime(pd.read_csv(directory / 'hai-test2.csv', usecols=['timestamp']).timestamp)
    label = pd.to_datetime(pd.read_csv(directory / 'label-test2.csv', usecols=['timestamp']).timestamp)
    same_length = len(feature) == len(label)
    exact = np.array_equal(feature.to_numpy(), label.to_numpy())
    minute = np.array_equal(feature.dt.floor('min').to_numpy(), label.to_numpy())
    result = {
        'job_id': os.environ.get('SLURM_JOB_ID'),
        'feature_rows': len(feature), 'label_rows': len(label),
        'feature_time_unique': bool(feature.is_unique),
        'feature_one_hz': bool(feature.diff().dropna().eq(pd.Timedelta(seconds=1)).all()),
        'label_nondecreasing': bool(label.is_monotonic_increasing),
        'label_time_unique': bool(label.is_unique),
        'label_all_seconds_zero': bool(label.dt.second.eq(0).all()),
        'exact_timestamp_match': bool(exact),
        'every_row_matches_feature_timestamp_floored_to_minute': bool(minute),
        'feature_range': [str(feature.iloc[0]), str(feature.iloc[-1])],
        'label_range': [str(label.iloc[0]), str(label.iloc[-1])],
        'minute_mismatched_rows': int((feature.dt.floor('min').to_numpy() != label.to_numpy()).sum()) if same_length else None,
        'label_values_read': False, 'model_scores_computed': False,
        'scope': 'Only timestamp columns read. A minute-level match supports original row-order alignment, not a duplicate-key timestamp join or independent sub-minute verification.',
    }
    (OUT / 'alignment.json').write_text(json.dumps(result, indent=2) + '\n')
    (OUT / Path(__file__).name).write_text(Path(__file__).read_text())
    print(json.dumps(result, indent=2), flush=True)
    assert same_length and minute and result['feature_one_hz'] and result['label_nondecreasing']


if __name__ == '__main__':
    main()
