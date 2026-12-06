"""Actual units, normal coverage and bounded causal-lag audit of all valve pairs."""
import json
import os
from pathlib import Path
import time
import traceback

import numpy as np
import pandas as pd

from audit_normal import write_json
from tracking_common import ROOT, VALVES, COMMANDS, POSITIONS, normal_record, periods, sha

HERE = Path(__file__).parent
OUT = ROOT / 'results/context/tracking-coverage-lag'
LAGS = [0, 1, 2, 4, 8, 16]


def main():
    OUT.mkdir(parents=True, exist_ok=False)
    for name in ['tracking_audit.py', 'tracking_common.py', 'TRACKING_IF_PROTOCOL.md', 'pilot_config.json']:
        (OUT / name).write_bytes((HERE / name).read_bytes())
    write_json(OUT / 'status.json', {'status': 'RUNNING', 'job_id': os.environ.get('SLURM_JOB_ID')})
    try:
        begin = time.perf_counter()
        cfg = json.loads((HERE / 'pilot_config.json').read_text())
        frames = {i: normal_record(i) for i in (1, 2, 3)}
        spans = periods(frames, cfg)
        fit = spans['fit']
        rows, lag_rows, target_rows = [], [], []
        selected = {}
        for valve, command, position in zip(VALVES, COMMANDS, POSITIONS):
            fx, fy = fit[command].to_numpy(), fit[position].to_numpy()
            fit_errors = [np.sqrt(np.square(fy[16:]-fx[16-lag:len(fx)-lag]).mean()) for lag in LAGS]
            selected[valve] = LAGS[int(np.argmin(fit_errors))]
            for period, frame in spans.items():
                x, y = frame[command].to_numpy(), frame[position].to_numpy()
                same = pd.Series(x).diff().ne(0).rolling(16).sum().eq(0).to_numpy()[16:]
                change = np.diff(y)
                nonzero = np.abs(change[change != 0])
                error = y[16:]-x[16:]
                rows.append({'valve': valve, 'period': period, 'points': len(x)-16,
                    'command_mean_pct': x[16:].mean(), 'command_std_pct': x[16:].std(),
                    'feedback_mean_pct': y[16:].mean(), 'feedback_std_pct': y[16:].std(),
                    'feedback_fit_std_pct': fy.std(), 'command_unique_values': int(np.unique(x).size),
                    'command_outside_fit_range': float(((x[16:] < fx.min()) | (x[16:] > fx.max())).mean()),
                    'feedback_outside_fit_range': float(((y[16:] < fy.min()) | (y[16:] > fy.max())).mean()),
                    'tracking_bias_pp': error.mean(), 'tracking_rmse_pp': np.sqrt(np.square(error).mean()),
                    'tracking_rmse_over_fit_feedback_std': np.sqrt(np.square(error).mean())/fy.std(),
                    'stationary_command_fraction': same.mean(),
                    'stationary_tracking_bias_pp': error[same].mean() if same.any() else None,
                    'stationary_tracking_rmse_pp': np.sqrt(np.square(error[same]).mean()) if same.any() else None,
                    'median_nonzero_feedback_step_pp': float(np.median(nonzero)) if len(nonzero) else None,
                    'fit_selected_lag_seconds': selected[valve]})
                for lag in LAGS:
                    error = y[16:]-x[16-lag:len(x)-lag]
                    if same.any():
                        assert np.array_equal(error[same], (y[16:]-x[16:])[same])
                    lag_rows.append({'valve': valve, 'period': period, 'lag_seconds': lag,
                        'fit_selected': lag == selected[valve], 'points': len(error),
                        'bias_pp': error.mean(), 'rmse_pp': np.sqrt(np.square(error).mean()),
                        'centered_rmse_pp': error.std(), 'q99_absolute_error_pp': np.quantile(np.abs(error), .99)})
        for target in cfg['targets']:
            x = fit[target].to_numpy()
            for period, frame in spans.items():
                y = frame[target].to_numpy()
                target_rows.append({'target': target, 'period': period, 'points': len(y),
                    'fit_mean': x.mean(), 'fit_std': x.std(), 'fit_min': x.min(), 'fit_max': x.max(),
                    'mean': y.mean(), 'std': y.std(), 'min': y.min(), 'max': y.max(),
                    'mean_shift_fit_std': (y.mean()-x.mean())/x.std(),
                    'outside_fit_range_fraction': ((y < x.min()) | (y > x.max())).mean(),
                    'synthetic_amplitude_raw': 3*x.std(),
                    'synthetic_amplitude_over_period_std': 3*x.std()/y.std() if y.std() > 0 else None})
        pd.DataFrame(rows).to_csv(OUT / 'tracking_coverage.csv', index=False)
        pd.DataFrame(lag_rows).to_csv(OUT / 'lag_audit.csv', index=False)
        pd.DataFrame(target_rows).to_csv(OUT / 'target_coverage.csv', index=False)
        # Minute means are descriptive views, never replacements for 1 Hz scores.
        for i, frame in frames.items():
            frame[COMMANDS+POSITIONS].resample('1min').mean().to_csv(OUT / f'train{i}_minute_means.csv', index_label='timestamp')
        write_json(OUT / 'manifest.json', {'normal_only': True, 'train4_used': False,
            'lags_seconds': LAGS, 'selected_using_fit_only': selected,
            'protocol_sha256': sha(HERE / 'TRACKING_IF_PROTOCOL.md'),
            'elapsed_seconds': time.perf_counter()-begin,
            'units': 'Six manual-defined D/Z pairs in percent; errors in percentage points.',
            'caveat': 'Observed increments are not a certified sensor noise floor. No causal fault diagnosis or detector recalibration.'})
        write_json(OUT / 'status.json', {'status': 'COMPLETED', 'job_id': os.environ.get('SLURM_JOB_ID')})
        print(pd.DataFrame(rows).query("valve == 'PCV02'").to_string(index=False), flush=True)
    except Exception:
        write_json(OUT / 'status.json', {'status': 'FAILED', 'traceback': traceback.format_exc()})
        raise


if __name__ == '__main__':
    main()
