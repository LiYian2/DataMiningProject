"""Normal-only check of all six documented valve command/feedback pairs.

Triggered by PCV02Z's large share of conditional-pilot normal alarm error. This
audits all six pairs, preserves the original models and never recalibrates them.
The manual lists D and Z in percent. Test identity and a fit-only affine relation,
and report range coverage. A lag scan is deliberately deferred until needed.
"""
import json
import os
from pathlib import Path
import traceback

import numpy as np
import pandas as pd

from audit_normal import read_features, write_json

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'results/context/valve-tracking-audit'
VALVES = ['FCV01', 'FCV02', 'FCV03', 'LCV01', 'PCV01', 'PCV02']


def main():
    OUT.mkdir(parents=True, exist_ok=False)
    (OUT / Path(__file__).name).write_text(Path(__file__).read_text())
    write_json(OUT / 'status.json', {'status': 'RUNNING', 'job_id': os.environ.get('SLURM_JOB_ID')})
    try:
        train1 = read_features(ROOT / 'dataset/hai-23.05/hai-train1.csv', 86)
        train2 = read_features(ROOT / 'dataset/hai-23.05/hai-train2.csv', 86).iloc[:-1]
        cfg = json.loads(Path(__file__).with_name('pilot_config.json').read_text())
        fit = train1.iloc[:cfg['fit_end']]
        periods = {'fit': fit, 'normal_validation': train1.iloc[cfg['fit_end']:cfg['validation_end']],
                   'threshold': train1.iloc[cfg['threshold_start']:cfg['threshold_end']],
                   'normal_train2': train2}
        rows = []
        for valve in VALVES:
            command, feedback = 'P1_' + valve + 'D', 'P1_' + valve + 'Z'
            x, y = fit[command].to_numpy(), fit[feedback].to_numpy()
            if x.var() > 1e-12:
                slope = float(np.mean((x-x.mean())*(y-y.mean())) / x.var())
            else:
                slope = 0.
            intercept = float(y.mean()-slope*x.mean())
            for name, data in periods.items():
                a, b = data[command].to_numpy(), data[feedback].to_numpy()
                identity = b-a
                rows.append({'valve': valve, 'period': name, 'points': len(data),
                    'command_min': float(a.min()), 'command_max': float(a.max()),
                    'feedback_min': float(b.min()), 'feedback_max': float(b.max()),
                    'command_mean': float(a.mean()), 'feedback_mean': float(b.mean()),
                    'feedback_std': float(b.std()), 'fit_feedback_std': float(y.std()),
                    'command_outside_fit_range_fraction': float(((a < x.min()) | (a > x.max())).mean()),
                    'feedback_outside_fit_range_fraction': float(((b < y.min()) | (b > y.max())).mean()),
                    'command_closed_fraction_le1pct': float((a <= 1).mean()),
                    'command_feedback_rmse_percentage_points': float(np.sqrt(np.square(identity).mean())),
                    'command_feedback_q99_abs_percentage_points': float(np.quantile(np.abs(identity), .99)),
                    'affine_fit_slope': slope, 'affine_fit_intercept': intercept,
                    'affine_rmse_percentage_points': float(np.sqrt(np.square(b-slope*a-intercept).mean()))})
        pd.DataFrame(rows).to_csv(OUT / 'tracking_by_period.csv', index=False)
        columns = [f'P1_{v}{suffix}' for v in VALVES for suffix in ('D', 'Z')]
        # Small deterministic chronological samples support independent case review.
        for name, data in periods.items():
            sample = data[columns].iloc[::60].copy()
            sample.to_csv(OUT / f'{name}_one_minute_sample.csv', index_label='timestamp')
        write_json(OUT / 'manifest.json', {'normal_only': True, 'models_refit': False,
            'pairs': VALVES, 'manual': 'HAI technical manual v4 pp12-13: command and feedback positions are percent.',
            'selection': 'All six documented valve pairs, not just the worst channel.',
            'interpretation': 'Fit range and command-following error audit, not proof of controller physics or a new detector.'})
        write_json(OUT / 'status.json', {'status': 'COMPLETED', 'job_id': os.environ.get('SLURM_JOB_ID')})
    except Exception:
        write_json(OUT / 'status.json', {'status': 'FAILED', 'traceback': traceback.format_exc()})
        raise


if __name__ == '__main__':
    main()
