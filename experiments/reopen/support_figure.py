"""Plot verified small support-audit tables; no raw data or model execution."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


def main(folder, out):
    manifest = json.loads((folder / 'manifest.json').read_text())
    for name, expected in manifest['output_sha256'].items():
        assert hashlib.sha256((folder / name).read_bytes()).hexdigest() == expected, name
    out.mkdir(parents=True, exist_ok=False)
    errors = list(csv.DictReader((folder / 'target_error_strata.csv').open()))
    triage = list(csv.DictReader((folder / 'triage.csv').open()))
    targets = manifest['targets']
    periods = list(manifest['periods'])
    colors = {'catch': '#3267A5', 'loo': '#CE7433'}
    plt.rcParams.update({'font.size': 9, 'axes.spines.top': False,
                         'axes.spines.right': False, 'svg.fonttype': 'none'})
    fig, (left, right) = plt.subplots(1, 2, figsize=(10.5, 5.6), layout='constrained')
    for model, offset in [('catch', -.12), ('loo', .12)]:
        selected = {r['target']: r for r in errors if r['model'] == model and
                    r['period'] == 'train3' and r['context'] == 'non_target14' and
                    r['stratum'] == 'supported'}
        assert set(selected) == set(targets)
        rms = np.sqrt([float(selected[t]['residual_mse']) for t in targets])
        left.scatter(rms, np.arange(15) + offset, s=26, color=colors[model],
                     label={'catch': 'CATCH', 'loo': 'LOO29'}[model])
    left.set(yticks=np.arange(15), yticklabels=[t.removeprefix('P1_') for t in targets],
             xscale='log', xlabel='Target RMSE (original fit-standardized units)',
             title='A  Normal train3: accepted context\n14-context gate accepts 99.94% of points')
    left.invert_yaxis()
    left.grid(axis='x', which='major', alpha=.2)
    left.legend(loc='lower right', frameon=False)
    selected = {r['period']: r for r in triage if r['model'] == 'loo' and
                r['support_view'] == 'non_target14'}
    original = np.array([float(selected[p]['original_alarm_fraction']) * 100 for p in periods])
    additional = np.array([float(selected[p]['support_only_fraction']) * 100 for p in periods])
    right.bar(np.arange(5), original, color=colors['loo'], label='Original LOO alarm')
    right.bar(np.arange(5), additional, bottom=original, color='#AEBCC9',
              label='Additional distance flag, without alarm')
    right.set(xticks=np.arange(5), xticklabels=['Val 1', 'Val 2', 'Cal 1', 'Cal 2', 'Train 3'],
              ylim=(0, 3.65), ylabel='Fraction of the complete normal period (%)',
              title='B  Alarm or distance flag: review burden')
    for i, v in enumerate(original + additional):
        right.text(i, v + .06, f'{v:.2f}%', ha='center', fontsize=8)
    right.legend(loc='upper left', fontsize=8, frameon=False)
    right.grid(axis='y', alpha=.2)
    right.set_axisbelow(True)
    fig.suptitle('Target-excluded distance does not certify a reliable prediction', fontsize=12)
    fig.savefig(out / 'context_support.png', dpi=180)
    fig.savefig(out / 'context_support.pdf')
    fig.savefig(out / 'context_support.svg')
    (out / 'provenance.json').write_text(json.dumps({
        'source': str(folder), 'source_manifest_sha256': hashlib.sha256(
            (folder / 'manifest.json').read_bytes()).hexdigest(),
        'script_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        'interpretation': 'Empirical distance flag, not certified statistical support. '
            'No points removed from panel B denominators; this is not a new detector.'
    }, indent=2) + '\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    main(args.input, args.output)
