"""One descriptive figure from the saved correspondence-audit table; no raw data."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    source = args.data / 'candidate_summary.csv'
    rows = {r['candidate_id']: r for r in csv.DictReader(source.open())}
    args.out.mkdir(parents=True, exist_ok=False)
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 10,
                         'axes.spines.top': False, 'axes.spines.right': False})
    fig, ax = plt.subplots(figsize=(7.2, 4.9))
    colors = ('#A6611A', '#2166AC')
    variants = [('table', 'Printed correspondence: P1_TIT03'),
                ('description_alternative', 'Predeclared alternative: P1_TIT02')]
    x = np.arange(3)
    for k, (variant, label) in enumerate(variants):
        values = [float(rows[f'M34:{variant}'][f'train{r}_identity_rmse']) for r in (1, 2, 3)]
        locations = x + (k - .5) * .31
        ax.bar(locations, values, width=.29, color=colors[k], label=label, zorder=3)
        for a, value in zip(locations, values):
            ax.text(a, value * 1.23, f'{value:.3g}', ha='center', va='bottom', fontsize=9)
    ax.set_yscale('log')
    ax.set_ylim(.001, 35)
    ax.set_xticks(x, ['Normal train1', 'Normal train2', 'Normal train3'])
    ax.set_ylabel('Identity RMSE (°C, logarithmic scale)')
    fig.text(.11, .94, 'A documented correspondence conflicts with its description', fontsize=12)
    ax.grid(axis='y', which='major', alpha=.2, zorder=0)
    ax.legend(loc='lower left', bbox_to_anchor=(0, 1.01), frameon=False, fontsize=9, borderaxespad=0)
    fig.text(.11, .035, 'DM-TIT02; exact timestamp pairs, common 8-point margins.\n'
             'Descriptive normal-data evidence; physical sensor identity remains unverified.', fontsize=8, color='#444444')
    fig.subplots_adjust(left=.11, right=.98, bottom=.18, top=.78)
    for extension in ('png', 'pdf', 'svg'):
        fig.savefig(args.out / f'temperature_mapping.{extension}', dpi=180)
    plt.close(fig)
    (args.out / 'provenance.json').write_text(json.dumps(dict(
        input=str(source), input_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
        source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        matplotlib=matplotlib.__version__, raw_data_read=False, detector_runs=0,
        selection='Original M34 and the sole predeclared semantic alternative; all three normal records.'), indent=2) + '\n')


if __name__ == '__main__':
    main()
