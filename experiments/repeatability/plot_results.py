"""Plot completed C3 TIME repetitions from real, integrity-checked summary CSVs.

Run only after evaluation-v1 has completed and its small evidence tables have
been copied into experiments/repeatability/evidence/evaluation-v1/summary/:

    python -B experiments/repeatability/plot_results.py

The default outputs are experiments/repeatability/figures/paired-interaction.png
and paired-interaction.pdf (6.27 inches wide). Optional --summary-dir/--out-dir
arguments allow a separate copy. Existing figure files are never overwritten.
No model, dataset, training process or synthetic placeholder is used. Missing or
incomplete three-seed evidence causes an error before creating an output folder.

Suggested report caption:
    Paired context-by-frequency interaction under the fixed TIME score,
    I = (frequency-real - frequency-copy) - (shared-real - shared-copy).
    Colored points denote the three training seeds; black diamonds and error
    bars denote their mean and sample SD. All changes are percentage points.
    Records remain separate. Coverage includes every event; FPR uses normal
    points within each observed attack record. These are descriptive training
    repeats on the same development records, not independent datasets or
    confidence intervals. Interaction alone does not establish a usable detector.
"""
import argparse
import hashlib
import json
from pathlib import Path
import statistics

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
SEEDS = (2021, 3021, 4021)
RECORDS = (1, 2)
CELLS = ('frequency-real', 'frequency-copy', 'shared-real', 'shared-copy')
FIELDS = ('ap', 'event_macro_coverage', 'normal_fpr')
COLORS = ('#007C91', '#C46526', '#8064A2')
MARKERS = ('o', 's', '^')
SOURCES = ('metrics_all_seeds.csv', 'detection_contrasts_all_seeds.csv',
           'PRIMARY_TIME_each_seed.csv', 'PRIMARY_TIME_summary.csv')


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def load_checked(summary):
    """Recompute each plotted contrast from the four raw cells and check exports."""
    manifest = json.loads((summary / 'manifest.json').read_text())
    assert manifest['seeds'] == list(SEEDS) and manifest['primary_score'] == 'time'
    assert manifest['sd_ddof'] == 1 and manifest['significance_claim'] is False
    assert manifest['fresh_attack_confirmation'] is False
    tables = {}
    for filename in SOURCES:
        path = summary / filename
        assert sha(path) == manifest['files_sha256'][filename], f'Changed summary: {filename}'
        tables[filename] = pd.read_csv(path, float_precision='round_trip')
    raw = tables['metrics_all_seeds.csv'].query('scoring == "time"')
    contrasts = tables['detection_contrasts_all_seeds.csv'].query('scoring == "time"')
    primary = tables['PRIMARY_TIME_each_seed.csv']
    primary_summary = tables['PRIMARY_TIME_summary.csv']
    assert len(raw) == 24 and set(raw.seed) == set(SEEDS) and set(raw.record) == set(RECORDS)
    assert len(primary) == 6 and primary.scoring.eq('time').all()
    assert len(primary_summary) == 2 and primary_summary.scoring.eq('time').all()
    assert not raw.duplicated(['seed', 'record', 'cell']).any()
    assert not primary.duplicated(['seed', 'record']).any()
    values = {}
    for record in RECORDS:
        for field in FIELDS:
            numbers = []
            for training_seed in SEEDS:
                cells = raw[(raw.record == record) & (raw.seed == training_seed)]
                assert len(cells) == 4 and set(cells.cell) == set(CELLS)
                fr, fc, sr, sc = [float(cells.set_index('cell').loc[cell, field]) for cell in CELLS]
                assert np.isfinite([fr, fc, sr, sc]).all()
                interaction = (fr - fc) - (sr - sc)
                saved = contrasts[(contrasts.record == record) & (contrasts.seed == training_seed)
                                  & (contrasts.metric == field)]
                assert len(saved) == 1
                assert np.isclose(interaction, saved.interaction_frequency_minus_shared.iloc[0],
                                  rtol=0, atol=1e-12)
                if field == 'ap':
                    expected = primary[(primary.record == record) & (primary.seed == training_seed)]
                    assert len(expected) == 1
                    assert np.isclose(interaction, expected.interaction_ap.iloc[0], rtol=0, atol=1e-12)
                numbers.append(interaction)
            values[(record, field)] = np.asarray(numbers)
        expected = primary_summary[primary_summary.record == record]
        assert len(expected) == 1 and expected.n_seeds.iloc[0] == 3
        numbers = values[(record, 'ap')].tolist()
        for column, calculated in (('mean', statistics.mean(numbers)),
                                   ('sample_sd', statistics.stdev(numbers)),
                                   ('minimum', min(numbers)), ('maximum', max(numbers))):
            assert np.isclose(calculated, expected[column].iloc[0], rtol=0, atol=1e-12)
    return values


def render(summary, destination):
    values = load_checked(summary)
    outputs = [destination / f'paired-interaction.{extension}' for extension in ('png', 'pdf')]
    assert not any(path.exists() for path in outputs), 'Choose a new destination; do not overwrite figures.'
    destination.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({'font.size': 8, 'axes.titlesize': 9, 'axes.labelsize': 8,
                         'xtick.labelsize': 8, 'ytick.labelsize': 8, 'legend.fontsize': 8,
                         'axes.spines.top': False, 'axes.spines.right': False,
                         'pdf.fonttype': 42, 'savefig.facecolor': 'white'})
    fig, axes = plt.subplots(1, 3, figsize=(6.27, 2.9))
    fig.subplots_adjust(left=.09, right=.985, bottom=.30, top=.78, wspace=.46)
    titles = ('AP interaction', 'Event coverage interaction', 'Normal FPR interaction')
    for axis, field, title in zip(axes, FIELDS, titles):
        axis.axhline(0, color='#858B91', linewidth=.8, linestyle='--', zorder=1)
        for x, record in enumerate(RECORDS):
            observed = 100 * values[(record, field)]
            for offset, value, color, marker in zip((-.13, -.03, .07), observed, COLORS, MARKERS):
                axis.scatter(x + offset, value, s=25, color=color, marker=marker,
                             edgecolors='white', linewidths=.35, zorder=3)
            axis.errorbar(x + .22, statistics.mean(observed),
                          yerr=statistics.stdev(observed.tolist()), fmt='D', markersize=3.5,
                          color='#20272C', ecolor='#20272C', elinewidth=.9,
                          capsize=3, capthick=.9, zorder=4)
        axis.set(title=title, xlim=(-.4, 1.53), xticks=(0, 1),
                 xticklabels=('Test 1', 'Test 2'), ylabel='Interaction (pp)')
        axis.grid(axis='y', color='#D8DCE0', linewidth=.45, alpha=.6, zorder=0)
        axis.margins(y=.18)
        axis.ticklabel_format(axis='y', style='plain', useOffset=False)
    handles = [Line2D([], [], marker=marker, color=color, linestyle='None', markersize=4.5,
                      label=str(training_seed))
               for training_seed, color, marker in zip(SEEDS, COLORS, MARKERS)]
    handles.append(Line2D([], [], marker='D', color='#20272C', linestyle='-', linewidth=.8,
                          markersize=3.5, label='Mean ± sample SD'))
    fig.legend(handles=handles, loc='lower center', bbox_to_anchor=(.52, .04),
               frameon=False, ncol=4, columnspacing=1.1, handletextpad=.45)
    fig.suptitle('Context × frequency: three paired training seeds · TIME', y=.96, fontsize=10)
    fig.savefig(outputs[0], dpi=300)
    fig.savefig(outputs[1])
    plt.close(fig)
    return outputs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--summary-dir', type=Path, default=HERE / 'evidence/evaluation-v1/summary')
    parser.add_argument('--out-dir', type=Path, default=HERE / 'figures')
    args = parser.parse_args()
    for path in render(args.summary_dir, args.out_dir):
        print(path)


if __name__ == '__main__':
    main()
