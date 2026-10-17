"""Plot completed small summary tables; never load models, labels or raw data."""
import argparse
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    inputs = {}

    def read(folder, name):
        path = args.root / 'results/completion' / folder / name
        inputs[str(path.relative_to(args.root))] = hashlib.sha256(path.read_bytes()).hexdigest()
        return json.loads(path.read_text()) if path.suffix == '.json' else pd.read_csv(path)

    def save(fig, name):
        for suffix in ('png', 'pdf', 'svg'):
            fig.savefig(args.out / f'{name}.{suffix}', dpi=200, facecolor='white')
        plt.close(fig)

    plt.rcParams.update({'font.size': 10, 'axes.spines.top': False,
                         'axes.spines.right': False, 'svg.fonttype': 'none'})
    assert read('mask-summary-v1', 'status.json')['status'] == 'COMPLETED'
    mask = read('mask-summary-v1', 'metrics.csv')
    mask = mask[mask.scoring.eq('time') & mask.role.eq('main')]
    names = ('frequency', 'shared', 'independent')
    fig, axes = plt.subplots(2, 2, figsize=(10, 7))
    for column, record in enumerate((1, 2)):
        for row, (metric, label) in enumerate((('ap', 'Average precision'),
                                               ('event_macro_coverage', 'Mean within-event coverage'))):
            ax = axes[row, column]
            for context, color, marker in (('zero', '#526879', 'o'), ('real', '#007F78', 's')):
                values = mask[mask.record.eq(record) & mask.context.eq(context)].set_index('mask')
                assert set(values.index) == set(names)
                ax.plot(range(3), values.loc[list(names), metric], marker=marker,
                        color=color, linewidth=1.6, label=f'{context} extra context')
            ax.set(xticks=range(3), xticklabels=names, ylim=(0, 1), ylabel=label,
                   title=f'Observed test{record}: TIME score')
            ax.grid(axis='y', alpha=.2)
    axes[0, 0].legend(frameon=False)
    fig.suptitle('Does extra context help under different relationship masks?', fontsize=14)
    fig.text(.08, .025, 'One matched training seed; fixed normal calibration. Both attack records were already observed.\n'
             'Six main cells shown; copy controls, all three scores and all 52 events remain in the tables.', fontsize=9)
    fig.subplots_adjust(left=.08, right=.97, top=.89, bottom=.15, hspace=.38, wspace=.3)
    save(fig, 'mask_context')

    assert read('loop-summary-v1', 'status.json')['status'] == 'COMPLETED'
    normal = read('loop-summary-v1', 'normal_scores.csv')
    mse = read('loop-summary-v1', 'normal_mse.csv')
    probe = read('loop-summary-v1', 'probe_all.csv')
    gate = read('loop-summary-v1', 'gate.json')
    cells = ['reference', 'physical', 'shuffled', 'physical-weak']
    cells += [name for name in ('generic1', 'generic2', 'generic3') if name in normal.cell.values]
    labels = [name + (' *' if name == gate['matched_generic'] else '') for name in cells]
    x = np.arange(len(cells))
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    for period, color, marker in (('validation1', '#31688E', 'o'),
                                   ('validation2', '#8B5B93', 's'), ('train3', '#BB671E', '^')):
        table = normal[normal.period.eq(period) & normal.scoring.eq('time')].set_index('cell')
        axes[0, 0].plot(x, table.loc[cells, 'normal_fpr'] * 100, marker=marker, color=color, label=period)
        table = mse[mse.period.eq(period)].set_index('cell')
        axes[0, 1].plot(x, table.loc[cells, 'mse'] / table.loc['reference', 'mse'], marker=marker,
                        color=color, label=period)
    axes[0, 0].axhline(2, color='#A33C36', linestyle='--', linewidth=1, label='2% gate')
    axes[0, 1].axhline(1.05, color='#A33C36', linestyle='--', linewidth=1, label='1.05× gate')
    axes[0, 0].set(ylabel='Normal false positives (%)', title='Normal calibration transfer', ylim=(0, None))
    axes[0, 1].set(ylabel='Target15 MSE / reference MSE', title='Normal reconstruction', ylim=(0, None))
    for length, color, marker in ((128, '#007F78', 'o'), (512, '#BB671E', 's')):
        table = probe[probe.scoring.eq('time') & probe.length.eq(length)].set_index('cell')
        for ax, metric in ((axes[1, 0], 'interior_new_coverage'), (axes[1, 1], 'post128_new_coverage')):
            ax.plot(x, table.loc[cells, metric] * 100, marker=marker, color=color, label=f'Step {length}')
    axes[1, 0].set(ylabel='New interior coverage (%)', title='Sustained response; trim 32 points per end', ylim=(0, 100))
    axes[1, 1].set(ylabel='New post-interval coverage (%)', title='Alarms in the next 128 points', ylim=(0, 100))
    primary = probe[probe.scoring.eq('time') & probe.cell.eq('physical')].set_index('length')
    axes[1, 0].text(.04, .53,
        f"Physical: {100 * primary.loc[128, 'interior_new_coverage']:.4f}% (128)\n"
        f"                 {100 * primary.loc[512, 'interior_new_coverage']:.4f}% (512)",
        transform=axes[1, 0].transAxes, fontsize=9)
    axes[1, 1].axhline(5, color='#A33C36', linestyle='--', linewidth=1, label='5% gate')
    for ax in axes.flat:
        ax.set_xticks(x, labels, rotation=25, ha='right')
        ax.grid(axis='y', alpha=.2)
        ax.legend(frameon=False, fontsize=8)
    fig.suptitle(f'Soft loop prior: {gate["decision"]}', fontsize=14)
    fig.text(.07, .025, '* = normal-density-matched generic control, when available. Every tried generic model is shown.\n'
             'One seed; 8 dependent backgrounds × 15 targets × 2 signs per length. TIME is the frozen primary score.', fontsize=9)
    fig.subplots_adjust(left=.07, right=.98, top=.91, bottom=.17, hspace=.62, wspace=.27)
    save(fig, 'loop_prior')
    (args.out / 'provenance.json').write_text(json.dumps(dict(input_sha256=inputs,
        source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        matplotlib=matplotlib.__version__, pandas=pd.__version__, model_forwards=0), indent=2) + '\n')


if __name__ == '__main__':
    main()
