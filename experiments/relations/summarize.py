"""Assemble small saved-result tables and publication figures; never refit a model."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--bundle', type=Path, required=True)
    args = parser.parse_args()
    out = args.bundle
    root = out / 'results/relations'
    figures = out / 'figures'
    figures.mkdir(exist_ok=True)
    normal, cases, training = [], [], []
    for mode in ('existing', 'real', 'duplicate', 'noise', 'target-only'):
        folder = root / ('target-only-context-2021' if mode == 'target-only' else 'catch-context-2021') / mode
        if not (folder / 'manifest.json').exists():
            continue
        table = pd.read_csv(folder / 'normal_scores.csv')
        table['model'] = 'catch-' + mode
        normal.append(table)
        table = pd.read_csv(folder / 'partial_shift_cases.csv')
        table['model'] = 'catch-' + mode
        cases.append(table)
        manifest = json.loads((folder / 'manifest.json').read_text())
        training.append({'model': 'catch-'+mode, **manifest})
    table = pd.read_csv(root / 'baselines-2021/normal_scores.csv')
    table['scoring'] = table.model.map(lambda name: name.split('-')[-1] if name != 'if' else 'time')
    table['model'] = table.model.map(lambda name: 'pca' if name.startswith('pca-') else name)
    normal.append(table)
    table = pd.read_csv(root / 'baselines-2021/partial_shift_cases.csv')
    table['model'] = table.model.replace({'pca-time': 'pca'})
    cases.append(table)
    normal.append(pd.read_csv(root / 'gdn-2021/normal_scores.csv'))
    for model in ('gdn', 'persistence'):
        cases.append(pd.read_csv(root / f'gdn-2021/{model}/partial_shift_cases.csv'))
    folder = root / 'gdn-diagnosis-2021/self-only'
    normal.append(pd.read_csv(folder / 'normal_scores.csv'))
    cases.append(pd.read_csv(folder / 'partial_shift_cases.csv'))
    normal = pd.concat(normal, ignore_index=True)
    cases = pd.concat(cases, ignore_index=True)
    normal.to_csv(out / 'normal_metrics_all.csv', index=False)
    cases.to_csv(out / 'partial_shift_cases_all.csv', index=False)
    summary = cases.groupby('model').agg(cases=('coverage', 'size'),
        coverage=('coverage', 'mean'), new_coverage=('new_alarm_coverage', 'mean'),
        hit=('hit', 'mean'), hit1=('target_hit1', 'mean'), joint1=('joint_hit1', 'mean'),
        valve_bounds_violated_fraction_among_valve_cases=('out_of_valve_bounds_fraction', 'mean'))
    summary.to_csv(out / 'partial_shift_summary_all.csv')
    pd.DataFrame(training).to_csv(out / 'catch_training_summary.csv', index=False)
    plt.rcParams.update({'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False,
                         'figure.facecolor': 'white', 'savefig.facecolor': 'white'})
    order = ['catch-target-only', 'catch-existing', 'catch-real', 'catch-duplicate', 'catch-noise',
             'pca', 'if', 'gdn', 'gdn-self-only', 'persistence']
    order = [name for name in order if name in set(normal.model)]
    labels = {'catch-target-only': 'CATCH targets only', 'catch-existing': 'CATCH existing context',
              'catch-real': 'CATCH real End', 'catch-duplicate': 'CATCH duplicate',
              'catch-noise': 'CATCH noise', 'pca': 'PCA', 'if': 'Isolation Forest',
              'gdn': 'GDN adapted', 'gdn-self-only': 'GDN self-only', 'persistence': 'Last value'}
    colors = ['#356c96' if name.startswith('catch') else '#3b8b73' if name in ('pca', 'if') else '#98689a' for name in order]
    normals = normal[(normal.period == 'train3') & (normal.scoring == 'time')].set_index('model')
    fig, axes = plt.subplots(1, 3, figsize=(13, 5.4), layout='constrained', sharey=True)
    for axis, values, title in zip(axes,
        [normals.loc[order, 'normal_fpr']*100, summary.loc[order, 'new_coverage']*100,
         summary.loc[order, 'joint1']*100],
        ['Normal train3 false alarms (%)', 'New synthetic-point coverage (%)', 'Synthetic joint detection + Hit@1 (%)']):
        axis.barh(np.arange(len(order)), values, color=colors)
        axis.set_title(title, fontsize=10)
        axis.grid(axis='x', alpha=.2)
        axis.set_yticks(np.arange(len(order)), [labels[name] for name in order])
    axes[0].invert_yaxis()
    axes[1].set_xlim(0, 100)
    axes[2].set_xlim(0, 105)
    axes[2].text(.98, .015, 'IF channel attribution: unavailable', transform=axes[2].transAxes,
                 ha='right', fontsize=8, color='#555555')
    fig.suptitle('Low false alarms, broad coverage and correct attribution are different objectives', fontsize=13)
    fig.savefig(figures / 'normal_and_synthetic.png', dpi=180)
    fig.savefig(figures / 'normal_and_synthetic.pdf')
    plt.close(fig)
    # Equal-update graph control: curves and mechanistically predicted onset-only behavior.
    first = pd.DataFrame(json.loads((root / 'gdn-2021/training.json').read_text()))
    second = pd.DataFrame(json.loads((root / 'gdn-diagnosis-2021/training.json').read_text()))
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), layout='constrained')
    axes[0].plot(first.epoch, first.validation_mse, 'o-', color='#98689a', label='Learned top-5 graph')
    axes[0].plot(second.epoch, second.validation_mse, 'o-', color='#356c96', label='Self-edge control')
    persistence = normal[(normal.model == 'persistence') & normal.period.str.startswith('validation') & (normal.scoring == 'time')].mean_score.mean()
    axes[0].axhline(persistence, color='#3b8b73', linestyle='--', label='Last value')
    axes[0].set_yscale('log')
    axes[0].set(xlabel='Epoch (1,536 updates each)', ylabel='Normal validation MSE (log)', title='Matched initialization / 15,360 updates')
    axes[0].legend(fontsize=9)
    names = ['gdn', 'gdn-self-only', 'persistence']
    x = np.arange(3)
    axes[1].bar(x-.18, summary.loc[names, 'new_coverage']*100, width=.35, color='#356c96', label='New point coverage')
    axes[1].bar(x+.18, summary.loc[names, 'joint1']*100, width=.35, color='#b38b40', label='Joint detection + Hit@1')
    axes[1].set_xticks(x, [labels[name] for name in names])
    axes[1].set(ylabel='Percent of points / cases', title='128-point shifts: success depends on the denominator')
    axes[1].set_ylim(0, 108)
    axes[1].legend(fontsize=9)
    for axis in axes:
        axis.grid(axis='y', alpha=.2)
    fig.suptitle('Seed2021 mechanism diagnosis; later seed confirmation is shown separately', fontsize=11)
    fig.savefig(figures / 'gdn_diagnosis.png', dpi=180)
    fig.savefig(figures / 'gdn_diagnosis.pdf')
    plt.close(fig)
    redundant = pd.read_csv(root / 'normal-data-2021/context_redundancy.csv')
    current = redundant[redundant.model == 'current']
    minimum = current.groupby('channel').r2.min().sort_values()
    transfer = current[current.record == 3].set_index('channel').loc[minimum.index].r2
    fig, axis = plt.subplots(figsize=(9.5, 6), layout='constrained')
    y = np.arange(len(minimum))
    axis.scatter(minimum, y, label='Minimum across five normal segments', color='#356c96')
    axis.scatter(transfer, y, marker='x', label='Normal train3', color='#c58b2b')
    axis.axvline(.99, color='#999999', linestyle='--', linewidth=.8)
    axis.set_yticks(y, minimum.index)
    axis.set(xlabel='R² of End signal predicted from 29 existing inputs (Ridge, no history)',
             title='18 of 21 added controller signals are highly predictable from existing inputs')
    axis.legend(loc='upper left', fontsize=9)
    axis.grid(axis='x', alpha=.2)
    fig.savefig(figures / 'end_redundancy.png', dpi=180)
    fig.savefig(figures / 'end_redundancy.pdf')
    plt.close(fig)
    metrics = pd.read_csv(root / 'attack-evaluation-2021/metrics.csv')
    primary = ['catch-existing-time', 'catch-real-time', 'catch-duplicate-time', 'catch-noise-time',
               'pca-time', 'if', 'gdn-time', 'persistence-time']
    names = ['CATCH existing', 'CATCH real End', 'CATCH duplicate', 'CATCH noise', 'PCA', 'IF', 'GDN', 'Last value']
    fig, axes = plt.subplots(2, 3, figsize=(13, 8), layout='constrained')
    for i, record in enumerate((1, 2)):
        table = metrics[metrics.record == record].set_index('model').loc[primary]
        for axis, column, multiplier, title in zip(axes[i],
            ['ap', 'normal_fpr', 'event_macro_coverage'], [1, 100, 100],
            ['Average precision', 'Normal false alarms (%)', 'Event macro point coverage (%)']):
            axis.barh(np.arange(8), table[column]*multiplier, color=['#356c96']*4+['#3b8b73']*2+['#98689a']*2)
            axis.set_yticks(np.arange(8), names)
            axis.invert_yaxis()
            axis.set_title(f'Test{record}: {title}', fontsize=10)
            axis.grid(axis='x', alpha=.2)
            axis.set_xlim(0, {'ap': .55, 'normal_fpr': 4, 'event_macro_coverage': 60}[column])
    fig.suptitle('Frozen time scores on observed attacks: exploratory comparison, one seed', fontsize=13)
    fig.savefig(figures / 'attack_tradeoffs.png', dpi=180)
    fig.savefig(figures / 'attack_tradeoffs.pdf')
    plt.close(fig)
    seed_path = root / 'gdn-seeds-2021-3021-4021/all_six_results.csv'
    if seed_path.exists():
        seed_table = pd.read_csv(seed_path)
        fig, axes = plt.subplots(1, 3, figsize=(12, 4), layout='constrained')
        for axis, field, factor, title in zip(axes,
            ['validation_mse', 'normal_train3_fpr', 'new_partial_shift_coverage'], [1, 100, 100],
            ['Validation MSE (log)', 'Normal train3 false alarms (%)', 'New partial-shift coverage (%)']):
            for offset, kind, color in [(-.18, 'learned', '#98689a'), (.18, 'self-only', '#356c96')]:
                values = seed_table[seed_table.kind == kind].sort_values('seed')
                axis.bar(np.arange(3)+offset, values[field]*factor, width=.35, color=color, label=kind)
            axis.set_xticks(np.arange(3), ['2021', '3021', '4021'])
            axis.set(xlabel='Seed', title=title)
            axis.grid(axis='y', alpha=.2)
        axes[0].set_yscale('log')
        fig.legend(*axes[0].get_legend_handles_labels(), loc='outside lower center', ncols=2, fontsize=9)
        fig.suptitle('Three paired seeds, same 15,360 updates: prediction improvement and coverage diverge', fontsize=12)
        fig.savefig(figures / 'gdn_three_seeds.png', dpi=180)
        fig.savefig(figures / 'gdn_three_seeds.pdf')
        plt.close(fig)
    print(f'Saved tables and figures to {out.resolve()}')


if __name__ == '__main__':
    main()
