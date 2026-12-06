"""Plot small, already aggregated pilot tables; no fitting or new metrics."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def panel(ax, root, kind, order, labels, title):
    normal = pd.read_csv(root / kind / 'normal_transfer.csv').set_index('model')
    cases = pd.read_csv(root / kind / 'target_perturbation_summary.csv').set_index(['model', 'length'])
    fpr = 'normal_fpr' if kind.startswith('catch') else 'normal_train2_fpr'
    values = [np.array([normal.loc[name, fpr] for name in order])*100,
              np.array([cases.loc[(name, 128), 'new_alarm_coverage'] for name in order])*100,
              np.array([cases.loc[(name, 2048), 'new_alarm_coverage'] for name in order])*100]
    x = np.arange(len(order)); width = .25
    for offset, y, color, label in zip([-1, 0, 1], values,
            ['#C65D50', '#3E8C94', '#315B94'],
            ['Normal false alarms', 'New coverage: 128-s shift', 'New coverage: 2048-s shift']):
        bars = ax.bar(x+offset*width, y, width, color=color, label=label)
        ax.bar_label(bars, labels=[f'{v:.1f}' for v in y], fontsize=8, padding=3, rotation=90)
    ax.set_xticks(x, labels, rotation=25, ha='right', fontsize=9)
    ax.set_ylim(0, 69)
    ax.set_ylabel('Percent of points (%)')
    ax.set_title(title, loc='left', fontsize=12, pad=12)
    ax.grid(axis='y', color='#D9DDE2', linewidth=.6)
    ax.set_axisbelow(True)
    ax.spines[['top', 'right']].set_visible(False)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('results', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'pdf.fonttype': 42})
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5), gridspec_kw={'width_ratios': [1.5, 1]})
    panel(axes[0], args.results, 'catch-dc-2021',
          ['catch-original','catch-ac','catch-global','catch-scada','catch-internal','catch-noise','catch-duplicate'],
          ['Original','Dynamic only','Global mean','SCADA mean','Internal mean','Noise control','Copy control'],
          'A. Frozen CATCH checkpoint: a sensitivity / false-alarm tradeoff')
    panel(axes[1], args.results, 'local-prior-2021',
          ['dense','physical','shuffled','generic-sparse'],
          ['Dense context','Physical pairs','Shuffled pairs','Generic sparse'],
          'B. Local predictors: test structure against controls')
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='upper center', bbox_to_anchor=(.5, 1), ncol=3, frameon=False)
    fig.text(.02, .02,
             'Normal HAI train2 and fixed synthetic shifts only; 15 identical scoring targets. '
             'New coverage excludes pre-existing alarms.\n'
             'Panels use different model families; these development results do not establish real-attack performance or causal localization.',
             fontsize=9, color='#454C55')
    fig.subplots_adjust(left=.06, right=.985, top=.86, bottom=.29, wspace=.26)
    for extension in ['png', 'pdf']:
        fig.savefig(args.output / f'pilot_tradeoffs.{extension}', dpi=170)
    plt.close(fig)
    confirmation = args.results / 'train3-confirmation-2021'
    if confirmation.exists():
        base = pd.read_csv(args.results / 'conditional-pilot-2021/normal_transfer.csv').set_index('model')
        local = pd.read_csv(args.results / 'local-prior-2021/normal_transfer.csv').set_index('model')
        fresh = pd.read_csv(confirmation / 'normal_transfer.csv').set_index('model')
        new_cases = pd.read_csv(confirmation / 'target_perturbation_summary.csv').set_index(['model','length'])
        base_cases = pd.read_csv(args.results / 'conditional-pilot-2021/target_perturbation_summary.csv').set_index(['model','length'])
        local_cases = pd.read_csv(args.results / 'local-prior-2021/target_perturbation_summary.csv').set_index(['model','length'])
        names = ['pca', 'ridge-internal', 'local-physical', 'local-generic-sparse', 'local-shuffled']
        labels = ['PCA', 'Dense context', 'Physical pairs', 'Generic sparse', 'Shuffled pairs']
        fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.8))
        y = np.arange(len(names))[::-1]
        for i, name in enumerate(names):
            is_local = name.startswith('local-')
            source_name = name.removeprefix('local-') if is_local else name
            before_fpr = (local if is_local else base).loc[source_name, 'normal_train2_fpr']*100
            after_fpr = fresh.loc[name, 'normal_fpr']*100
            before_rank = (local_cases if is_local else base_cases).loc[(source_name,2048),'target_hit1']*100
            after_rank = new_cases.loc[(name,2048),'target_hit1']*100
            for ax, first, last in [(axes[0], before_fpr, after_fpr), (axes[1], before_rank, after_rank)]:
                ax.plot([first,last], [y[i],y[i]], color='#BAC3CE', linewidth=1.5, zorder=1)
                ax.scatter(first,y[i],marker='o',color='#8C99A9',s=45,zorder=2)
                ax.scatter(last,y[i],marker='D',color='#315B94',s=45,zorder=3)
                ax.annotate(f'{last:.2f}',(last,y[i]),xytext=(5,-16),textcoords='offset points',fontsize=8,color='#315B94')
        for ax in axes:
            ax.set_yticks(y,labels)
            ax.set_ylim(-.65,4.6)
            ax.spines[['top','right']].set_visible(False)
            ax.grid(axis='x',color='#E0E4E9',linewidth=.7)
            ax.set_axisbelow(True)
        axes[0].set_xscale('log');axes[0].set_xlim(.03,160)
        axes[0].set_xticks([.1,1,10,100],['0.1','1','10','100'])
        axes[0].set_xlabel('Normal false alarms (%) — log scale; lower is better')
        axes[0].set_title('A. Frozen thresholds do not ensure transfer',loc='left',fontsize=12)
        axes[1].set_xlim(0,110)
        axes[1].set_xlabel('Injected-target Hit@1 (%) — higher is better')
        axes[1].set_title('B. Residual ranking can fail across records',loc='left',fontsize=12)
        fig.legend([plt.Line2D([],[],color='#8C99A9',marker='o',linestyle=''),
                    plt.Line2D([],[],color='#315B94',marker='D',linestyle='')],
                   ['Normal train2: development','Normal train3: frozen confirmation'],
                   loc='upper center',bbox_to_anchor=(.5,1.01),ncol=2,frameon=False)
        fig.text(.02,.025,'Same saved models and normal-train1 thresholds; no refitting. '
                 'Ranking uses fixed synthetic full-window shifts, not real attack causes.\n'
                 'Train3 confirms these local models only; it becomes development evidence for subsequent architecture choices. Train4 remains reserved.',
                 fontsize=8.5,color='#454C55')
        fig.subplots_adjust(left=.12,right=.985,top=.83,bottom=.23,wspace=.45)
        for extension in ['png','pdf']:
            fig.savefig(args.output / f'confirmation_transfer.{extension}',dpi=180)
        plt.close(fig)


if __name__ == '__main__':
    main()
