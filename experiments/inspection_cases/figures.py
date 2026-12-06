"""Standalone figures from small tables; CLI writes to a NEW figure directory."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

COLORS = {'observed': '#263238', 'catch': '#007C91', 'loo': '#C46526', 'rms': '#8064A2'}


def save(fig, folder, stem):
    for extension in ('png', 'pdf'):
        fig.savefig(folder / f'{stem}.{extension}', dpi=180)
    plt.close(fig)


def render(data, destination):
    data, destination = Path(data), Path(destination)
    destination.mkdir(parents=True, exist_ok=False)
    plt.rcParams.update({'font.size': 10, 'axes.spines.top': False,
                         'axes.spines.right': False, 'pdf.fonttype': 42})
    metadata = json.loads((data / 'case_selection.json').read_text())
    for case in metadata['cases']:
        frame = pd.read_csv(data / f"case-{case['attack_id']}-seed2021.csv")
        x = (frame.sample_index - case['start_index']) / 60
        duration = (case['end_exclusive'] - case['start_index']) / 60
        fig, axes = plt.subplots(3, 1, figsize=(11, 9), sharex=True, layout='constrained')
        for column, label, color in (
                ('observed_fit_sd', 'Observed target', COLORS['observed']),
                ('catch_prediction_fit_sd', 'CATCH reconstruction', COLORS['catch']),
                ('loo_prediction_fit_sd', 'LOO prediction', COLORS['loo'])):
            axes[0].plot(x, frame[column], label=label, color=color, linewidth=1.3)
        axes[0].set(ylabel='Fixed fit SD units', title=f"{case['attack_id']}: {case['target']} ({case['selection_rule']})")
        axes[0].legend(loc='best', ncol=3, fontsize=9)
        axes[1].plot(x, frame.catch_score / frame.catch_threshold, color=COLORS['catch'], label='CATCH TIME / frozen threshold')
        axes[1].plot(x, frame.loo_score / frame.loo_threshold, color=COLORS['loo'], label='LOO TIME / frozen threshold')
        axes[1].axhline(1, color='black', linestyle='--', linewidth=1, label='Alarm threshold = 1')
        axes[1].set_yscale('symlog', linthresh=1)
        axes[1].set_ylabel('Score / threshold')
        axes[1].legend(loc='best', fontsize=9)
        for column, label, color in (
                ('catch_raw_rank', 'CATCH raw', COLORS['catch']),
                ('loo_raw_rank', 'LOO raw', COLORS['loo']),
                ('loo_fit_rms_rank', 'LOO fit-RMS', COLORS['rms'])):
            axes[2].step(x, frame[column], where='post', color=color, linewidth=1.2, label=label)
        axes[2].set(ylim=(15.5, .5), yticks=[1, 3, 5, 10, 15], ylabel='Direct target rank\n(trailing 64 samples)', xlabel='Minutes relative to annotated event start')
        axes[2].legend(loc='best', ncol=3, fontsize=9)
        first = case['seed2021_first_positive_index']
        available = case['seed2021_available_index']
        for axis in axes:
            axis.axvspan(0, duration, color='#B9BFC5', alpha=.25, label='_nolegend_')
            if first is not None:
                axis.axvline((first-case['start_index'])/60, color='#42667A', linestyle=':', linewidth=1.3)
                axis.axvline((available-case['start_index'])/60, color='#8E3B46', linestyle='--', linewidth=1.3)
        if first is not None:
            left, right = (first-case['start_index'])/60, (available-case['start_index'])/60
            axes[1].annotate('', xy=(right,.90), xytext=(left,.90), xycoords=('data','axes fraction'),
                             arrowprops={'arrowstyle':'<->', 'color':'#8E3B46'})
            axes[1].text(.02,.98, f'First positive sample: {first}  |  score available: {available}\n'
                          f'Window wait: {available-first} s (compute/transport excluded)',
                          transform=axes[1].transAxes, va='top', fontsize=9,
                          bbox={'facecolor':'white','alpha':.9,'edgecolor':'none'})
            chosen = frame[frame.sample_index == available].iloc[0]
            for column,color in [('loo_raw_rank',COLORS['loo']),('loo_fit_rms_rank',COLORS['rms'])]:
                axes[2].scatter([right],[chosen[column]],s=55,color=color,marker='D',zorder=5)
        else:
            axes[1].text(.02,.95,'No positive CATCH sample in this event',transform=axes[1].transAxes,va='top')
        fig.suptitle('Fixed detector; readout changes variable inspection only', fontsize=13)
        fig.supxlabel('Gray = annotated attack interval (evaluation only). Dotted = positive sample; dashed = report time.\n'
                      'Diamonds = current LOO ranks at report time; retrospective ranks are not online alarms.', fontsize=9)
        save(fig,destination,f"case-{case['attack_id']}")

    timeline = pd.read_csv(data/'train4-pcv02-display60.csv')
    blocks = pd.read_csv(data/'train4-pcv02-blocks.csv')
    fig,axes=plt.subplots(2,1,figsize=(11,7.4),sharex=True,layout='constrained')
    h=(timeline.start+timeline.end)/7200
    axes[0].fill_between(h,timeline.observed_min,timeline.observed_max,color=COLORS['observed'],alpha=.15,label='Observed 60 s range')
    axes[0].plot(h,timeline.observed_mean,color=COLORS['observed'],linewidth=1,label='Observed 60 s mean')
    axes[0].plot(h,timeline.predicted_mean,color=COLORS['loo'],linewidth=1,label='LOO predicted 60 s mean')
    axes[0].set(ylabel='PCV02 valve position (%)',title='All 54.61 h of saved normal train4; no recentering or threshold update')
    axes[0].legend(fontsize=9,ncol=3)
    centers=(blocks.start+blocks.end)/7200
    for column,label,color in [('loo_fpr','LOO',COLORS['loo']),('catch_fpr','CATCH 2021',COLORS['catch'])]:
        axes[1].plot(centers,100*blocks[column],'o-',label=label,color=color)
    for axis in axes:
        for end in blocks.end.iloc[:-1]: axis.axvline(end/3600,color='#8E969B',linewidth=.7,linestyle=':')
        axis.set_xlim(0,int(blocks.end.iloc[-1])/3600)
    axes[1].set(ylim=(-2,105),ylabel='Normal points alarmed (%)',xlabel='Hours from train4 start')
    axes[1].legend()
    fig.suptitle('Normal regime change and alarm reliability: eight predetermined equal blocks',fontsize=13)
    fig.supxlabel('Top: disjoint 60 s display summaries, retaining the final short bin. Bottom: full-resolution fixed-threshold metrics.\n'
                  'Position and prediction are reconstructed from saved fit-scaled arrays; no raw data or model is rerun.',fontsize=9)
    save(fig,destination,'normal-pcv02')


if __name__ == '__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('tables',type=Path)
    parser.add_argument('new_figure_directory',type=Path)
    args=parser.parse_args()
    render(args.tables,args.new_figure_directory)
