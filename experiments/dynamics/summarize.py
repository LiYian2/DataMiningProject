"""Small saved-table summaries; no training, label access or threshold selection."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

MODES = ['dense', 'sparse', 'physical', 'shuffled']
COLORS = ['#5470A5', '#DB9E36', '#22836E', '#BA6072']


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('result', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    normal = pd.read_csv(args.result/'normal_scores.csv')
    shifts = pd.read_csv(args.result/'target_shift_cases.csv')
    stress = pd.read_csv(args.result/'valve_semantic_cases.csv')
    graph = pd.read_csv(args.result/'graph_weights.csv')
    metrics = ['coverage','new_alarm_coverage','baseline_coverage','onset5_new_coverage',
               'interior_new_coverage','hit','target_hit1','joint_hit1']
    summary = shifts.groupby(['model','scoring','duration'])[metrics].mean().reset_index()
    summary.to_csv(args.output/'duration_summary.csv',index=False)
    semantic = stress[stress.changed].groupby(['model','scoring','kind'])[
        ['coverage','new_alarm_coverage','baseline_coverage','cross_output_rms','correction_output_rms']].mean().reset_index()
    semantic.to_csv(args.output/'valve_stress_summary.csv',index=False)
    normal[normal.period=='train3'].to_csv(args.output/'normal_transfer.csv',index=False)
    graph_summary = graph.groupby('model').apply(lambda x: pd.Series({
        'active_edges_per_target':x.groupby('target').active.sum().mean(),
        'entropy':x.groupby('target').entropy.first().mean(),
        'mean_effective_neighbors':np.exp(x.groupby('target').entropy.first()).mean(),
        'documented_edges_active':x[x.documented].active.sum(),
        'mean_documented_edge_weight':x[x.documented].weight.mean()}),include_groups=False).reset_index()
    graph_summary.to_csv(args.output/'graph_summary.csv',index=False)
    gates=[]
    for mode in MODES:
        for form in ('corrected','cross','dual'):
            fpr=float(normal[(normal.model==mode)&(normal.period=='train3')&(normal.scoring==form)].normal_fpr.iloc[0])
            gains=[]
            for length in (128,512):
                base=summary[(summary.model==mode)&(summary.scoring=='self')&(summary.duration==length)].new_alarm_coverage.iloc[0]
                value=summary[(summary.model==mode)&(summary.scoring==form)&(summary.duration==length)].new_alarm_coverage.iloc[0]
                gains.append(float(value-base))
            gates.append(dict(model=mode,scoring=form,normal3_fpr=fpr,gain128=gains[0],gain512=gains[1],
                              passes_bounded_gate=bool(fpr<=.02 and min(gains)>=.1)))
    pd.DataFrame(gates).to_csv(args.output/'decision_gate.csv',index=False)
    (args.output/'counts.json').write_text(json.dumps(dict(
        target_shift_cases_per_model_scoring=len(shifts)//16,
        semantic_cases_per_model_scoring=len(stress)//16,
        unmodified_semantic_cases_per_model_scoring=int((~stress.changed).sum()//16),
        invalid_changed_ranges=int((stress.changed&~stress.range_valid).sum()),
        attack_data_used=False,train4_used=False),indent=2)+'\n')
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,
                         'pdf.fonttype':42,'savefig.dpi':180})
    fig,axes=plt.subplots(1,3,figsize=(13,4.2))
    forms=['self','corrected','cross','dual']
    x=np.arange(len(forms)); width=.18
    for k,mode in enumerate(MODES):
        table=normal[(normal.model==mode)&(normal.period=='train3')].set_index('scoring')
        axes[0].bar(x+(k-1.5)*width,table.loc[forms,'normal_fpr']*100,width,color=COLORS[k],label=mode)
        for a,length in zip(axes[1:],(128,512)):
            table=summary[(summary.model==mode)&(summary.duration==length)].set_index('scoring')
            a.bar(x+(k-1.5)*width,table.loc[forms,'new_alarm_coverage']*100,width,color=COLORS[k])
    axes[0].axhline(2,color='black',lw=1,ls='--',alpha=.6)
    for ax,title in zip(axes,['Normal train3 false alarms','128-point target offsets','512-point target offsets']):
        ax.set_xticks(x,forms);ax.set_title(title);ax.set_ylabel('Percent of points');ax.set_ylim(bottom=0)
    axes[1].set_ylim(0,105);axes[2].set_ylim(0,105)
    fig.legend(*axes[0].get_legend_handles_labels(),loc='lower center',ncol=4,frameon=False)
    fig.suptitle('Normal prediction, sustained evidence and false alarms are separate objectives',fontsize=13)
    fig.tight_layout(rect=[0,.10,1,.95])
    for ext in ('png','pdf'): fig.savefig(args.output/f'normal_and_coverage.{ext}',bbox_inches='tight')
    plt.close(fig)
    fig,axes=plt.subplots(1,3,figsize=(12,3.8),sharey=True)
    for ax,form in zip(axes,['corrected','cross','dual']):
        for k,mode in enumerate(MODES):
            t=summary[(summary.model==mode)&(summary.scoring==form)].sort_values('duration')
            ax.plot(t.duration,t.interior_new_coverage*100,'o-',label=mode,color=COLORS[k])
        t=summary[(summary.model=='dense')&(summary.scoring=='self')].sort_values('duration')
        ax.plot(t.duration,t.interior_new_coverage*100,'--',label='self only',color='#444444')
        ax.set_xscale('log',base=2);ax.set_xticks([8,128,512],['8','128','512'])
        ax.set_xlabel('Offset duration (points)');ax.set_title(form);ax.set_ylim(-2,102)
    axes[0].set_ylabel('New coverage after first5 points (%)')
    fig.legend(*axes[0].get_legend_handles_labels(),loc='lower center',ncol=5,frameon=False)
    fig.suptitle('Interior coverage excludes the initial forecast-history transition',fontsize=13)
    fig.tight_layout(rect=[0,.12,1,.95])
    for ext in ('png','pdf'): fig.savefig(args.output/f'interior_coverage.{ext}',bbox_inches='tight')
    plt.close(fig)
    fig,axes=plt.subplots(1,3,figsize=(12,4),sharey=True)
    kinds=['position_only','command_only','coordinated'];x=np.arange(3)
    for ax,form in zip(axes,['corrected','cross','dual']):
        for k,mode in enumerate(MODES):
            t=semantic[(semantic.model==mode)&(semantic.scoring==form)].set_index('kind')
            ax.bar(x+(k-1.5)*width,t.loc[kinds,'new_alarm_coverage']*100,width,color=COLORS[k],label=mode)
        ax.set_xticks(x,['Position\nonly','Command\nonly','Both']);ax.set_title(form);ax.set_ylim(0,102)
    axes[0].set_ylabel('New alarm coverage (%)')
    fig.legend(*axes[0].get_legend_handles_labels(),loc='lower center',ncol=4,frameon=False)
    fig.suptitle('Same bounded raw offset: an alarm does not identify which side is faulty',fontsize=13)
    fig.tight_layout(rect=[0,.12,1,.95])
    for ext in ('png','pdf'): fig.savefig(args.output/f'valve_ambiguity.{ext}',bbox_inches='tight')
    plt.close(fig)
    print(pd.DataFrame(gates).to_string(index=False))
    print(graph_summary.to_string(index=False))


if __name__=='__main__': main()
