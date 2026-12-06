"""Conditional branch-seed summaries, paired contrasts and graph/top1 stability."""
import argparse
import itertools
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('bundle',type=Path)
    args=parser.parse_args()
    base=args.bundle/'results/dynamics'
    out=args.bundle/'summary'
    modes=['sparse','physical','shuffled']
    locations={2021:base/'self-cross-v2-2021',3021:base/'context-seeds/3021',4021:base/'context-seeds/4021'}
    rows=[]; cases={}; graphs={}
    for seed,folder in locations.items():
        assert json.loads((folder/'status.json').read_text())['status']=='COMPLETED'
        normal=pd.read_csv(folder/'normal_scores.csv')
        shifts=pd.read_csv(folder/'target_shift_cases.csv')
        cases[seed]=shifts
        graphs[seed]=pd.read_csv(folder/'graph_weights.csv')
        for mode in modes:
            models={r['model']:r for r in json.loads((folder/'models.json').read_text())}
            curve=json.loads((folder/mode/'training.json').read_text())
            best=curve[models[mode]['best_epoch']-1]
            for form in ('self','corrected','cross','dual'):
                n=normal[(normal.period=='train3')&(normal.model==mode)&(normal.scoring==form)].iloc[0]
                a=shifts[(shifts.model==mode)&(shifts.scoring==form)&(shifts.duration==128)]
                b=shifts[(shifts.model==mode)&(shifts.scoring==form)&(shifts.duration==512)]
                own=shifts[(shifts.model==mode)&(shifts.scoring=='self')]
                gains=[x.new_alarm_coverage.mean()-own[own.duration==length].new_alarm_coverage.mean()
                       for x,length in [(a,128),(b,512)]]
                rows.append(dict(seed=seed,model=mode,scoring=form,normal_fpr=n.normal_fpr,
                    validation_cross_mse=best['validation_cross_mse'],
                    validation_corrected_mse=best['validation_corrected_mse'],best_epoch=best['epoch'],
                    new_coverage128=a.new_alarm_coverage.mean(),new_coverage512=b.new_alarm_coverage.mean(),
                    interior_coverage128=a.interior_new_coverage.mean(),joint_hit1_128=a.joint_hit1.mean(),
                    gain128=gains[0],gain512=gains[1],passes_gate=bool(n.normal_fpr<=.02 and min(gains)>=.1)))
    table=pd.DataFrame(rows)
    table.to_csv(out/'seed_results.csv',index=False)
    quantities=['normal_fpr','new_coverage128','new_coverage512','interior_coverage128','joint_hit1_128']
    table.groupby(['model','scoring'])[quantities].agg(['mean','std']).to_csv(out/'seed_mean_sd.csv')
    paired=[]
    for form in ('corrected','cross','dual'):
        for comparator in ('sparse','shuffled'):
            a=table[(table.model=='physical')&(table.scoring==form)].set_index('seed')
            b=table[(table.model==comparator)&(table.scoring==form)].set_index('seed')
            for seed in locations:
                paired.append(dict(seed=seed,scoring=form,contrast=f'physical-minus-{comparator}',
                    **{k:float(a.loc[seed,k]-b.loc[seed,k]) for k in quantities}))
    pd.DataFrame(paired).to_csv(out/'paired_seed_differences.csv',index=False)
    stability=[]
    keys=['window','channel','sign','duration']
    for mode in modes:
        for a,b in itertools.combinations(locations,2):
            ga=graphs[a].query('model==@mode and active')
            gb=graphs[b].query('model==@mode and active')
            values=[]
            for target in ga.target.unique():
                sa=set(ga[ga.target==target].source);sb=set(gb[gb.target==target].source)
                values.append(len(sa&sb)/len(sa|sb))
            for form in ('corrected','cross','dual'):
                ca=cases[a].query('model==@mode and scoring==@form').set_index(keys)
                cb=cases[b].query('model==@mode and scoring==@form').set_index(keys)
                assert ca.index.equals(cb.index)
                stability.append(dict(model=mode,scoring=form,seed_a=a,seed_b=b,
                    graph_neighbor_jaccard=float(np.mean(values)),
                    synthetic_top1_agreement=float((ca.top_target==cb.top_target).mean())))
    pd.DataFrame(stability).to_csv(out/'conditional_stability.csv',index=False)
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42})
    fig,axes=plt.subplots(1,3,figsize=(12,4))
    colors={'sparse':'#DB9E36','physical':'#22836E','shuffled':'#BA6072'}
    forms=['corrected','cross','dual'];x=np.arange(3)
    for k,mode in enumerate(modes):
        for ax,column in zip(axes,['normal_fpr','new_coverage128','new_coverage512']):
            group=table[table.model==mode].groupby('scoring')[column]
            mean=group.mean().loc[forms]*100
            # With n=3, show every realized seed and its mean. SD is in the
            # companion table; do not clip mean+SD outside the0..100domain.
            ax.plot(x+(k-1)*.16,mean,'_',ms=16,mew=2,color=colors[mode],label=mode)
            for seed in locations:
                values=table[(table.model==mode)&(table.seed==seed)].set_index('scoring').loc[forms,column]*100
                ax.scatter(x+(k-1)*.16,values,s=28,color=colors[mode],alpha=.65)
    axes[0].axhline(2,color='black',ls='--',lw=1)
    for ax,title in zip(axes,['Normal train3 false alarms','128-point new coverage','512-point new coverage']):
        ax.set_xticks(x,forms);ax.set_title(title);ax.set_ylim(bottom=0);ax.set_ylabel('Percent of points')
    axes[1].set_ylim(0,105);axes[2].set_ylim(0,105)
    fig.legend(*axes[0].get_legend_handles_labels(),loc='lower center',ncol=3,frameon=False)
    fig.suptitle('Three contextual initializations; self checkpoint fixed (dots: seeds, bars: means)',fontsize=12)
    fig.tight_layout(rect=[0,.12,1,.94])
    for ext in ('png','pdf'):fig.savefig(out/f'conditional_three_seeds.{ext}',dpi=180,bbox_inches='tight')
    print(table[table.scoring.isin(['cross','dual'])].to_string(index=False))


if __name__=='__main__':main()
