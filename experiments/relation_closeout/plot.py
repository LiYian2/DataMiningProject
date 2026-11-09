"""Report all sign-by-size cells and positive controls from saved metrics."""
import argparse
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from support import read_table


def plot(evidence,out):
    out.mkdir(parents=True,exist_ok=True);rows=read_table(evidence/'metrics.csv')
    conditions=['positive','negative','mixed']
    methods=[('small','Small CATCH','#0072B2','o',-.18),('large','Larger CATCH','#D55E00','s',-.06),
             ('pooled_ridge','Pooled ridge','#009E73','^',.06),('band_ridge','Band ridge','#CC79A7','D',.18)]
    fig,axs=plt.subplots(1,2,figsize=(9.8,4.8))
    for method,label,color,marker,offset in methods:
        for ax,metric in zip(axs,['ap','alarm_fraction']):
            values=np.array([[float(r[metric]) for r in rows if r['condition']==condition and r['method']==method and r['family']=='relation_flip' and r['form'] in ['joint','score']] for condition in conditions])
            assert values.shape==(3,3)
            ax.errorbar(np.arange(3)+offset,values.mean(1),yerr=values.std(1,ddof=1),fmt=marker,color=color,ms=5,capsize=3,label=label)
    axs[0].set(title='A  Relation anomaly separation',ylabel='Average precision (AP)')
    axs[1].set(title='B  Fixed normal-calibration threshold',ylabel='Recall at q95')
    axs[0].axhline(.5,c='#888888',ls=':',lw=1)
    for ax in axs:
        ax.set_xticks(range(3),['Positive\n(+ / +)','Negative\n(- / -)','Mixed\n(+ / -)'])
        ax.set_ylim(-.035,1.06);ax.set_yticks([0,.25,.5,.75,1]);ax.grid(axis='y',color='#eeeeee');ax.set_axisbelow(True)
    handles,labels=axs[0].get_legend_handles_labels();fig.legend(handles,labels,ncol=4,loc='lower center',bbox_to_anchor=(.54,.12),frameon=False)
    fig.text(.025,.025,'Three fresh paired draws/fits: mean +/- sample SD. Both CATCH sizes receive the same privileged true-pair graph.\nWhole-window joint score; 50% AP prevalence; 2,048 test backgrounds per cell. Larger is one fixed width/depth preset.',fontsize=9)
    fig.subplots_adjust(left=.085,right=.98,top=.90,bottom=.29,wspace=.27)
    fig.savefig(out/'closeout.png',dpi=180,facecolor='white')
    vector=out/'closeout.svg';fig.savefig(vector,metadata={'Date':None});plt.close(fig)
    vector.write_text('\n'.join(line.rstrip() for line in vector.read_text().splitlines())+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--evidence',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'svg.fonttype':'none'})
    plot(a.evidence,a.out)
