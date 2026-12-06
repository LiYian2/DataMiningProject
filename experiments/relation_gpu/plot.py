"""Figures from saved metrics only; no model/data generation."""
import argparse
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from support import read_table


def plot(task,evidence,out):
    out.mkdir(parents=True,exist_ok=True);rows=read_table(evidence/'metrics.csv')
    if task=='confirmation':
        methods=['released','independent','oracle_mask','channel_power','pooled_ridge','band_ridge','known_relation']
        labels=['CATCH: released','CATCH: independent','CATCH: true pair*','Marginal power','Pooled ridge','Band ridge','Known relation*']
        fig,axs=plt.subplots(1,2,figsize=(10,5.3),sharey=True)
        for condition,offset,color,marker,label in [('stationary',-.13,'#0072B2','o','Same signs'),('opposing',.13,'#D55E00','s','Opposing signs')]:
            for ax,key in zip(axs,['ap','alarm_fraction']):
                values=np.array([[float(r[key]) for r in rows if r['method']==method and r['condition']==condition and r['family']=='relation_flip' and r['form'] in ['joint','score']] for method in methods])
                assert values.shape==(7,3)
                ax.errorbar(values.mean(1),np.arange(7)+offset,xerr=values.std(1,ddof=1),fmt=marker,color=color,ms=5,capsize=3,label=label)
        axs[0].set(xlabel='Average precision',title='A  Power-preserving relation flip')
        axs[1].set(xlabel='Recall at normal-calibration q95',title='B  Frozen-threshold detection')
        axs[0].axvline(.5,c='#888888',ls=':',lw=1)
        fig.text(.02,.035,'Three fresh paired seeds on the same GPU: mean +/- sample SD. CATCH uses the fixed joint score.\nAP prevalence: 50%; 2,048 test backgrounds per cell. * Privileged information. No CPU/GPU causal contrast.',fontsize=9)
    else:
        methods=['oracle_band','oracle_union','all_open','band_top1','shared_top1','shared_top2','band_dense','known_relation']
        labels=['CATCH: true band graph*','CATCH: true union graph*','CATCH: all open','Bandwise 1 neighbor','Shared 1 neighbor','Shared 2 neighbors','All-neighbor ridge','Known relation*']
        fig,axs=plt.subplots(1,2,figsize=(10,5.3),sharey=True)
        for family,offset,color,marker,label in [('flip_A',-.13,'#0072B2','o','Flip first two bands'),('flip_B',.13,'#D55E00','s','Flip last two bands')]:
            selected=[next(r for r in rows if r['method']==method and r['family']==family and r['form'] in ['target_joint','score']) for method in methods]
            for ax,key in zip(axs,['ap','alarm_fraction']):ax.scatter([float(r[key]) for r in selected],np.arange(8)+offset,c=color,marker=marker,s=25,label=label)
        axs[0].set(xlabel='Average precision',title='A  Partner-switching diagnostic')
        axs[1].set(xlabel='Recall at normal-calibration q95',title='B  Predefined target channel 0')
        axs[0].axvline(.5,c='#888888',ls=':',lw=1)
        fig.text(.02,.035,'One new paired seed; four channels; no multi-seed confirmation. CATCH retains self reconstruction.\nTarget-only joint score, 50% AP prevalence, 2,048 paired backgrounds. * Privileged information; graph budgets differ.',fontsize=9)
    axs[0].set_yticks(range(len(labels)),labels);axs[0].invert_yaxis()
    for ax in axs:
        ax.set_xlim(-.025,1.04);ax.set_xticks([0,.25,.5,.75,1]);ax.grid(axis='x',color='#eeeeee');ax.set_axisbelow(True)
    handles,labels=axs[0].get_legend_handles_labels();fig.legend(handles,labels,loc='lower center',bbox_to_anchor=(.60,.12),ncol=2,frameon=False)
    fig.subplots_adjust(left=.27,right=.98,top=.90,bottom=.25,wspace=.20)
    fig.savefig(out/f'{task}.png',dpi=180,facecolor='white')
    vector=out/f'{task}.svg'
    fig.savefig(vector,metadata={'Date':None});plt.close(fig)
    vector.write_text('\n'.join(line.rstrip() for line in vector.read_text().splitlines())+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--task',choices=['confirmation','partner'],required=True);p.add_argument('--evidence',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'svg.fonttype':'none'})
    plot(a.task,a.evidence,a.out)
