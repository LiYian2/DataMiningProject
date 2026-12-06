"""Read-only scientific figures from the two archived evidence directories."""
import argparse
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from support import read_table

COLORS=['#0072B2','#D55E00','#009E73','#CC79A7','#E69F00','#444444']
STYLES=['-','--',':','-.',(0,(5,2,1,2)),(0,(2,2))]


def save(fig,out,name):
    fig.savefig(out/f'{name}.png',dpi=180,facecolor='white')
    fig.savefig(out/f'{name}.pdf',metadata={'CreationDate':None,'ModDate':None});plt.close(fig)


def neural(evidence,out):
    metrics=read_table(evidence/'metrics.csv')
    primary={(r['condition'],r['method']):r for r in metrics if r['family']=='relation_flip' and r['form'] in ['joint','score']}
    methods=['released','frequency','shared','independent','all_open','oracle_mask','channel_power','pooled_ridge','band_ridge','known_relation']
    labels=['CATCH: released','CATCH: per-patch mask','CATCH: shared mask','CATCH: independent','CATCH: all open','CATCH: true pair*','Marginal power','Pooled ridge','Band ridge','Known relation*']
    fig,axs=plt.subplots(1,2,figsize=(8.8,5.6),sharey=True)
    for condition,offset,color,marker,label in [('stationary',-.13,COLORS[0],'o','Same signs'),('opposing',.13,COLORS[1],'s','Opposing signs')]:
        matched=[primary[(condition,m)] for m in methods]
        for ax,key in zip(axs,['ap','alarm_fraction']):ax.scatter([float(r[key]) for r in matched],np.arange(len(methods))+offset,c=color,marker=marker,s=22,label=label)
    axs[0].set_yticks(range(len(methods)),labels);axs[0].invert_yaxis()
    axs[0].set(xlabel='Average precision (AP)',title='A  Relation-flip separation')
    axs[1].set(xlabel='Recall at normal-calibration q95',title='B  Frozen-threshold detection')
    axs[0].axvline(.5,c='#999999',ls=':',lw=1)
    for ax in axs:
        ax.set_xlim(-.025,1.04);ax.set_xticks([0,.25,.5,.75,1]);ax.grid(axis='x',color='#eeeeee');ax.set_axisbelow(True);ax.axhline(5.5,c='#cccccc',lw=.8)
    handles,labels=axs[0].get_legend_handles_labels();fig.legend(handles,labels,ncol=2,loc='lower center',bbox_to_anchor=(.6,.10),frameon=False)
    fig.text(.02,.025,'One paired CPU seed; no error bars or multi-seed confirmation. CATCH uses the primary joint residual score.\n'
             'AP uses 50% anomaly prevalence. Each cell: 2,048 paired test records. * Privileged true relations.',fontsize=9)
    fig.subplots_adjust(left=.24,right=.98,top=.91,bottom=.23,wspace=.22);save(fig,out,'neural_results')
    training=read_table(evidence/'training.csv');fig,axs=plt.subplots(1,2,figsize=(8.5,4.0),sharey=True)
    arms=['released','frequency','shared','independent','all_open','oracle_mask']
    for ax,condition in zip(axs,['stationary','opposing']):
        for i,arm in enumerate(arms):
            row=next(r for r in training if r['condition']==condition and r['arm']==arm)
            history=read_table(evidence/f"fit-{row['replicate']}-{condition}-{arm}/history.csv")
            ax.plot([int(h['epoch']) for h in history],[float(h['validation_mse']) for h in history],color=COLORS[i],ls=STYLES[i],lw=1.2,label=arm)
            ax.scatter(int(row['selected_epoch']),float(row['validation_mse']),color=COLORS[i],marker='o',s=12)
        ax.set(xlabel='Epoch (16 updates each)',title=condition.title(),yscale='log');ax.grid(axis='y',color='#eeeeee');ax.set_axisbelow(True)
    axs[0].set_ylabel('Normal validation MSE (log scale)')
    handles,labels=axs[0].get_legend_handles_labels();fig.legend(handles,labels,ncol=3,loc='lower center',bbox_to_anchor=(.55,.08),frameon=False,fontsize=9)
    fig.text(.02,.02,'Dots mark selected normal-validation checkpoints; test anomalies do not select epochs or stopping times.',fontsize=9)
    fig.subplots_adjust(left=.10,right=.98,top=.88,bottom=.30,wspace=.15);save(fig,out,'neural_validation')


def partner(evidence,out):
    rows=read_table(evidence/'metrics.csv');reps=sorted({r['replicate'] for r in rows})
    methods=['target_power','pooled_ridge','shared_top1','band_top1','shared_top2','band_dense','known_relation']
    labels=['Target power','Pooled regression','Shared 1 neighbor','Bandwise 1 neighbor','Shared 2 neighbors','All neighbors','Known relation*']
    index={(r['replicate'],r['condition'],r['extra_nuisance'],r['method'],r['family']):r for r in rows}
    fig,axs=plt.subplots(1,2,figsize=(8.8,5.2),sharey=True)
    for ax,extra in zip(axs,['0','16']):
        for condition,offset,color,marker,label in [('fixed',-.13,COLORS[0],'o','Fixed partner'),('switching',.13,COLORS[1],'s','Switching partner')]:
            values=np.array([[min(float(index[(rep,condition,extra,m,f)]['ap']) for f in ['flip_A','flip_B']) for rep in reps] for m in methods])
            ax.errorbar(values.mean(1),np.arange(len(methods))+offset,xerr=values.std(1,ddof=1),fmt=marker,color=color,ms=4,capsize=3,lw=1,label=label)
        ax.set(title=f'{extra} extra nuisance channels',xlabel='Lower AP across the two fixed anomaly families',xlim=(-.025,1.04),xticks=[0,.25,.5,.75,1])
        ax.axvline(.5,c='#999999',ls=':',lw=1);ax.grid(axis='x',color='#eeeeee');ax.set_axisbelow(True)
    axs[0].set_yticks(range(len(methods)),labels);axs[0].invert_yaxis()
    handles,labels=axs[0].get_legend_handles_labels();fig.legend(handles,labels,ncol=2,loc='lower center',bbox_to_anchor=(.6,.12),frameon=False)
    fig.text(.02,.025,'Fresh synthetic confirmation: mean ± sample SD across 3 paired draws/fits, using each replicate’s lower family AP.\n'
             'Shared 2 permits a larger fixed graph; all-neighbor results are retained. * Privileged control. This is not CATCH.',fontsize=9)
    fig.subplots_adjust(left=.24,right=.98,top=.89,bottom=.27,wspace=.20);save(fig,out,'partner_results')


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--task',choices=['neural','partner'],required=True);parser.add_argument('--evidence',type=Path,required=True);parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args();args.out.mkdir(parents=True,exist_ok=True)
    plt.rcParams.update({'font.size':10,'axes.titlesize':11,'axes.labelsize':10,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42})
    (neural if args.task=='neural' else partner)(args.evidence,args.out)
