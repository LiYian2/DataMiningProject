"""Small, descriptive plots from completed summary tables; no model evaluation."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('package', type=Path)
    args = parser.parse_args()
    root = args.package/'results/context'
    out = args.package/'figures'
    out.mkdir(exist_ok=True)
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,
                         'axes.spines.top':False,'axes.spines.right':False,
                         'pdf.fonttype':42,'savefig.dpi':180})

    attention = pd.read_csv(root/'trained-mask-diagnosis-v2-2021/attention_mass.csv')
    attention = attention[(attention.intervention=='clean')]
    means = attention.groupby(['model','semantics']).blocked_mass_mean.mean()
    fig, ax = plt.subplots(figsize=(7.4,4.1), layout='constrained')
    modes = ['frequency','shared','independent']
    for j,semantics in enumerate(['original','strict']):
        values = [100*means.loc[(m,semantics)] for m in modes]
        bars = ax.bar(np.arange(3)+(j-.5)*.32,values,.32,
                      label={'original':'Finite sentinel','strict':'Strict exclusion'}[semantics],
                      color=['#CB7057','#317C8A'][j])
        ax.bar_label(bars,labels=[f'{v:.2f}%' for v in values],padding=4,fontsize=10)
    ax.set(xticks=range(3),xticklabels=['Frequency-specific','Shared across patches','Identity mask'],
           ylabel='Attention mass on blocked edges (%)',ylim=(0,30),
           title='A binary mask did not imply zero attention')
    ax.legend(frameon=False,loc='upper left')
    fig.supxlabel('8 fixed normal windows; mean across target queries, heads and layers',fontsize=9)
    for extension in ('png','pdf'): fig.savefig(out/f'mask_semantics.{extension}')
    plt.close(fig)

    audit = pd.read_csv(root/'localization-diagnosis-2021/all_eligible_target_diagnostics.csv')
    models=['catch-frequency','catch-shared','catch-independent','catch-dependent',
            'catch-strict-frequency','catch-strict-shared','catch-strict-independent','pca']
    names=['Finite frequency','Finite shared','Finite identity','Fully connected',
           'Strict frequency','Strict shared','Strict identity','PCA']
    matrix=audit.pivot(index='model',columns='attack_id',values='true_target_rank').loc[models]
    fig, axes = plt.subplots(2,1,figsize=(11.4,7.0),height_ratios=[3,1.2],layout='constrained')
    ax=axes[0]
    im=ax.imshow(matrix.to_numpy(),vmin=1,vmax=15,cmap='YlOrBr',aspect='auto')
    ax.set(xticks=range(len(matrix.columns)),xticklabels=matrix.columns,
           yticks=range(len(names)),yticklabels=names,
           title='Real attacks: rank of the documented measured target (1 is best)')
    for i in range(len(matrix)):
        for j in range(len(matrix.columns)):
            rank=int(matrix.iloc[i,j])
            ax.text(j,i,str(rank),ha='center',va='center',color='white' if rank>=11 else '#172D3A',fontsize=10)
    fig.colorbar(im,ax=ax,pad=.015,shrink=.85,ticks=[1,3,5,10,15],label='Target rank')
    focus=audit[audit.model=='catch-strict-frequency'].set_index('attack_id').loc[matrix.columns]
    ax=axes[1]
    x=np.arange(len(focus))
    ax.bar(x-.17,100*focus.true_target_energy_share,.34,color='#317C8A',label='Documented target')
    fraction=focus.top1_mse / (focus.true_target_mse/focus.true_target_energy_share)
    ax.bar(x+.17,100*fraction,.34,color='#CB7057',label='Top-ranked channel')
    ax.set(xticks=x,xticklabels=matrix.columns,ylabel='Event residual energy (%)',ylim=(0,105),
           title='Strict frequency mask: the largest residual often belongs elsewhere')
    ax.legend(frameon=False,loc='upper right',ncol=2,fontsize=9)
    fig.supxlabel('13 partially covered events / 52 total; time score, one seed, 249 training updates; exploratory',fontsize=9)
    for extension in ('png','pdf'): fig.savefig(out/f'real_target_localization.{extension}')
    plt.close(fig)

    for attack in ['A102','A202']:
        frame=pd.read_csv(root/f'localization-diagnosis-2021/catch-strict-frequency_{attack}_trace.csv')
        row=focus.loc[attack]
        target=row.target; other=row.top1
        t=np.arange(len(frame)); positive=frame.label.to_numpy().astype(bool)
        fig,axs=plt.subplots(3,1,figsize=(9.4,5.2),sharex=True,layout='constrained')
        for ax,column,color in [(axs[0],target,'#317C8A'),(axs[1],other,'#CB7057')]:
            ax.plot(t,frame[column],color=color,lw=1.25)
            ax.set_ylabel(column.replace('P1_','')+'\n(raw units)')
        axs[2].plot(t,frame.score,color='#374B5C',lw=1.0,label='CATCH time score')
        axs[2].axhline(frame.threshold.iloc[0],color='#A75050',ls='--',label='Frozen threshold')
        axs[2].set(ylabel='Score',xlabel='Seconds from start of displayed segment')
        axs[2].legend(frameon=False,fontsize=9,loc='upper right')
        for ax in axs:
            start=np.flatnonzero(positive)[0]; end=np.flatnonzero(positive)[-1]+1
            ax.axvspan(start,end,color='#C19D42',alpha=.16,lw=0)
        axs[0].set_title(f'{attack}: documented target {target}; top residual {other}')
        fig.supxlabel('Shading: labeled attack; first eligible event per record, selected chronologically',fontsize=9)
        for extension in ('png','pdf'): fig.savefig(out/f'localization_case_{attack}.{extension}')
        plt.close(fig)

    metrics=pd.read_csv(root/'scoring-ablation-v2-2021/metrics.csv')
    fig,axes=plt.subplots(2,3,figsize=(12.2,6.1),layout='constrained')
    forms=['time','frequency','joint']
    colors=['#75828C','#317C8A','#CB7057']
    for i,record in enumerate((1,2)):
        for j,(field,title,multiplier) in enumerate([
            ('ap','Average precision',1),('normal_fpr','Normal false-positive rate (%)',100),
            ('events_hit','Events hit',1)]):
            ax=axes[i,j]
            for k,form in enumerate(forms):
                selected=metrics[(metrics.record==record)&(metrics.scoring==form)].set_index('model')
                values=[selected.loc[m,field]*multiplier for m in ['catch-strict-frequency','pca']]
                bars=ax.bar(np.arange(2)+(k-1)*.23,values,.23,color=colors[k],label=form.title())
                fmt=(lambda v:f'{v:.3f}') if field=='ap' else ((lambda v:f'{v:.2f}') if field=='normal_fpr' else (lambda v:f'{v:.0f}'))
                ax.bar_label(bars,labels=[fmt(v) for v in values],fontsize=8,padding=3)
            ax.set(xticks=[0,1],xticklabels=['Strict frequency\nCATCH','PCA'],
                   title=f'Test {record} · {title}')
            if field=='ap': ax.set_ylim(0,.59)
            elif field=='normal_fpr': ax.set_ylim(0,5.2)
            else:
                total=14 if record==1 else 38
                ax.set_ylim(0,total*1.16);ax.set_ylabel(f'Out of {total} events')
                ax.axhline(total,color='#CED3D6',ls=':',lw=1)
    handles,labels=axes[0,0].get_legend_handles_labels()
    fig.legend(handles,labels,loc='outside upper center',ncol=3,frameon=False)
    fig.supxlabel('Frozen models and normal q99 thresholds; joint = time + 0.05 frequency; exploratory, no weight search',fontsize=9)
    for extension in ('png','pdf'): fig.savefig(out/f'scoring_tradeoffs.{extension}')
    plt.close(fig)


if __name__=='__main__':
    main()
