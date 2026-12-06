"""Rebuild compact evidence tables and exportable figures from saved small results.

Usage: python source/observability/summarize.py .
No model inference or dataset access; safe to run on the local evidence bundle.
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

PATTERNS = ['step8', 'step128', 'step512', 'ramp512', 'sine128']
LABELS = ['Step 8', 'Step 128', 'Step 512', 'Ramp 512', 'Sine 128']


def save(fig, folder, name):
    for suffix in ('png', 'pdf'):
        fig.savefig(folder/f'{name}.{suffix}', dpi=180, bbox_inches='tight')
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(); parser.add_argument('bundle', type=Path)
    args = parser.parse_args()
    root = args.bundle/'results/observability'
    summary = args.bundle/'summary'; summary.mkdir(exist_ok=True)
    figures = args.bundle/'figures'; figures.mkdir(exist_ok=True)
    normal, cases, response = [], [], []
    for ds in ('hai','swat'):
        base = root/f'{ds}-cpu-v1'
        n = pd.read_csv(base/'normal.csv'); c = pd.read_csv(base/'cases.csv')
        r = pd.read_csv(base/'linear_response.csv')
        meta = c.drop_duplicates('case_id')[['case_id','pattern','channel','direction']]
        r = r.merge(meta,on='case_id'); r['kind']='linear identity'
        if ds=='hai':
            p = root/'hai-neural-v1'
            n = pd.concat([n,pd.read_csv(p/'normal.csv')],ignore_index=True)
            neural = pd.read_csv(p/'cases.csv')
            c = pd.concat([c,neural],ignore_index=True)
            nr = pd.read_csv(p/'actual_response.csv').merge(meta,on='case_id')
            nr['kind']='actual forward'
            r = pd.concat([r,nr],ignore_index=True)
        extra = root/'scale-audit-v1'/ds
        if extra.exists() and (extra/'manifest.json').exists():
            nn=pd.read_csv(extra/'normal.csv');cc=pd.read_csv(extra/'cases.csv')
            n=pd.concat([n,nn[nn.model.str.contains('-rms-')]],ignore_index=True)
            c=pd.concat([c,cc[cc.model.str.contains('-rms-')]],ignore_index=True)
        for table in (n,c,r):table['dataset']=ds
        normal.append(n);cases.append(c);response.append(r)
    n=pd.concat(normal,ignore_index=True);c=pd.concat(cases,ignore_index=True);r=pd.concat(response,ignore_index=True)
    n.to_csv(summary/'normal_all.csv',index=False)
    c.to_csv(summary/'cases_all.csv',index=False)
    r.to_csv(summary/'responses_all.csv',index=False)
    single=c[c.channel.notna()]
    metrics=['coverage','preexisting_coverage','new_coverage','onset5_new_coverage',
             'interior132_new_coverage','post132_new_coverage','hit','target_hit1','target_hit3','joint_hit1']
    table=single.groupby(['dataset','model','pattern'])[metrics].mean().reset_index()
    counts=single.groupby(['dataset','model','pattern']).size().rename('cases').reset_index()
    table=table.merge(counts,on=['dataset','model','pattern'])
    table.to_csv(summary/'single_target_summary.csv',index=False)
    c[c.channel.isna()].groupby(['dataset','model','direction','pattern'])[metrics[:6]].mean().reset_index().to_csv(summary/'coordinated_summary.csv',index=False)
    single.groupby(['dataset','model','target','pattern'])[metrics].mean().reset_index().to_csv(summary/'by_target.csv',index=False)
    r.groupby(['dataset','model','direction','pattern'])[['event_response_energy_ratio','interior132_response_energy_ratio']].median().reset_index().to_csv(summary/'response_summary.csv',index=False)
    parents={'ar32':'ar1','ar128':'ar1','loo':'pca-q','pca-qt':'pca-q','temporal-multi':'ar1',
             'q-ar128':'pca-q','evidence-max':'pca-q'}
    for m in ('pca-q','loo'):
        for agg in ('mean','max'):parents[f'{m}-rms-{agg}']=m
    gates=[]
    for ds in ('hai','swat'):
        scores=table.query('dataset==@ds').pivot(index='model',columns='pattern',values='new_coverage')
        fpr=n.query("dataset==@ds and period=='development'").set_index('model').normal_fpr
        for child,parent in parents.items():
            if child not in scores.index:continue
            delta=scores.loc[child,PATTERNS]-scores.loc[parent,PATTERNS]
            best=delta.idxmax();others=delta.drop(best).mean()
            gates.append(dict(dataset=ds,candidate=child,parent=parent,normal_fpr=fpr[child],
                              largest_gain_pattern=best,largest_gain=float(delta.max()),
                              mean_other_shape_difference=float(others),
                              passes=bool(fpr[child]<=.02 and delta.max()>=.1 and others>=-.1)))
    g=pd.DataFrame(gates);g.to_csv(summary/'triage.csv',index=False)
    g.groupby('candidate').passes.all().rename('passes_both_datasets').to_csv(summary/'triage_both.csv')
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False})
    selected=['catch-time','self-time','persistence','ar1','ar32','ar128','pca-q','pca-t2','loo','evidence-max']
    fig,axes=plt.subplots(1,2,figsize=(12,6.6),layout='constrained')
    for ds,ax in zip(('hai','swat'),axes):
        t=table.query('dataset==@ds').pivot(index='model',columns='pattern',values='new_coverage')
        names=[m for m in selected if m in t.index]
        values=t.loc[names,PATTERNS].to_numpy()*100
        im=ax.imshow(values,vmin=0,vmax=100,cmap='Blues',aspect='auto')
        ax.set_xticks(range(5),LABELS,rotation=25,ha='right');ax.set_yticks(range(len(names)),names)
        ax.set_title(ds.upper()+' | new alarm coverage (%)',fontweight='bold')
        for i in range(len(names)):
            for j in range(5):ax.text(j,i,f'{values[i,j]:.1f}',ha='center',va='center',color='white' if values[i,j]>58 else '#172439',fontsize=9)
    fig.colorbar(im,ax=axes,shrink=.7,label='Coverage (%)')
    fig.suptitle('Same input energy, different anomaly shapes\nFour fixed normal windows; synthetic probes, not real attack accuracy',fontsize=13)
    save(fig,figures,'response_atlas')
    fig,axes=plt.subplots(3,2,figsize=(11,8.4),layout='constrained')
    for col,ds in enumerate(('hai','swat')):
        models=['ar1','ar32','ar128'];xx=np.arange(3)
        response=r.query("dataset==@ds and channel==channel and pattern=='step128'").groupby('model').event_response_energy_ratio.median().loc[models]
        coverage=table.query("dataset==@ds and pattern=='step128'").set_index('model').new_coverage.loc[models]
        nd=n.query("dataset==@ds and period=='development'").set_index('model').loc[models]
        axes[0,col].plot(xx,response*100,'o-',color='#256c92');axes[0,col].set_ylim(0,110)
        axes[0,col].set_ylabel('Median residual response gain (%)');axes[0,col].set_title(ds.upper(),fontweight='bold')
        axes[1,col].plot(xx,nd.mean_score,'o-',label='Normal MSE',color='#256c92')
        axes[1,col].plot(xx,nd.threshold,'s--',label='Calibration threshold',color='#ce773a')
        axes[1,col].set_yscale('log');axes[1,col].set_ylabel('Mean squared error / threshold');axes[1,col].legend(fontsize=9)
        axes[2,col].plot(xx,coverage*100,'o-',color='#2f8f68');axes[2,col].set_ylabel('New step128 coverage (%)');axes[2,col].set_ylim(-1,28)
        for ax in axes[:,col]:ax.set_xticks(xx,['h=1','h=32','h=128']);ax.grid(axis='y',alpha=.18)
    fig.suptitle('More response can still mean less detection\nSame five inputs and parameter count; different forecast gaps',fontsize=13)
    save(fig,figures,'response_vs_threshold')
    if any('-rms-' in m for m in table.model):
        fig,axes=plt.subplots(1,2,figsize=(12,5.2),layout='constrained')
        names=['pca-q','pca-q-rms-mean','pca-q-rms-max','loo','loo-rms-mean','loo-rms-max']
        for ds,ax in zip(('hai','swat'),axes):
            t=table.query('dataset==@ds').pivot(index='model',columns='pattern',values='new_coverage')
            values=t.loc[names,PATTERNS].to_numpy()*100
            fpr=n.query("dataset==@ds and period=='development'").set_index('model').normal_fpr
            ax.imshow(values,vmin=0,vmax=100,cmap='Blues',aspect='auto')
            ax.set_xticks(range(5),LABELS,rotation=25,ha='right')
            ax.set_yticks(range(6),[f'{m}  [FPR {fpr[m]*100:.2f}%]' for m in names])
            ax.set_title(ds.upper(),fontweight='bold')
            for i in range(6):
                for j in range(5):ax.text(j,i,f'{values[i,j]:.1f}',ha='center',va='center',color='white' if values[i,j]>58 else '#172439',fontsize=9)
        fig.suptitle('Same models, changed residual scale and aggregation\nNew alarm coverage (%); FPR from the complete normal development interval',fontsize=12)
        save(fig,figures,'scale_controls')
    attack=root/'attack-check-v1'
    if (attack/'metrics.csv').exists():
        metrics=pd.read_csv(attack/'metrics.csv')
        metrics.to_csv(summary/'exploratory_attack_metrics.csv',index=False)
        fig,axes=plt.subplots(2,3,figsize=(12,6.5),layout='constrained')
        models=['pca-q','pca-q-rms-mean','pca-q-rms-max','iforest','catch-time']
        labels={'pca-q':'Q','pca-q-rms-mean':'RMS mean','pca-q-rms-max':'RMS max','iforest':'IF','catch-time':'CATCH'}
        colors=['#73808a','#e4ae66','#2c8e83','#9d718f','#4b79a5']
        for col,(ds,record,title) in enumerate([('hai',1,'HAI test1'),('hai',2,'HAI test2'),('swat',1,'SWaT (new fit profile)')]):
            values=metrics.query('dataset==@ds and record==@record').set_index('model')
            names=[m for m in models if m in values.index];xx=np.arange(len(names))
            axes[0,col].bar(xx,values.loc[names,'ap'],color=colors[:len(names)])
            axes[0,col].set_title(title,fontweight='bold');axes[0,col].set_ylim(0,1);axes[0,col].set_ylabel('Average precision')
            axes[1,col].bar(xx,values.loc[names,'normal_fpr']*100,color=colors[:len(names)])
            axes[1,col].set_ylim(0,100 if ds=='swat' else 3.5);axes[1,col].set_ylabel('Normal point FPR (%)')
            for row,metric in [(0,'ap'),(1,'normal_fpr')]:
                for j,m in enumerate(names):
                    v=values.loc[m,metric]*(100 if row else 1)
                    axes[row,col].text(j,v+(1.2 if row and ds=='swat' else .045 if row else .02),f'{v:.2f}',ha='center',fontsize=8)
                axes[row,col].set_xticks(xx,[labels[m] for m in names],rotation=30,ha='right')
                axes[row,col].grid(axis='y',alpha=.16)
        fig.suptitle('Synthetic improvement does not ensure real-attack transfer\nPreviously observed attacks; frozen models, scores and normal calibration',fontsize=13)
        save(fig,figures,'real_attack_transfer')
    info=root/'full-context-information-v1'
    if (info/'all_channel_summary.csv').exists():
        it=pd.read_csv(info/'all_channel_summary.csv')
        rows=[]
        for mode,group in it.groupby('mode',sort=False):
            const=int(group.fit_constant.sum());high=int(group.predictable_all_periods_99.sum())
            mid=int(group.predictable_all_periods_90.sum())-high
            rows.append(dict(mode=mode,constant=const,r2_ge_99=high,r2_90_to_99=mid,other=225-const-high-mid))
        counts=pd.DataFrame(rows).set_index('mode').loc[['selected29','full86','full86_lag014']]
        counts.to_csv(summary/'full_context_counts.csv')
        fig,ax=plt.subplots(figsize=(10,3.5),layout='constrained')
        left=np.zeros(3);yy=np.arange(3)
        for field,color,label in [('constant','#c9ced2','Constant in fit'),('r2_ge_99','#317797','R2 >= .99 in all 5 periods'),
                                  ('r2_90_to_99','#80b5a4','.90 <= minimum R2 < .99'),('other','#dca05d','Other varying channels')]:
            v=counts[field].to_numpy();ax.barh(yy,v,left=left,color=color,label=label)
            for i,value in enumerate(v):
                if value:ax.text(left[i]+value/2,i,str(value),ha='center',va='center',fontsize=9)
            left+=v
        ax.set_yticks(yy,['Selected 29, current','Full 86, current','Full 86, lags 0/1/4']);ax.invert_yaxis()
        ax.set_xlim(0,225);ax.set_xlabel('Number of End variables (225 total)')
        ax.set_title('Broader context audit: predictable redundancy and remaining variation\nUnexplained variation is not proof of useful independent information',fontsize=12)
        ax.legend(loc='upper center',bbox_to_anchor=(.5,-.2),ncols=2,fontsize=9)
        save(fig,figures,'full_context_information')
    print(json.dumps(dict(unique_model_cases=len(c),normal_rows=len(n),figures=len(list(figures.glob('*.png'))),
                          both_dataset_passes=g.groupby('candidate').passes.all().to_dict()),indent=2))


if __name__=='__main__':main()
