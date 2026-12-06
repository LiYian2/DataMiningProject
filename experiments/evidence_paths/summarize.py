"""Rebuild small evidence tables and figures from saved A40 results only."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch
import numpy as np
import pandas as pd

plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,
                     'savefig.dpi':180,'pdf.fonttype':42})
COLORS=['#246A9A','#E1812C','#43965B','#9B5A91','#777777']
SHAPES=['step8','step128','step512','ramp512','sine128']
ARMS=['visible-own','hidden-own','visible-fixed','hidden-fixed']


def save(fig,out,name):
    fig.savefig(out/f'{name}.png',bbox_inches='tight')
    fig.savefig(out/f'{name}.pdf',bbox_inches='tight')
    plt.close(fig)


def completed(path):
    p=path/'status.json'
    return p.exists() and json.loads(p.read_text())['status']=='COMPLETED'


def context_tables(root,tables,figures):
    p=root/'context-utility-v1'
    if not completed(p):return
    d=pd.read_csv(p/'normal_metrics.csv');d=d[d.condition.eq('aligned')]
    d.to_csv(tables/'context_normal.csv',index=False)
    c=pd.read_csv(p/'channel_metrics.csv');c=c[c.condition.eq('aligned')]
    pivot=c.pivot(index=['period','target'],columns='mode',values='normalized_mse')
    pivot['relative_mse_gain']=1-pivot.real/pivot.zero
    pivot.to_csv(tables/'context_target_gains.csv')
    periods=['validation1','validation2','calibration1','calibration2','development']
    fig,axes=plt.subplots(1,3,figsize=(13.5,3.7),layout='constrained')
    gain=pivot.relative_mse_gain.unstack(0)[periods]*100
    vmax=80
    im=axes[0].imshow(gain.to_numpy(),aspect='auto',cmap='RdBu',vmin=-vmax,vmax=vmax)
    axes[0].set_yticks(range(len(gain)),[s.removeprefix('P1_') for s in gain.index],fontsize=8)
    axes[0].set_xticks(range(5),['Val1','Val2','Cal1','Cal2','Dev'],fontsize=9)
    axes[0].set_title('Added context: per-target MSE reduction (%)')
    fig.colorbar(im,ax=axes[0],shrink=.7)
    for color,mode in zip(COLORS,['zero','real','copy','noise','stale']):
        q=d[d['mode'].eq(mode)].set_index('period').loc[periods]
        axes[1].plot(range(5),q.fpr*100,'o-',color=color,label=mode,markersize=4)
    axes[1].set_xticks(range(5),['Val1','Val2','Cal1','Cal2','Dev'])
    axes[1].set_ylabel('Normal alarm rate (%)');axes[1].set_title('Frozen calibration; all five arms')
    axes[1].legend(fontsize=8,ncol=2)
    diag=root/'context-diagnosis-v1'
    if completed(diag):
        v=pd.read_csv(diag/'score_threshold_cross.csv');v=v[v.period.eq('development')]
        v.to_csv(tables/'context_threshold_diagnosis.csv',index=False)
        matrix=v.pivot(index='score_source',columns='threshold_source',values='diagnostic_fpr').loc[['zero','real'],['zero','real']]*100
        axes[2].imshow(matrix.to_numpy(),vmin=0,cmap='Blues',aspect='auto')
        for i in range(2):
            for j in range(2):axes[2].text(j,i,f'{matrix.iloc[i,j]:.2f}%',ha='center',va='center',color='white' if matrix.iloc[i,j]>matrix.to_numpy().max()*.6 else 'black')
        axes[2].set_xticks([0,1],['Zero threshold','Real threshold'])
        axes[2].set_yticks([0,1],['Zero scores','Real scores'])
        axes[2].set_title('Dev diagnostic only: threshold cross')
    else:axes[2].axis('off')
    save(fig,figures,'context_information_and_calibration')


def reference_tables(root,tables,figures):
    frames=[];fits=[]
    for s in (2021,3021,4021):
        p=root/f'reference-{s}-v1'
        if not completed(p):continue
        d=pd.read_csv(p/'normal_scores.csv');d['seed']=s;frames.append(d)
        h=pd.read_json(p/'training.json');h['seed']=s;fits.append(h)
    if frames:pd.concat(frames).to_csv(tables/'reference_normal.csv',index=False)
    if fits:pd.concat(fits).to_csv(tables/'reference_learning_curves.csv',index=False)
    p=root/'reference-attacks-v1'
    if not completed(p):return
    d=pd.read_csv(p/'metrics.csv'); l=pd.read_csv(p/'localization_all13.csv')
    j=pd.read_csv(p/'ranking_jaccard_by_event.csv')
    d.groupby(['scoring','record'])[['ap','normal_fpr','event_macro_coverage']].agg(['mean','std']).to_csv(tables/'reference_seed_metrics.csv')
    l.to_csv(tables/'reference_seed_localization.csv',index=False)
    j.groupby(['scoring','k']).jaccard.agg(['mean','min','median']).to_csv(tables/'reference_rank_stability_all52.csv')
    fig,axes=plt.subplots(1,3,figsize=(12.5,3.6),layout='constrained')
    forms=['time','frequency','joint']
    for i,form in enumerate(forms):
        for r,marker in [(1,'o'),(2,'^')]:
            q=d[d.scoring.eq(form)&d.record.eq(r)].sort_values('seed')
            axes[0].scatter(i+(r-1.5)*.18+np.linspace(-.03,.03,len(q)),q.ap,color=COLORS[r-1],marker=marker,
                label=f'Test{r}' if i==0 else None)
        for col,field in [(1,'normal_fpr'),(2,'event_macro_coverage')]:
            q=d[d.scoring.eq(form)&d.record.eq(2)].sort_values('seed')
            axes[col].scatter(i+np.linspace(-.06,.06,len(q)),q[field]*100,color=COLORS[0])
    for ax in axes:ax.set_xticks(range(3),forms);ax.grid(axis='y',alpha=.2)
    axes[0].set_ylabel('Pointwise AP');axes[0].set_title('All three training seeds');axes[0].legend(fontsize=8)
    axes[1].set_ylabel('Label-normal FPR (%)');axes[1].set_title('Test2 false alarms')
    axes[2].set_ylabel('Mean within-event coverage (%)');axes[2].set_title('Test2, all 38 events')
    save(fig,figures,'reference_seed_tradeoffs')
    fig,axes=plt.subplots(1,2,figsize=(8.5,3.3),layout='constrained')
    for i,form in enumerate(forms):
        q=l[l.scoring.eq(form)].sort_values('seed')
        axes[0].scatter(i+np.linspace(-.06,.06,len(q)),q.joint1*100,color=COLORS[0])
        q=j[j.scoring.eq(form)&j.k.eq(1)&j.direct_eligible]
        axes[1].bar(i,q.jaccard.mean()*100,color=COLORS[i])
    for ax in axes:ax.set_xticks(range(3),forms);ax.set_ylim(0,105)
    axes[0].set_title('Detected + direct target at top1 / 13');axes[0].set_ylabel('Joint success (%)')
    axes[1].set_title('Top1 agreement on the same 13');axes[1].set_ylabel('Mean pairwise Jaccard (%)')
    fig.suptitle('Partially observed direct targets; not complete root-cause truth',fontsize=10)
    save(fig,figures,'stable_ranks_are_not_accuracy')


def operational_tables(root,tables,figures):
    a=root/'reference-attacks-v1';b=root/'ridge-attacks-v1'
    if not(completed(a) and completed(b)):return
    d=pd.concat([pd.read_csv(a/'metrics.csv'),pd.read_csv(b/'metrics.csv')],ignore_index=True)
    d['normal_alarm_seconds']=d.normal_fpr*d.normal_hours*3600
    d['normal_alarm_seconds_per_hour']=d.normal_fpr*3600
    d['mean_label_normal_alarm_segment_seconds']=d.normal_alarm_seconds/d.false_alarm_episodes.replace(0,np.nan)
    # Contiguous segments are split by label-positive rows. This is a descriptive
    # transformation of saved counts, not an online latency or work-time estimate.
    d.to_csv(tables/'reference_and_ridge_operational.csv',index=False)
    fig,axes=plt.subplots(2,3,figsize=(12,6.5),layout='constrained')
    labels=['CATCH\ntime','CATCH\nfrequency','CATCH\njoint','LOO29\nRidge']
    fields=[('ap','Pointwise AP',1),('normal_fpr','Label-normal FPR (%)',100),
            ('event_macro_coverage','Mean within-event coverage (%)',100)]
    for r in (1,2):
        for col,(field,title,factor) in enumerate(fields):
            ax=axes[r-1,col]
            for i,form in enumerate(['time','frequency','joint']):
                q=d[d.seed.notna()&d.record.eq(r)&d.scoring.eq(form)].sort_values('seed')
                ax.scatter(i+np.linspace(-.06,.06,len(q)),q[field]*factor,color=COLORS[0],s=28)
            q=d[d.model.eq('loo29-ridge')&d.record.eq(r)]
            ax.scatter([3],q[field]*factor,color=COLORS[1],marker='D',s=35)
            ax.set_xticks(range(4),labels,fontsize=9);ax.set_ylim(bottom=0)
            ax.set_title(f'Test{r}: {title}');ax.grid(axis='y',alpha=.2)
    fig.suptitle('Frozen calibration; three CATCH training seeds and one deterministic Ridge fit')
    save(fig,figures,'reference_and_ridge_observed_attacks')


def direct_target_case_review(root,tables,figures):
    a=root/'reference-attacks-v1';b=root/'ridge-attacks-v1'
    if not(completed(a) and completed(b)):return
    catch=pd.read_csv(a/'events_and_localization.csv',keep_default_na=False)
    ridge=pd.read_csv(b/'events_and_localization.csv',keep_default_na=False)
    key=['record','attack_id']
    reference=ridge.set_index(key)
    rows=[]
    for (record,attack_id,form),group in catch.groupby(key+['scoring'],sort=True):
        q=group.set_index('seed').loc[[2021,3021,4021]]
        r=reference.loc[(record,attack_id)]
        row=dict(record=record,attack_id=attack_id,scoring=form,direct_eligible=bool(r.direct_eligible),
                 truth=r.truth,catch_mean_coverage=float(q.coverage.mean()),
                 catch_all_three_detected=bool(q.hit.all()),ridge_detected=bool(r.hit),
                 ridge_top1=r.ranked_channels.split(';')[0],ridge_coverage=float(r.coverage))
        for s in (2021,3021,4021):
            row[f'catch_{s}_top1']=q.loc[s,'ranked_channels'].split(';')[0]
            row[f'catch_{s}_coverage']=float(q.loc[s,'coverage'])
            row[f'catch_{s}_detected']=bool(q.loc[s,'hit'])
        row['catch_all_three_top1_equal']=len({row[f'catch_{s}_top1'] for s in (2021,3021,4021)})==1
        rows.append(row)
    d=pd.DataFrame(rows)
    d.to_csv(tables/'all52_paired_event_review.csv',index=False)
    direct=d[d.direct_eligible].copy()
    direct.to_csv(tables/'all13_direct_target_case_review.csv',index=False)
    show=direct[direct.scoring.eq('time')].reset_index(drop=True)
    colors=['#DADDE1','#F3D5A1','#91C8B4']
    codes=np.empty((len(show),4),dtype=int);annotations=[]
    for i,row in show.iterrows():
        truth=set(row.truth.split(';'));line=[]
        for j,name in enumerate(['catch_2021','catch_3021','catch_4021','ridge']):
            top=row[f'{name}_top1'];detected=row[f'{name}_detected'] if name!='ridge' else row.ridge_detected
            coverage=row[f'{name}_coverage']
            codes[i,j]=0 if not detected else 2 if top in truth else 1
            line.append(f'{top.removeprefix("P1_")}\n{coverage*100:.1f}%')
        annotations.append(line)
    fig,ax=plt.subplots(figsize=(8,8.2),layout='constrained')
    ax.imshow(codes,cmap=ListedColormap(colors),vmin=-.5,vmax=2.5,aspect='auto')
    for i in range(len(show)):
        for j in range(4):ax.text(j,i,annotations[i][j],ha='center',va='center',fontsize=8)
    ax.set_xticks(range(4),['CATCH2021','CATCH3021','CATCH4021','LOO29 Ridge'])
    ax.set_yticks(range(len(show)),[f'{r.attack_id}  |  {r.truth.replace("P1_","")}' for r in show.itertuples()],fontsize=9)
    ax.set_ylabel('Event | observed direct target (partial truth)')
    ax.set_title('Time score: top-ranked channel and within-event coverage\nAll 13 eligible events, including detection misses',fontsize=11)
    fig.legend(handles=[Patch(facecolor=c,label=l) for c,l in zip(colors,
        ['Missed event','Detected; top1 not direct target','Detected; direct target at top1'])],
        loc='outside lower center',ncol=1,fontsize=9)
    save(fig,figures,'all13_direct_target_case_review')


def path_tables(root,tables,figures):
    normal=[];cases=[];responses=[];learning=[]
    for arm in ARMS:
        p=root/f'path-{arm}-2021-v1'
        if not completed(p):continue
        d=pd.read_csv(p/'normal_scores.csv');d['model']=arm;normal.append(d)
        cases.append(pd.read_csv(p/'cases.csv'))
        responses.append(pd.read_csv(p/'responses.csv'))
        h=pd.read_json(p/'training.json');h['arm']=arm;learning.append(h)
    if learning:pd.concat(learning).to_csv(tables/'path_learning_curves.csv',index=False)
    if len(cases)!=4:return
    ridge=root/'path-ridge-v1'
    if completed(ridge):
        cases.append(pd.read_csv(ridge/'cases.csv'))
        normal.append(pd.read_csv(ridge/'normal.csv'))
    c=pd.concat(cases);n=pd.concat(normal);r=pd.concat(responses)
    c.to_csv(tables/'path_all_cases.csv',index=False);n.to_csv(tables/'path_normal.csv',index=False)
    r.to_csv(tables/'path_response.csv',index=False)
    single=c[c.channel.notna()]
    grouped=single.groupby(['model','pattern'])[['new_coverage','interior132_new_coverage','joint_hit1']].mean()
    grouped.to_csv(tables/'path_by_shape.csv')
    models=ARMS+(['loo29-ridge'] if completed(ridge) else [])
    coverage=grouped.new_coverage.unstack().loc[models,SHAPES]*100
    fig,axes=plt.subplots(1,2,figsize=(11.8,3.9),layout='constrained',gridspec_kw={'width_ratios':[2.2,1]})
    axes[0].imshow(coverage.to_numpy(),cmap='Blues',vmin=0,vmax=100,aspect='auto')
    axes[0].set_yticks(range(len(models)),models)
    axes[0].set_xticks(range(5),['Step8','Step128','Step512','Ramp512','Sine128'])
    for i in range(len(models)):
        for j in range(5):
            v=coverage.iloc[i,j];axes[0].text(j,i,f'{v:.1f}',ha='center',va='center',color='white' if v>65 else 'black')
    axes[0].set_title('New coverage (%), all600 coordinate cases')
    fpr=n[n.period.eq('train3')].set_index('model').loc[models,'normal_fpr']*100
    axes[1].barh(range(len(models)),fpr,color=COLORS)
    axes[1].set_yticks(range(len(models)),models);axes[1].invert_yaxis();axes[1].set_xlabel('Normal alarm rate (%)')
    axes[1].set_title('Normal transfer cost');axes[1].axvline(2,color='#777777',ls='--',lw=1)
    save(fig,figures,'target_paths_coverage_and_false_alarms')
    v=coverage/100;hidden_gain=v.loc['hidden-fixed']-v.loc['hidden-own']
    gate=dict(train3_fpr=float(fpr['hidden-fixed']/100),step512_gain=float(hidden_gain['step512']),
        ramp512_gain=float(hidden_gain['ramp512']),other3_mean_gain=float(hidden_gain[['step8','step128','sine128']].mean()))
    gate['passes_numeric_gate']=bool(gate['train3_fpr']<=.02 and gate['step512_gain']>=.2 and gate['ramp512_gain']>=.2 and gate['other3_mean_gain']>=-.1)
    gate['additional_requirement']='Interpret useful advantage and15x input-window inference cost against LOO/PCA; no automatic promotion.'
    (tables/'path_gate.json').write_text(json.dumps(gate,indent=2)+'\n')


def normal_decomposition(root,tables,figures):
    p=root/'path-diagnosis-v1'
    if completed(p):
        d=pd.read_csv(p/'pooled_decomposition.csv')
        d.to_csv(tables/'path_error_decomposition.csv',index=False)
        q=d[d.period.eq('train3')].set_index('model').loc[ARMS+['loo29-ridge']]
        fig,ax=plt.subplots(figsize=(8.5,3.7),layout='constrained')
        ax.bar(range(5),q.within_window_variance,color=COLORS[0],label='Within-window residual variation')
        ax.bar(range(5),q.window_mean_square,bottom=q.within_window_variance,color=COLORS[1],label='Window-mean residual squared')
        ax.set_xticks(range(5),q.index,rotation=12);ax.set_ylabel('Mean squared residual, all15 targets')
        ax.set_title('Train3: restoring response also exposes prediction error')
        ax.legend(fontsize=9);save(fig,figures,'target_paths_normal_error')
    p=root/'dc-readout-normal-v1'
    if not completed(p):return
    d=pd.read_csv(p/'normal_scores.csv');c=pd.read_csv(p/'pooled_decomposition.csv')
    d.to_csv(tables/'dc_readout_normal.csv',index=False)
    c.to_csv(tables/'dc_readout_decomposition.csv',index=False)
    modes=['reference','loo29','catch-ac-loo-dc','catch-ac-constant-dc','loo-dc-only']
    q=d[d.period.eq('train3')].set_index('readout').loc[modes]
    fig,axes=plt.subplots(1,3,figsize=(13,3.9),layout='constrained')
    x=c.pivot(index='period',columns='readout',values='ac_mse').loc[['validation1','validation2','train3']]
    axes[0].bar(range(3),x.reference/x.loo29,color=COLORS[0]);axes[0].axhline(.9,color='#666666',ls='--')
    axes[0].set_xticks(range(3),['Val1','Val2','Train3']);axes[0].set_ylabel('CATCH / LOO within-window MSE')
    axes[0].set_title('CATCH retains useful shape prediction')
    axes[1].barh(range(5),q.normal_fpr*100,color=COLORS);axes[1].invert_yaxis()
    axes[1].set_yticks(range(5),['CATCH','LOO','CATCH AC + LOO DC','CATCH AC + constant','LOO DC only'],fontsize=8)
    axes[1].axvline(2,color='#666666',ls='--');axes[1].set_xlabel('Train3 normal alarm rate (%)')
    axes[1].set_title('Candidate fails frozen 2% gate')
    p=root/'dc-readout-diagnosis-v1'
    if completed(p):
        z=pd.read_csv(p/'score_threshold_cross.csv');z.to_csv(tables/'dc_threshold_diagnosis.csv',index=False)
        m=z[z.period.eq('train3')].pivot(index='score_source',columns='threshold_source',values='diagnostic_fpr').loc[['loo29','catch-ac-loo-dc'],['loo29','catch-ac-loo-dc']]*100
        axes[2].imshow(m.to_numpy(),cmap='Blues',vmin=0,aspect='auto')
        for i in range(2):
            for j in range(2):axes[2].text(j,i,f'{m.iloc[i,j]:.2f}%',ha='center',va='center',color='white' if m.iloc[i,j]>m.to_numpy().max()*.6 else 'black')
        axes[2].set_xticks([0,1],['LOO threshold','Hybrid threshold'],fontsize=8)
        axes[2].set_yticks([0,1],['LOO scores','Hybrid scores'],fontsize=8)
        axes[2].set_title('Post-hoc diagnosis; no threshold rescue')
    else:axes[2].axis('off')
    save(fig,figures,'dc_readout_normal_gate')


def factorial_tables(root,tables,figures):
    cells=['frequency-real','frequency-copy','shared-real','shared-copy']
    normal=[];learning=[];probes=[]
    for cell in cells:
        p=root/f'factorial-{cell}-2021-v1'
        if not completed(p):continue
        normal.append(pd.read_csv(p/'normal_scores.csv'))
        h=pd.read_json(p/'training.json');h['cell']=cell;learning.append(h)
        d=pd.read_csv(p/'partial_shift_cases.csv');d['cell']=cell;probes.append(d)
    if learning:pd.concat(learning).to_csv(tables/'factorial_learning_curves.csv',index=False)
    if len(normal)!=4:return
    pd.concat(normal).to_csv(tables/'factorial_normal.csv',index=False)
    pd.concat(probes).to_csv(tables/'factorial_partial_shift_cases.csv',index=False)
    p=root/'factorial-attacks-v1'
    if not completed(p):return
    for name in ['metrics','localization_all13','detection_contrasts','localization_contrasts_all13']:
        pd.read_csv(p/f'{name}.csv').to_csv(tables/f'factorial_{name}.csv',index=False)
    d=pd.read_csv(p/'detection_contrasts.csv')
    fields=['ap','normal_fpr','event_macro_coverage'];forms=['time','frequency','joint']
    columns=[(r,s) for r in (1,2) for s in forms]
    matrix=d.pivot(index='metric',columns=['record','scoring'],values='interaction_frequency_minus_shared').loc[fields,columns]*100
    bound=max(abs(matrix.to_numpy()).max(),.01)
    fig,ax=plt.subplots(figsize=(10.5,3.5),layout='constrained')
    im=ax.imshow(matrix.to_numpy(),aspect='auto',cmap='RdBu',vmin=-bound,vmax=bound)
    for i in range(3):
        for j in range(6):
            v=matrix.iloc[i,j];ax.text(j,i,f'{v:+.2f}',ha='center',va='center',color='white' if abs(v)>bound*.65 else 'black')
    ax.set_xticks(range(6),[f'Test{r}\n{s}' for r,s in columns]);ax.set_yticks(range(3),['AP ×100\npositive favors frequency','FPR, percentage points\nnegative favors frequency','Event coverage, percentage points\npositive favors frequency'],fontsize=9)
    ax.set_title('Context × relation interaction: (frequency real−copy) − (shared real−copy)\nOne matched training seed; all frozen scores and both observed records',fontsize=11)
    fig.colorbar(im,ax=ax,shrink=.8,label='Signed interaction; not a significance test')
    save(fig,figures,'context_relation_interaction')


def operating_point(root,tables,figures):
    p=root/'normal-operating-point-v1'
    if not completed(p):return
    d=pd.read_csv(p/'input_distributions.csv');b=pd.read_csv(p/'prediction_bias_rmse.csv')
    d.to_csv(tables/'normal_operating_points_all15.csv',index=False)
    b.to_csv(tables/'normal_prediction_bias_all15.csv',index=False)
    periods=['fit_pooled','validation1','validation2','calibration1','calibration2','train3']
    q=d[d.target.eq('P1_PCV02Z')].set_index('period').loc[periods]
    fig,axes=plt.subplots(1,2,figsize=(10,3.8),layout='constrained')
    axes[0].vlines(range(6),q.q05,q.q95,color=COLORS[0],lw=5,alpha=.6,label='5th–95th percentiles')
    axes[0].scatter(range(6),q['mean'],color=COLORS[0],s=30,label='Mean',zorder=3)
    axes[0].set_xticks(range(6),['Fit','Val1','Val2','Cal1','Cal2','Train3'],fontsize=9)
    axes[0].set_ylabel('PCV02 measured valve position (%)');axes[0].legend(fontsize=8,loc='lower left')
    axes[0].set_title('Normal operating point changes')
    for model,color,label in [('loo29',COLORS[1],'LOO29 Ridge'),('reference2021',COLORS[0],'CATCH2021')]:
        q=b[b.model.eq(model)&b.target.eq('P1_PCV02Z')].set_index('period').loc[periods[1:]]
        axes[1].plot(range(5),q.prediction_minus_observation_mean_raw,'o-',color=color,label=label)
    axes[1].axhline(0,color='#888888',lw=1);axes[1].set_xticks(range(5),['Val1','Val2','Cal1','Cal2','Train3'])
    axes[1].set_ylabel('Mean prediction − observation (percentage points)')
    axes[1].set_title('Small physical offsets dominate standardized error');axes[1].legend(fontsize=8)
    fig.suptitle('Post-hoc PCV02 diagnosis; all15 targets retained in accompanying tables',fontsize=11)
    save(fig,figures,'normal_valve_operating_point')


def inference_uncertainty(root,tables,figures):
    p=root/'inference-rng-v1'
    if not completed(p):return
    train=pd.read_csv(root/'reference-attacks-v1/metrics.csv')
    infer=pd.read_csv(p/'metrics.csv')
    infer.to_csv(tables/'inference_stream_metrics.csv',index=False)
    pd.read_csv(p/'normal_train3.csv').to_csv(tables/'inference_stream_normal.csv',index=False)
    for name in ['localization_all13','ranking_jaccard_summary','metrics_across_rng_streams']:
        pd.read_csv(p/f'{name}.csv').to_csv(tables/f'inference_{name}.csv',index=False)
    rows=[]
    for label,d in [('Training seeds',train),('Inference streams',infer)]:
        s=d.groupby(['record','scoring']).ap.agg(['mean','std','count']).reset_index()
        s['varying']=label;rows.append(s)
    comparison=pd.concat(rows)
    comparison.to_csv(tables/'training_vs_inference_AP_variability.csv',index=False)
    fig,axes=plt.subplots(1,2,figsize=(9,3.5),layout='constrained')
    forms=['time','frequency','joint']
    for r,ax in zip((1,2),axes):
        for i,label in enumerate(['Training seeds','Inference streams']):
            q=comparison[comparison.record.eq(r)&comparison.varying.eq(label)].set_index('scoring').loc[forms]
            ax.bar(np.arange(3)+(i-.5)*.32,q['std'],width=.3,color=COLORS[i],label=label)
        ax.set_xticks(range(3),forms);ax.set_title(f'Test{r}');ax.set_ylabel('AP sample standard deviation');ax.legend(fontsize=8)
    fig.suptitle('Three draws each; inference variation is conditional on checkpoint2021\nDescriptive sensitivity, not data-sampling uncertainty or a variance decomposition',fontsize=10)
    save(fig,figures,'training_vs_inference_variability')


def context_attribution(root,tables):
    p=root/'context-source-attribution-v1'
    if not completed(p):return
    d=pd.read_csv(p/'channel_metrics.csv')
    x=d.pivot(index=['period','target'],columns='mode',values='normalized_mse')
    for arm in ['pressure','heater','temperature','all3']:
        x[arm+'_relative_gain']=1-x[arm]/x.zero
    x.to_csv(tables/'context_source_gain_all15.csv')
    pd.read_csv(p/'normal_metrics.csv').to_csv(tables/'context_source_normal.csv',index=False)


def main():
    parser=argparse.ArgumentParser();parser.add_argument('bundle',type=Path);args=parser.parse_args()
    tables=args.bundle/'summary';figures=args.bundle/'figures'
    tables.mkdir(parents=True,exist_ok=True);figures.mkdir(parents=True,exist_ok=True)
    root=args.bundle/'results/evidence_paths'
    context_tables(root,tables,figures);reference_tables(root,tables,figures)
    operational_tables(root,tables,figures);direct_target_case_review(root,tables,figures)
    path_tables(root,tables,figures)
    normal_decomposition(root,tables,figures);factorial_tables(root,tables,figures)
    operating_point(root,tables,figures)
    inference_uncertainty(root,tables,figures)
    context_attribution(root,tables)
    print('Saved completed-result tables and figures to',args.bundle)


if __name__=='__main__':main()
