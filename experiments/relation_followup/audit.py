"""Replay both tasks without neural retraining; independent AP/count arithmetic."""
import argparse
import hashlib
import json
import platform
import time
from pathlib import Path
import numpy as np
from support import CONFIG, A2, sha, array_sha, write, read_table, verify_source, a2_baselines


def independent_ap(clean, altered):
    values=np.r_[clean,altered];labels=np.r_[np.zeros(len(clean)),np.ones(len(altered))]
    order=np.argsort(-values,kind='stable');values,labels=values[order],labels[order]
    ends=np.r_[np.flatnonzero(np.diff(values)),len(values)-1];tp=labels.cumsum()[ends]
    return float(np.sum(np.diff(np.r_[0,tp])*tp/(ends+1))/len(altered))


def close(actual,expected):np.testing.assert_allclose(actual,expected,atol=1e-12,rtol=1e-12)


def check_row(row,clean,altered,threshold):
    before,after=clean>threshold,altered>threshold;n=len(clean)
    assert int(row['examples'])==n and float(row['threshold'])==threshold
    assert int(row['alarm_count'])==int(after.sum())
    assert int(row['clean_false_positives'])==int(before.sum())
    assert int(row['newly_alarming_count'])==int((after&~before).sum())
    close(float(row['alarm_fraction']),after.mean());close(float(row['clean_fpr']),before.mean())
    close(float(row['newly_alarming_fraction']),(after&~before).mean());close(float(row['paired_score_change']),(altered-clean).mean())
    if row['anomalous']=='True':close(float(row['ap']),independent_ap(clean,altered))
    else:assert row['ap']==''
    p=after.mean();z=1.959963984540054;den=1+z*z/n
    center=(p+z*z/(2*n))/den;half=z*np.sqrt(p*(1-p)/n+z*z/(4*n*n))/den
    close(float(row['alarm_wilson95_lower']),max(0,center-half));close(float(row['alarm_wilson95_upper']),min(1,center+half))


def check_summary(rows,summaries,keys):
    for summary in summaries:
        matched=[r for r in rows if all(r[k]==summary[k] for k in keys)]
        assert len(matched)==int(summary['replicates'])
        for metric in ['ap','alarm_fraction','clean_fpr','newly_alarming_fraction']:
            values=[float(r[metric]) for r in matched if r[metric]!='']
            if values:close(float(summary[metric+'_mean']),np.mean(values))
            else:assert summary[metric+'_mean']==''
            if len(values)>1:close(float(summary[metric+'_sd']),np.std(values,ddof=1))
            else:assert summary[metric+'_sd']==''


def audit_neural(run,rows,limits,hashes):
    import torch
    from neural import N,build,predict,state_hash
    from run_neural import data
    torch.set_num_threads(CONFIG['threads']);torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True)
    training=read_table(run/'training.csv');counts=dict(data_arrays=0,score_arrays=0,thresholds=0,parameter_arrays=0,metric_rows=0,checkpoint_replays=0)
    for r in training:
        rep=int(r['replicate']);folder=run/f"fit-{rep}-{r['condition']}-{r['arm']}"
        assert sha(folder/'checkpoint.pt')==r['checkpoint_sha256']
        model=build(r['arm'],rep);assert state_hash(model)==r['initial_state_sha256']
        history=read_table(folder/'history.csv');assert len(history)==int(r['epochs'])
        assert min(history,key=lambda h:float(h['validation_mse']))['epoch']==r['selected_epoch']
        order=hashlib.sha256()
        for epoch in range(1,len(history)+1):order.update(np.random.default_rng(rep+epoch).permutation(N['split_sizes']['fit']).tobytes())
        assert order.hexdigest()==r['order_prefix_sha256']
        if r['stop_reason']=='validation_plateau':
            assert int(history[-1]['epoch'])>=N['min_epochs'] and int(history[-1]['stale_epochs'])>=N['plateau_patience']
        model.load_state_dict(torch.load(folder/'checkpoint.pt',weights_only=True))
        _,score=predict(model,data(rep,'validation',r['condition']),rep+500000)
        assert float(score['time'].mean())==float(r['validation_mse'])
        counts['checkpoint_replays']+=1
    Baselines=a2_baselines()
    for rep in N['replicates']:
        for condition in N['conditions']:
            cell=f'{rep}-{condition}';normal={role:data(rep,role,condition) for role in ['fit','validation','calibration']}
            for role,x in normal.items():assert array_sha(x)==hashes[f'{rep}/{condition}/{role}'];counts['data_arrays']+=1
            baseline=Baselines(normal['fit'].astype(float),condition);stored=Baselines.load(run/f'baseline-{cell}.npz',condition)
            for key,value in baseline.state.items():np.testing.assert_array_equal(value,stored.state[key]);counts['parameter_arrays']+=1
            clean=data(rep,'test',condition);cases={f:A2.alter(clean.astype(float),f).astype(np.float32) for f in A2.CONFIG['families']}
            for family,x in cases.items():assert array_sha(x)==hashes[f'{rep}/{condition}/{family}'];counts['data_arrays']+=1
            raw=np.load(run/f'scores-{cell}.npz');forms={}
            for family,x in {'calibration':normal['calibration'],**cases}.items():
                for method,value in baseline.score(x.astype(float)).items():forms[(family,method,'score')]=value
            for row in [r for r in training if int(r['replicate'])==rep and r['condition']==condition]:
                arm=row['arm'];model=build(arm,rep);model.load_state_dict(torch.load(run/f'fit-{rep}-{condition}-{arm}/checkpoint.pt',weights_only=True))
                for family,x in {'calibration':normal['calibration'],**cases}.items():
                    _,values=predict(model,x,rep+500000)
                    for form,value in values.items():forms[(family,arm,form)]=value
            for (family,method,form),value in forms.items():
                np.testing.assert_array_equal(value,raw[f'{family}/{method}/{form}']);counts['score_arrays']+=1
                if family=='calibration':
                    assert float(np.quantile(value,.95,method='linear'))==limits[cell][method][form];counts['thresholds']+=1
                else:
                    row=next(r for r in rows if int(r['replicate'])==rep and r['condition']==condition and r['method']==method and r['form']==form and r['family']==family)
                    check_row(row,forms[('clean',method,form)],value,limits[cell][method][form]);counts['metric_rows']+=1
    return counts


def audit_partner(run,manifest,rows,limits,hashes):
    from partner_data import P,split,alter
    from partner_models import Models
    from run_partner import acceptance
    selections=read_table(run/'selections.csv');numeric_selections=[]
    counts=dict(data_arrays=0,score_arrays=0,thresholds=0,parameter_arrays=0,metric_rows=0,baseline_refits=0)
    for rep in P['replicates'][manifest['phase']]:
        for condition in P['conditions']:
            for extra in P['extra_nuisance']:
                cell=f'{rep}-{condition}-{extra}';normal={role:split(rep,role,condition,extra) for role in ['fit','calibration']}
                for role,x in normal.items():assert array_sha(x)==hashes[f'{cell}/{role}'];counts['data_arrays']+=1
                model=Models(normal['fit'],condition);stored=Models.load(run/f'model-{cell}.npz',condition,4+extra);counts['baseline_refits']+=1
                for key,value in model.state.items():np.testing.assert_array_equal(value,stored.state[key]);counts['parameter_arrays']+=1
                for item in model.selection_rows():
                    row=next(r for r in selections if int(r['replicate'])==rep and r['condition']==condition and int(r['extra_nuisance'])==extra and r['method']==item['method'] and int(r['part'])==item['part'])
                    for key,value in item.items():
                        if isinstance(value,float):close(float(row[key]),value)
                        else:assert str(value)==row[key]
                    numeric_selections.append(dict(replicate=rep,condition=condition,extra_nuisance=extra,**item))
                raw=np.load(run/f'scores-{cell}.npz');clean=split(rep,'test',condition,extra)
                for family,x in [('calibration',normal['calibration'])]+[(f,alter(clean,f,condition)) for f in P['families']]:
                    if family!='calibration':assert array_sha(x)==hashes[f'{cell}/{family}'];counts['data_arrays']+=1
                    for method,value in model.score(x).items():
                        np.testing.assert_array_equal(value,raw[f'{family}/{method}']);counts['score_arrays']+=1
                        if family=='calibration':
                            assert float(np.quantile(value,.95,method='linear'))==limits[cell][method];counts['thresholds']+=1
                        else:
                            row=next(r for r in rows if int(r['replicate'])==rep and r['condition']==condition and int(r['extra_nuisance'])==extra and r['method']==method and r['family']==family)
                            check_row(row,raw[f'clean/{method}'],value,limits[cell][method]);counts['metric_rows']+=1
    numeric=[]
    for r in rows:
        numeric.append({**r,'replicate':int(r['replicate']),'extra_nuisance':int(r['extra_nuisance']),**{k:float(r[k]) if r[k] else None for k in ['ap','alarm_fraction','newly_alarming_fraction']}})
    gates,contrasts=acceptance(numeric,numeric_selections,P['replicates'][manifest['phase']])
    assert gates==json.loads((run/'gates.json').read_text())
    for first,second in zip(contrasts,read_table(run/'contrasts.csv')):
        for k,value in first.items():
            if isinstance(value,(int,float)):close(value,float(second[k]))
            else:assert value==second[k]
    counts['scientific_gate_pass']=gates['all_pass'];counts['scientific_conditions']=gates['total']
    return counts


def audit(task,run,out):
    tick=time.perf_counter();out.mkdir(parents=True,exist_ok=False)
    manifest=json.loads((run/'manifest.json').read_text());assert manifest['status']=='COMPLETED' and manifest['task']==task
    assert verify_source(task)==manifest['source_freeze_sha256']
    for name,digest in manifest['output_sha256'].items():assert sha(run/name)==digest
    rows=read_table(run/'metrics.csv');summaries=read_table(run/'summary.csv');limits=json.loads((run/'limits.json').read_text());hashes=json.loads((run/'data_sha256.json').read_text())
    counts=audit_neural(run,rows,limits,hashes) if task=='neural' else audit_partner(run,manifest,rows,limits,hashes)
    keys=['condition','method','form','family'] if task=='neural' else ['condition','extra_nuisance','method','family']
    check_summary(rows,summaries,keys)
    for name,digest in manifest['output_sha256'].items():assert sha(run/name)==digest
    receipt=dict(status='REPLAY_VERIFIED',task=task,python=platform.python_version(),numpy=np.__version__,
        input_manifest_sha256=sha(run/'manifest.json'),output_files_hash_verified=len(manifest['output_sha256']),**counts,
        summary_rows_verified=len(summaries),seconds=time.perf_counter()-tick,new_neural_fits=0,gpu_jobs=0,hpc_jobs=0,
        qualification='Same-environment automated replay, independent AP/count arithmetic; not independent human replication.')
    write(out/'audit.json',receipt);print(json.dumps(receipt,indent=2))


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--task',choices=['neural','partner'],required=True);parser.add_argument('--run',type=Path,required=True);parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args();audit(args.task,args.run.resolve(),args.out.resolve())
