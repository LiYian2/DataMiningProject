"""Normal fits -> all-six freeze -> predictions -> label evaluation for GDN."""
from __future__ import annotations
import argparse
import csv
from pathlib import Path
import numpy as np
import torch
from experiments.redesign20261118.data import COLUMNS_BY_VIEW,load_manifest,split_segments
from experiments.redesign20261118.evaluate import (calibration_diagnostics,choose_primary_quantile,load_npz,point_metrics,quantile,report_burden,write_csv)
from experiments.redesign20261118.e_only_if import point_burden,report_events
from . import gdn_common as c
from . import gdn_core as core

NORMAL=(('train1','validation'),('train2','validation'),('train1','calibration'),('train2','calibration'),('train3','evaluation'),('train4','evaluation'))
ATTACK=(('test1','evaluation'),('test2','evaluation'))


def reference_path(reference,record,split,mode):
    path=Path(reference['prediction_dir'])/f'{record}_{split}_{mode}.npz'
    c.require(reference['artifacts'].get(str(path))==c.sha(path),'Changed frozen CATCH reference prediction');return path


def common_reference(reference,record,split,segments,n):
    value=load_npz(reference_path(reference,record,split,'offline'));wanted=core.support(segments,c.SPEC['length'],c.SPEC['common_warmup'])
    ix=np.asarray(value['row_index'],dtype=np.int64);positions=np.searchsorted(ix,wanted)
    c.require(len(wanted)>0 and np.all(positions<len(ix)) and np.array_equal(ix[positions],wanted),'CATCH lacks the common target timestamps')
    points=np.full(n,np.nan);points[wanted]=np.asarray(value['energy'],dtype=np.float64)[positions].mean(1)
    available=np.full(n,-1,dtype=np.int64);available[wanted]=value['available_at'][positions]
    c.require(np.all(available[wanted]>=wanted),'CATCH availability precedes observation')
    reports={r:load_npz(reference_path(reference,record,split,f'R{r}')) for r in c.SPEC['cadences']}
    return points,available,reports


def reference_calibration(reference,manifest):
    normal={};segments={}
    for record in ('train1','train2'):
        segments[record]=split_segments(manifest,record,'calibration')
        n=int(manifest['records'][record]['rows']) if 'rows' in manifest['records'][record] else max(b for a,b in segments[record])
        normal[record]=common_reference(reference,record,'calibration',segments[record],n)
    points=np.concatenate([v[0][np.isfinite(v[0])] for v in normal.values()])
    reports={str(r):calibration_diagnostics({record:normal[record][2][r] for record in normal},segments) for r in c.SPEC['cadences']}
    return dict(point_threshold=quantile(points,.99),point_quantile=.99,calibration_points=len(points),reports=reports,
                primary=choose_primary_quantile([x['complete_reports'] for x in reports.values()]),comparison='strict >',
                threshold_scope='new optional common8 support; frozen main predictions and availability unchanged',attack_performance_read=False)


def input_descriptors(frozen,cell,records):
    manifest=load_manifest(frozen['data_dir']);result=[frozen['data_manifest']]
    for record in records:
        for name in (cell['input']+'.npy','timestamps.npy'):
            result.append(c.descriptor(c.authenticate(frozen['data_dir'],manifest,f'{record}/{name}')))
    return result


def fit_body(folder,frozen,cell,device):
    manifest=load_manifest(frozen['data_dir']);arrays={};times={}
    for record in ('train1','train2'):arrays[record],times[record]=core.load_record(frozen['data_dir'],manifest,record,cell['input'],device)
    fit=core.train_model(arrays,manifest,cell,folder,device)
    # Transfer normals are loaded only after model selection has finished.
    for record in ('train3','train4'):arrays[record],times[record]=core.load_record(frozen['data_dir'],manifest,record,cell['input'],device)
    for choice in c.CHOICES:
        destination=folder/choice;destination.mkdir();model=core.load_model(folder/(choice+'.pt'),device)
        validation={r:core.predict_errors(model,arrays[r],split_segments(manifest,r,'validation')) for r in ('train1','train2')}
        parameters=core.robust_parameters(validation,{r:split_segments(manifest,r,'validation') for r in validation})
        c.write(destination/'robust_statistics.json',parameters)
        normal={}
        for record,split in NORMAL:
            segments=split_segments(manifest,record,split)
            errors=validation[record] if split=='validation' else core.predict_errors(model,arrays[record],segments)
            result=core.persist(destination,record,split,errors,segments,parameters,times[record])
            if split=='calibration':normal[record]=result
        thresholds=core.calibrate(normal,{r:split_segments(manifest,r,'calibration') for r in normal})
        reference=frozen['references'][cell['id']][choice]
        thresholds['CATCH_TIME']=reference_calibration(reference,manifest)
        c.write(destination/'calibration.json',dict(normal_only=True,attack_performance_read=False,scores=thresholds,
            checkpoint_sha256=fit['checkpoints'][choice]['sha256'],common_warmup=8,reference=reference['id']))
        neighbors,valid=model.graph();columns=COLUMNS_BY_VIEW[cell['input']]
        write_csv(destination/'learned_edges.csv',[dict(query=columns[i],key=columns[int(j)]) for i in range(len(columns)) for j in neighbors[i][valid[i]].tolist()])
    return dict(**fit,choices=list(c.CHOICES),normal_products_complete=True)


def fit(package,identifier,device,job):
    f=c.load_freeze(package);cell=c.cell_for(f,identifier)
    return c.compute(Path(package)/'fits'/identifier,f,'fit',cell,job,device,
        input_descriptors(f,cell,('train1','train2','train3','train4')),lambda folder:fit_body(folder,f,cell,device))


def all_fits(frozen):
    package=Path(frozen['package']);members=[];pairing={}
    for cell in frozen['cells']:
        folder=package/'fits'/cell['id'];value=c.receipt(folder/'receipt.json',frozen,'fit',cell)
        fit=c.read(folder/'fit.json');history=c.read(folder/'history.json')
        c.require(not fit.get('fixture',False) and fit['spec']==c.SPEC and fit['cell']==cell and fit['updates']==c.SPEC['updates'] and len(history)==10 and
                  [x['update'] for x in history]==list(range(1536,15361,1536)),'GDN fixed training budget differs')
        winner=min(history,key=lambda x:(x['validation_mse'],x['update']))
        c.require(fit['best_update']==winner['update'] and fit['best_validation_mse']==winner['validation_mse'] and fit['terminal_validation_mse']==history[-1]['validation_mse'],'Normal checkpoint selection changed')
        c.require(fit['normal_only'] and not fit['attack_features_read'] and not fit['attack_labels_read'],'GDN fit used attack data')
        pairing.setdefault(cell['seed'],[]).append((fit['eligible_sha256'],fit['order_sha256']))
        for choice in c.CHOICES:
            c.verify(dict(path=str(folder/(choice+'.pt')),sha256=fit['checkpoints'][choice]['sha256']))
            calibration=c.read(folder/choice/'calibration.json');c.require(calibration['normal_only'] and not calibration['attack_performance_read'],'GDN threshold fit used attacks')
            c.require(set(calibration['scores'])=={'TIME','ROBUST','CATCH_TIME'},'Incomplete scoring calibration')
            counts=[]
            for item in calibration['scores'].values():
                c.require(np.isfinite(item['point_threshold']) and item['comparison']=='strict >' and item['calibration_points']>0,'Invalid GDN point calibration')
                c.require(set(item['reports'])=={'128','256'},'Missing GDN report cadence')
                for diagnostic in item['reports'].values():
                    grid=diagnostic['operating_points'];c.require(diagnostic['complete_reports']>0 and {x['quantile'] for x in grid}=={.9,.95,.975,.99,.995} and all(np.isfinite(x['threshold']) for x in grid),'Incomplete finite normal grid')
                    counts.append(diagnostic['complete_reports'])
                c.require(item['primary']==choose_primary_quantile([x['complete_reports'] for x in item['reports'].values()]),'Invalid shared normal operating point')
            for cadence in ('128','256'):
                c.require(len({(item['reports'][cadence]['complete_reports'],item['reports'][cadence]['partial_reports']) for item in calibration['scores'].values()})==1,'Method report calibration supports differ')
            c.require(len({item['calibration_points'] for item in calibration['scores'].values()})==1,'GDN and CATCH point calibration support differs')
        members.append(c.descriptor(folder/'receipt.json'))
    c.require(len(members)==6 and all(len(x)==2 and x[0]==x[1] for x in pairing.values()),'Six cells must pair example order within seed')
    return members


def freeze_attacks(package):
    f=c.load_freeze(package);members=all_fits(f);c.main_gate(f['main_receipt']['path'],full=True)
    normal={}
    for cell in f['cells']:
        folder=Path(package)/'fits'/cell['id']
        for choice in c.CHOICES:
            for p in (folder/(choice+'.pt'),folder/choice/'calibration.json',folder/choice/'robust_statistics.json'):normal[str(p.resolve())]=c.sha(p)
    result=dict(status='FROZEN',scope=c.SCOPE,freeze_sha256=c.sha(Path(package)/'freeze.json'),source_sha256=f['source_sha256'],
        all_six_fits_and_both_choices_normal_complete=True,members=members,normal_sha256=normal,attack_features_read=False,attack_labels_read=False)
    c.write(Path(package)/'attack_freeze.json',result,once=True);return result


def attack_gate(frozen):
    path=Path(frozen['package'])/'attack_freeze.json';d=c.read(path)
    c.require(d.get('status')=='FROZEN' and d.get('scope')==c.SCOPE and d.get('all_six_fits_and_both_choices_normal_complete') is True,'All-six normal barrier is required before test inputs')
    c.require(d['freeze_sha256']==c.sha(path.parent/'freeze.json') and d['source_sha256']==frozen['source_sha256'],'Attack freeze identity changed')
    expected={str((path.parent/'fits'/x['id']/'receipt.json').resolve()) for x in frozen['cells']}
    c.require({x['path'] for x in d['members']}==expected,'Attack barrier omits a fit')
    for row in d['members']:
        c.verify(row);r=c.read(row['path']);c.require(r['status']=='COMPLETED','Frozen fit incomplete');c.job_complete(r['job'])
    for name,digest in d['normal_sha256'].items():c.verify(dict(path=name,sha256=digest))
    return c.descriptor(path)


def attack(package,identifier,device,job):
    f=c.load_freeze(package);barrier=attack_gate(f);cell=c.cell_for(f,identifier)
    def body(folder):
        manifest=load_manifest(f['data_dir']);fit_dir=Path(package)/'fits'/identifier
        for choice in c.CHOICES:
            destination=folder/choice;destination.mkdir();model=core.load_model(fit_dir/(choice+'.pt'),device);parameters=c.read(fit_dir/choice/'robust_statistics.json')
            for record,split in ATTACK:
                values,times=core.load_record(f['data_dir'],manifest,record,cell['input'],device);segments=split_segments(manifest,record,split)
                error=core.predict_errors(model,values,segments);core.persist(destination,record,split,error,segments,parameters,times)
        return dict(all_test_predictions_saved=True,attack_freeze_sha256=barrier['sha256'],label_arrays_read=False,choices=list(c.CHOICES))
    return c.compute(Path(package)/'predictions'/identifier,f,'attack',cell,job,device,[barrier,*input_descriptors(f,cell,('test1','test2'))],body)


def predictions_barrier(frozen):
    attack_gate(frozen);result=[]
    for cell in frozen['cells']:
        folder=Path(frozen['package'])/'predictions'/cell['id'];r=c.receipt(folder/'receipt.json',frozen,'attack',cell)
        c.require(r['details']['all_test_predictions_saved'] and not r['details']['label_arrays_read'],'Test predictions must precede labels')
        expected={f'{choice}/{record}_{split}_{mode}.npz' for choice in c.CHOICES for record,split in ATTACK for mode in ('points','R128','R256')}
        c.require(expected<=set(r['output_sha256']),'Missing test prediction product')
        result.append(c.descriptor(folder/'receipt.json'))
    c.require(len(result)==6,'All six test predictions are required');return result


def point_events(scores,available,events):
    alarm=np.isfinite(scores)&(scores>0)  # Caller supplies score minus its frozen threshold.
    result=[]
    for event in events:
        a,b=int(event['start_index']),int(event['end_exclusive']);hits=np.flatnonzero(alarm[a:b]);t=a+int(hits[0]) if len(hits) else None;q=int(available[t]) if t is not None else None
        result.append(dict(record=event['record'],attack_id=event['attack_id'],start_index=a,end_exclusive=b,
            duration=int(event['label_duration_points']),eligible=bool(event['direct_scored_targets']),detected=t is not None,
            first_positive=t,available_at=q,timely=q is not None and a<=q<b,valid_points=int(np.isfinite(scores[a:b]).sum()),
            event_coverage=float(alarm[a:b].sum()/int(event['label_duration_points']))))
    return result


def own_predictions(folder,record,segments,n,score):
    point=load_npz(Path(folder)/f'{record}_evaluation_points.npz');expected=core.support(segments)
    c.require(np.array_equal(point['row_index'],expected),'GDN evaluated target support differs')
    values=np.full(n,np.nan);available=np.full(n,-1,np.int64);values[expected]=point['score_'+score];available[expected]=point['available_at']
    c.require(np.array_equal(available[expected],expected),'GDN causal availability differs')
    reports={r:load_npz(Path(folder)/f'{record}_evaluation_R{r}.npz') for r in c.SPEC['cadences']}
    reports={r:dict(v,score=v['score_'+score]) for r,v in reports.items()};return values,available,reports


def evaluate_body(folder,frozen):
    # This barrier completes before opening even one label array.
    members=predictions_barrier(frozen);manifest=load_manifest(frozen['data_dir']);data=Path(frozen['data_dir'])
    with c.authenticate(data,manifest,'events.csv').open(newline='') as f:events=list(csv.DictReader(f))
    c.require(len(events)==52 and len({x['attack_id'] for x in events})==52 and sum(bool(x['direct_scored_targets']) for x in events)==13,'Event denominator changed')
    labels={r:np.load(c.authenticate(data,manifest,f'{r}/labels.npy'),allow_pickle=False).astype(bool) for r in ('test1','test2')}
    points=[];point_event_rows=[];reports=[];report_event_rows=[]
    for cell in frozen['cells']:
        for choice in c.CHOICES:
            fit_dir=Path(frozen['package'])/'fits'/cell['id'];cal=c.read(fit_dir/choice/'calibration.json')['scores']
            for record in ('train3','train4','test1','test2'):
                times=np.load(c.authenticate(data,manifest,f'{record}/timestamps.npy'),mmap_mode='r');n=len(times);segments=split_segments(manifest,record,'evaluation')
                truth=labels.get(record,np.zeros(n,bool));c.require(len(truth)==n,'Label/timestamp mismatch');selected=[x for x in events if x['record']==record]
                own_dir=(fit_dir if record.startswith('train') else Path(frozen['package'])/'predictions'/cell['id'])/choice
                for model,score in (('GDN','TIME'),('GDN','ROBUST'),('CATCH','TIME')):
                    metadata=dict(model=model,input=cell['input'],seed=cell['seed'],checkpoint_choice=choice,score=score,
                        point_clock='native_causal' if model=='GDN' else 'offline_window',common_warmup=8)
                    value,available,release=(own_predictions(own_dir,record,segments,n,score) if model=='GDN' else common_reference(frozen['references'][cell['id']][choice],record,'evaluation',segments,n))
                    threshold=cal[score if model=='GDN' else 'CATCH_TIME'];valid=np.isfinite(value)
                    c.require(np.array_equal(np.flatnonzero(valid),core.support(segments)),'Method point supports differ')
                    outcomes=point_events(value-threshold['point_threshold'],available,selected)
                    point_event_rows.extend(dict(**metadata,**x) for x in outcomes)
                    points.append(dict(**metadata,record=record,**point_metrics(truth[valid],value[valid],threshold['point_threshold']),
                        **point_burden(value,threshold['point_threshold'],segments,truth),events=len(selected),detected=sum(x['detected'] for x in outcomes),
                        timely=sum(x['timely'] for x in outcomes),mean_event_coverage=float(np.mean([x['event_coverage'] for x in outcomes])) if outcomes else None))
                    for cadence,pred in release.items():
                        from experiments.redesign20261118.evaluate import report_schedule
                        schedule=report_schedule(segments,256,cadence)
                        for field,key in (('q','available_at'),('emit_start','emit_start'),('emit_end_exclusive','emit_end_exclusive'),('complete_report','complete_report')):
                            c.require(np.array_equal(pred[field],np.asarray([x[key] for x in schedule])),'Different method report clock/support')
                        operating=[('point_q99',None,threshold['point_threshold'])]+[('report',x['quantile'],x['threshold']) for x in threshold['reports'][str(cadence)]['operating_points']]
                        for kind,probability,limit in operating:
                            identity=dict(**metadata,cadence=cadence,threshold_kind=kind,quantile=probability,primary=kind=='report' and probability==threshold['primary']['primary_quantile'])
                            outcome=report_events(pred,limit,segments,selected);report_event_rows.extend(dict(**identity,**x) for x in outcome)
                            reports.append(dict(**identity,record=record,threshold=limit,**report_burden(pred,limit,segments,truth),events=len(selected),
                                timely_events=sum(x['timely'] for x in outcome),clock_possible_events=sum(x['clock_possible'] for x in outcome)))
    c.require(len(points)==144 and len(reports)==1728 and len(point_event_rows)==1872 and len(report_event_rows)==22464,'Incomplete GDN/CATCH comparison grid')
    for name,rows in dict(point_metrics=points,point_events=point_event_rows,report_metrics=reports,report_events=report_event_rows).items():write_csv(folder/(name+'.csv'),rows)
    contrasts=[]
    for choice in c.CHOICES:
        for model,score in (('GDN','TIME'),('GDN','ROBUST'),('CATCH','TIME')):
            for seed in c.SEEDS:
                per_record=[]
                for record in ('test1','test2'):
                    own={x['input']:x for x in points if x['model']==model and x['score']==score and x['seed']==seed and x['record']==record and x['checkpoint_choice']==choice}
                    delta=own['controller']['ap']-own['B']['ap'];per_record.append(delta)
                    contrasts.append(dict(checkpoint_choice=choice,model=model,score=score,seed=seed,record=record,contrast='controller_minus_B',value=delta))
                contrasts.append(dict(checkpoint_choice=choice,model=model,score=score,seed=seed,record='equal_record_mean',contrast='controller_minus_B',value=float(np.mean(per_record))))
    summaries=[]
    for choice in c.CHOICES:
        for model,score in (('GDN','TIME'),('GDN','ROBUST'),('CATCH','TIME')):
            for record in ('test1','test2','equal_record_mean'):
                values=[x['value'] for x in contrasts if x['checkpoint_choice']==choice and x['model']==model and x['score']==score and x['record']==record]
                c.require(len(values)==3,'Three paired seeds required')
                summaries.append(dict(checkpoint_choice=choice,model=model,score=score,record=record,mean=float(np.mean(values)),sample_sd=float(np.std(values,ddof=1)),positive=sum(x>0 for x in values),negative=sum(x<0 for x in values)))
    write_csv(folder/'paired_ap.csv',contrasts);write_csv(folder/'paired_ap_summary.csv',summaries)
    lines=['# Optional causal GDN baseline','', 'Six new fixed-budget GDN fits; three seeds, B/controller, best and terminal. All six fits and thresholds froze before test inputs; all predictions preceded labels.', '',
        'Primary TIME and secondary ROBUST use independent normal calibration. The table recomputes frozen CATCH TIME on the same target timestamps (eight warm-up points excluded per continuous segment), retaining its original availability. Native GDN availability and imposed R128/R256 are separate. No pure architecture, frequency advantage, causal recovery, significance or convergence claim is implied.','',
        '| Choice | Model/score | Paired controller − B AP | Sample SD |','|---|---|---:|---:|']
    for x in summaries:
        if x['record']=='equal_record_mean':lines.append(f"| {x['checkpoint_choice']} | {x['model']}/{x['score']} | {x['mean']:.6f} | {x['sample_sd']:.6f} |")
    lines += ['', 'All per-record metrics, normal burdens, full five-quantile report grids and all 52 events remain in the CSVs. Three-seed sample SD describes training variability; no adverse/null row is dropped. Compute/transport latency is not subtracted, and test2 subminute timing remains conditional on the audited row map.']
    (folder/'RESULTS.md').write_text('\n'.join(lines)+'\n')
    return dict(new_fits=6,choices=list(c.CHOICES),expected_events=52,eligible_events=13,point_rows=len(points),report_rows=len(reports),
        point_event_rows=len(point_event_rows),report_event_rows=len(report_event_rows),all_predictions_precede_label_load=True,
        no_adverse_or_null_results_dropped=True,prediction_receipts=members)


def evaluate(package,job):
    f=c.load_freeze(package);members=predictions_barrier(f)
    return c.compute(Path(package)/'evaluation',f,'evaluate',None,job,'cpu',members,lambda folder:evaluate_body(folder,f))


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('stage',choices=('fit','attack','evaluate'));p.add_argument('--package',type=Path,required=True)
    p.add_argument('--cell');p.add_argument('--device',choices=('cuda','cpu'),default='cuda');p.add_argument('--job-name',required=True);args=p.parse_args()
    if args.stage=='evaluate':result=evaluate(args.package,args.job_name)
    else:
        c.require(args.cell,'Fit/attack cell required');result={'fit':fit,'attack':attack}[args.stage](args.package,args.cell,args.device,args.job_name)
    print(result['status'],flush=True)

if __name__=='__main__':main()
