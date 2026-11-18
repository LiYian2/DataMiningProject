"""Read-only GDN result audit: independent sklearn metrics and saved-score algebra."""
from __future__ import annotations
import argparse
import csv
import json
from pathlib import Path
import sys
import time
import numpy as np
from sklearn.metrics import average_precision_score
from . import gdn_common as c

ATOL=1e-12
RTOL=1e-10


def close(actual, expected, label, errors):
    a=np.asarray(actual,dtype=np.float64);b=np.asarray(expected,dtype=np.float64)
    c.require(a.shape==b.shape and np.isfinite(a).all() and np.isfinite(b).all(),f'Invalid audit values: {label}')
    error=float(np.max(np.abs(a-b))) if a.size else 0.
    errors[label]=max(errors.get(label,0.),error)
    c.require(np.allclose(a,b,rtol=RTOL,atol=ATOL),f'Independent arithmetic differs: {label} ({error})')


def point_numbers(labels, scores, limit, indices, segments):
    alarm=scores>limit;labels=np.asarray(labels,dtype=bool);tp=int((alarm&labels).sum());fp=int((alarm&~labels).sum());fn=int((~alarm&labels).sum())
    false=np.zeros(max(b for _,b in segments),bool);false[indices]=alarm&~labels
    starts=false&~np.r_[False,false[:-1]]
    for a,_ in segments:starts[a]=false[a]
    normal=int((~labels).sum());hours=normal/3600
    return dict(points=len(labels),positive_points=int(labels.sum()),prevalence=float(labels.mean()),
        ap=float(average_precision_score(labels,scores)) if labels.any() else None,
        precision=tp/(tp+fp) if tp+fp else 0.,recall=tp/(tp+fn) if tp+fn else 0.,f1=2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else 0.,
        normal_fpr=fp/normal if normal else None,normal_points=normal,normal_hours=hours,false_episodes=int(starts.sum()),
        episodes_per_normal_hour=float(starts.sum()/hours) if hours else None)


def read_array(path,expected,inputs):
    path=Path(path);c.require(c.sha(path)==expected,f'Changed audit input: {path}');inputs[str(path.resolve())]=expected
    with np.load(path,allow_pickle=False) as z:return {key:z[key] for key in z.files}


def compare_row(actual, expected, label, errors):
    for key,value in expected.items():
        if value is None:c.require(actual[key]=='',f'Unexpected populated metric {label}/{key}')
        elif isinstance(value,int):c.require(int(actual[key])==value,f'Integer metric differs: {label}/{key}')
        else:close(float(actual[key]),value,key,errors)


def audit(package,out,job_name):
    package=Path(package).resolve();out=Path(out).resolve();c.require(not out.exists(),'Fresh audit directory required')
    frozen=c.load_freeze(package);final=c.read(package/'package_receipt.json')
    c.require(final['status']=='COMPLETED' and final['new_fits']==6,'Complete GDN package required before independent audit')
    from .gdn_run import predictions_barrier
    predictions_barrier(frozen)
    c.receipt(package/'evaluation/receipt.json',frozen,'evaluate')
    job=c.wrapper_guard(job_name,'cpu')
    import hashlib,subprocess
    commit=c.committed_sources()[0];relative=str(Path(__file__).resolve().relative_to(c.ROOT))
    c.require(hashlib.sha256(subprocess.check_output(['git','show',f'{commit}:{relative}'],cwd=c.ROOT)).hexdigest()==c.sha(__file__),'Commit audit source before execution')
    out.mkdir(parents=True,exist_ok=False);started=time.perf_counter()
    state=dict(status='RUNNING',job=job,package=c.descriptor(package/'package_receipt.json'),script=c.descriptor(__file__),started_utc=c.utc(),
        source_commit=c.committed_sources()[0],model_checkpoint_loaded=False,new_predictions=False,tolerances=dict(atol=ATOL,rtol=RTOL),
        scope='independent_saved_score_arithmetic_not_new_experiment')
    c.write(out/'receipt.json',state)
    inputs={};errors={};counts=dict(point_rows=0,calibration_scores=0,report_score_arrays=0,robust_suffix_points=0)
    try:
        manifest=c.read(frozen['data_manifest']['path']);data=Path(frozen['data_dir'])
        tables=list(csv.DictReader((package/'evaluation/point_metrics.csv').open(newline='')))
        lookup={tuple(row[k] for k in ('input','seed','checkpoint_choice','record','model','score')):row for row in tables};c.require(len(lookup)==144,'Incomplete point metric identities')
        labels={r:np.load(c.authenticate(data,manifest,f'{r}/labels.npy'),allow_pickle=False).astype(bool) for r in ('test1','test2')}
        for r in labels:inputs[str((data/r/'labels.npy').resolve())]=manifest['array_sha256'][f'{r}/labels.npy']
        for cell in frozen['cells']:
            fit_dir=package/'fits'/cell['id'];fit_receipt=c.read(fit_dir/'receipt.json');attack_dir=package/'predictions'/cell['id'];attack_receipt=c.read(attack_dir/'receipt.json')
            for choice in ('best','terminal'):
                cal_path=fit_dir/choice/'calibration.json';stats_path=fit_dir/choice/'robust_statistics.json'
                for path in (cal_path,stats_path):
                    expected=fit_receipt['output_sha256'][str(path.relative_to(fit_dir))];c.require(c.sha(path)==expected,'Changed normal audit input');inputs[str(path)]=expected
                calibration=c.read(cal_path)['scores'];parameters=c.read(stats_path);reference=frozen['references'][cell['id']][choice]
                normal={key:[] for key in ('TIME','ROBUST','CATCH_TIME')};complete={(key,r):[] for key in normal for r in (128,256)}
                for record,split in (('train1','calibration'),('train2','calibration'),('train3','evaluation'),('train4','evaluation'),('test1','evaluation'),('test2','evaluation')):
                    segments=manifest['records'][record]['splits'][split]['segments'];indices=np.concatenate([np.arange(a+8,b) for a,b in segments if b-a>=256]);n=max(b for _,b in segments)
                    own_dir=attack_dir if record.startswith('test') else fit_dir;native=attack_receipt if record.startswith('test') else fit_receipt
                    own_path=own_dir/choice/f'{record}_{split}_points.npz';own=read_array(own_path,native['output_sha256'][str(own_path.relative_to(own_dir))],inputs)
                    c.require(np.array_equal(own['row_index'],indices) and np.array_equal(own['available_at'],indices),'Native target support/availability changed')
                    close(own['score_TIME'],own['energy'].mean(1),'TIME_mean_energy',errors)
                    close(own['score_ROBUST'],own['robust_channels'].max(1),'ROBUST_target_max',errors)
                    transformed=(np.sqrt(own['energy'])-np.asarray(parameters['median']))/(np.asarray(parameters['iqr'])+.01)
                    for a,b in segments:
                        if b-a<256:continue
                        left,right=np.searchsorted(indices,[a+8,b]);part=transformed[left:right]
                        expected=(part[:-3]+part[1:-2]+part[2:-1]+part[3:])/4
                        close(own['robust_channels'][left+3:right],expected,'ROBUST_causal_suffix',errors);counts['robust_suffix_points']+=len(expected)
                    ref_path=Path(reference['prediction_dir'])/f'{record}_{split}_offline.npz';ref=read_array(ref_path,reference['artifacts'][str(ref_path)],inputs)
                    positions=np.searchsorted(ref['row_index'],indices);c.require(np.array_equal(ref['row_index'][positions],indices),'CATCH common target support changed')
                    c.require(np.all(ref['available_at'][positions]>=indices),'CATCH availability before observation')
                    scores=dict(TIME=own['score_TIME'],ROBUST=own['score_ROBUST'],CATCH_TIME=np.asarray(ref['energy'],np.float64)[positions].mean(1))
                    if split=='calibration':
                        for key,value in scores.items():normal[key].append(value)
                    else:
                        truth=labels[record][indices] if record in labels else np.zeros(len(indices),bool)
                        for key,value in scores.items():
                            model,score=('CATCH','TIME') if key=='CATCH_TIME' else ('GDN',key)
                            row=lookup[(cell['input'],str(cell['seed']),choice,record,model,score)]
                            close(float(row['threshold']),calibration[key]['point_threshold'],'frozen_point_threshold',errors)
                            compare_row(row,point_numbers(truth,value,calibration[key]['point_threshold'],indices,segments),f'{cell}/{choice}/{record}/{key}',errors);counts['point_rows']+=1
                    for cadence in (128,256):
                        own_path=own_dir/choice/f'{record}_{split}_R{cadence}.npz';release=read_array(own_path,native['output_sha256'][str(own_path.relative_to(own_dir))],inputs)
                        q=[];emit=[];sid=[]
                        for segment_id,(a,b) in enumerate(segments):
                            if b-a<256:continue
                            ends=list(range(a+255,b,cadence))
                            if ends[-1]!=b-1:ends.append(b-1)
                            first=a+255
                            for end in ends:q.append(end);emit.append(first);sid.append(segment_id);first=end+1
                        q=np.asarray(q);emit=np.asarray(emit);flags=q+1-emit==cadence
                        c.require(np.array_equal(release['q'],q) and np.array_equal(release['emit_start'],emit) and np.array_equal(release['emit_end_exclusive'],q+1) and np.array_equal(release['complete_report'],flags) and np.array_equal(release['segment_id'],sid),'Independent report clock differs')
                        for score in ('TIME','ROBUST'):
                            expected=np.asarray([scores[score][np.searchsorted(indices,a):np.searchsorted(indices,b+1)].max() for a,b in zip(emit,q)])
                            close(release['score_'+score],expected,'report_'+score+'_new_max',errors);counts['report_score_arrays']+=1
                            if split=='calibration':complete[(score,cadence)].append(release['score_'+score][flags])
                        expected=np.stack([own['energy'][np.searchsorted(indices,end-63):np.searchsorted(indices,end+1)].mean(0) for end in q])
                        close(release['rank_energy'],expected,'report_trailing64',errors)
                        expected=np.stack([own['robust_channels'][np.searchsorted(indices,end-63):np.searchsorted(indices,end+1)].mean(0) for end in q])
                        close(release['rank_robust'],expected,'report_trailing64_robust',errors)
                        ref_path=Path(reference['prediction_dir'])/f'{record}_{split}_R{cadence}.npz';release_ref=read_array(ref_path,reference['artifacts'][str(ref_path)],inputs)
                        c.require(np.array_equal(release_ref['q'],q) and np.array_equal(release_ref['emit_start'],emit) and np.array_equal(release_ref['complete_report'],flags),'CATCH/GDN report clocks differ')
                        if split=='calibration':complete[('CATCH_TIME',cadence)].append(release_ref['score'][flags])
                for key,parts in normal.items():
                    values=np.concatenate(parts);c.require(len(values)==110370,'Different normal support')
                    close(calibration[key]['point_threshold'],np.quantile(values,.99,method='linear'),'calibration_point_q99',errors)
                    for cadence,count in ((128,857),(256,428)):
                        values=np.concatenate(complete[(key,cadence)]);c.require(len(values)==count,'Different complete normal report count')
                        for point in calibration[key]['reports'][str(cadence)]['operating_points']:close(point['threshold'],np.quantile(values,point['quantile'],method='linear'),'calibration_report_grid',errors)
                    counts['calibration_scores']+=1
        c.require(counts['point_rows']==144 and counts['calibration_scores']==36 and counts['report_score_arrays']==288,'Independent audit grid incomplete')
        state.update(status='PASSED',counts=counts,max_abs_errors=errors,inputs=[dict(path=k,sha256=v) for k,v in sorted(inputs.items())],
            sklearn_version=__import__('sklearn').__version__,numpy_version=np.__version__,robust_suffix_caveat='First three common-support rows per segment lack the earlier residuals in saved point files; all later rows checked. Original frozen producer checks cover the full calculation.',
            interpretation='AP and integer decisions independently recomputed; floating score algebra uses the predeclared tolerance, not a bitwise equivalence claim.')
    except BaseException as error:
        import traceback
        state.update(status='FAILED',error=repr(error),traceback=traceback.format_exc());raise
    finally:
        state.update(ended_utc=c.utc(),seconds=time.perf_counter()-started);c.write(out/'receipt.json',state)
    return state


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--package',type=Path,required=True);parser.add_argument('--out',type=Path,required=True);parser.add_argument('--job-name',required=True);args=parser.parse_args()
    result=audit(args.package,args.out,args.job_name);print(json.dumps({k:result[k] for k in ('status','counts','max_abs_errors','seconds')},indent=2))

if __name__=='__main__':main()
