"""Independent stdlib audit of authenticated GDN small evidence; no model execution."""
from pathlib import Path
import collections,csv,datetime,hashlib,json,math,statistics,sys
raw=Path(sys.argv[1]).resolve()
read=lambda p:json.loads(Path(p).read_text())
rows=lambda p:list(csv.DictReader(Path(p).open(newline='')))
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
manifest=read(raw/'MANIFEST.json')
for row in manifest['artifacts']:
 p=raw/row['archive_path'];assert p.stat().st_size==row['bytes'] and sha(p)==row['sha256'],row
p=raw/'package';o=raw/'orchestration';frozen=read(p/'freeze.json');att=read(p/'attack_freeze.json');final=read(p/'package_receipt.json')
assert final['status']=='COMPLETED' and final['new_fits']==6
cells=frozen['cells'];assert {x['id'] for x in cells}=={f'gdn-{v}-{s}' for v in ('B','controller') for s in (2021,3021,4021)}
assert frozen['spec']['updates']==15360 and frozen['spec']['history']==5 and frozen['spec']['common_warmup']==8
assert not frozen['attack_features_read'] and not frozen['attack_labels_read']
assert att['all_six_fits_and_both_choices_normal_complete'] and len(att['members'])==6
assert not att['attack_features_read'] and not att['attack_labels_read']
calibration_count=0;fits=[];pairing=collections.defaultdict(list);job_rows=[]
for folder in sorted((raw/'jobs').iterdir()):
 j=read(folder/'receipt.json');assert j['status']=='COMPLETED' and j['exit_code']==0 and j['threads']==2
 job_rows.append(j)
assert len(job_rows)==20
job={j['name']:j for j in job_rows}
fit_ends=[];prediction_starts=[];prediction_ends=[]
for cell in cells:
 name=cell['id'];folder=p/'fits'/name;fit=read(folder/'fit.json');hist=read(folder/'history.json')
 assert len(hist)==10 and [x['update'] for x in hist]==list(range(1536,15361,1536))
 assert fit['updates']==15360 and fit['normal_only'] and not fit['attack_features_read'] and not fit['attack_labels_read']
 best=min(hist,key=lambda x:(x['validation_mse'],x['update']))
 assert fit['best_update']==best['update'] and fit['best_validation_mse']==best['validation_mse'] and fit['terminal_validation_mse']==hist[-1]['validation_mse']
 assert all(math.isfinite(x['validation_mse']) and math.isfinite(x['train_mse']) for x in hist)
 pairing[cell['seed']].append((fit['eligible_sha256'],fit['order_sha256']))
 fits.append(dict(id=name,parameters=fit['parameters'],best_update=fit['best_update'],best_validation_mse=fit['best_validation_mse'],terminal_validation_mse=fit['terminal_validation_mse'],fit_seconds=fit['fit_seconds'],peak_gpu_bytes=fit['peak_gpu_bytes']))
 for choice in ('best','terminal'):
  cal=read(folder/choice/'calibration.json');assert cal['normal_only'] and not cal['attack_performance_read'] and cal['common_warmup']==8
  assert cal['checkpoint_sha256']==fit['checkpoints'][choice]['sha256']
  assert set(cal['scores'])=={'TIME','ROBUST','CATCH_TIME'}
  for key,item in cal['scores'].items():
   calibration_count+=1;assert item['calibration_points']==110370 and item['point_quantile']==.99 and math.isfinite(item['point_threshold']) and item['comparison']=='strict >'
   assert item['primary']['primary_quantile']==.95
   for cadence,count in [('128',857),('256',428)]:
    diag=item['reports'][cadence];assert diag['complete_reports']==count and diag['partial_reports']==4 and diag['comparison']=='strict >'
    assert [x['quantile'] for x in diag['operating_points']]==[.9,.95,.975,.99,.995]
    assert all(math.isfinite(x['threshold']) for x in diag['operating_points'])
 pred=read(p/'predictions'/name/'receipt.json');assert pred['details']['all_test_predictions_saved'] and not pred['details']['label_arrays_read']
 assert len([x for x in pred['output_sha256'] if x.endswith('.npz')])==12
 fj=job['optional-gdn-v1-fit-'+name];aj=job['optional-gdn-v1-attack-'+name]
 fit_ends.append(fj['ended_utc']);prediction_starts.append(aj['started_utc']);prediction_ends.append(aj['ended_utc'])
assert calibration_count==36 and all(len(v)==2 and v[0]==v[1] for v in pairing.values())
freeze_job=job['optional-gdn-v1-freeze-attacks'];evaluation_job=job['optional-gdn-v1-evaluate']
assert max(fit_ends)<freeze_job['started_utc']<freeze_job['ended_utc']<min(prediction_starts)
assert max(prediction_ends)<evaluation_job['started_utc']
tables={key:rows(p/'evaluation'/f'{key}.csv') for key in ['point_metrics','point_events','report_metrics','report_events','paired_ap','paired_ap_summary']}
expected={'point_metrics':144,'point_events':1872,'report_metrics':1728,'report_events':22464,'paired_ap':54,'paired_ap_summary':18}
assert {k:len(v) for k,v in tables.items()}==expected
point_key=lambda x:tuple(x[k] for k in ('checkpoint_choice','model','score','seed','record','input'))
points={point_key(x):x for x in tables['point_metrics']};assert len(points)==144
max_delta_error=0.
for row in tables['paired_ap']:
 k=tuple(row[x] for x in ('checkpoint_choice','model','score','seed'))
 selected=['test1','test2'] if row['record']=='equal_record_mean' else [row['record']]
 value=statistics.mean(float(points[k+(record,'controller')]['ap'])-float(points[k+(record,'B')]['ap']) for record in selected)
 error=abs(value-float(row['value']));assert error<1e-14;max_delta_error=max(max_delta_error,error)
max_summary_error=0.
for row in tables['paired_ap_summary']:
 values=[float(x['value']) for x in tables['paired_ap'] if all(x[k]==row[k] for k in ('checkpoint_choice','model','score','record'))]
 assert len(values)==3
 for key,value in [('mean',statistics.mean(values)),('sample_sd',statistics.stdev(values))]:
  error=abs(value-float(row[key]));assert error<1e-14;max_summary_error=max(max_summary_error,error)
 assert int(row['positive'])==sum(x>0 for x in values) and int(row['negative'])==sum(x<0 for x in values)
ident=lambda x:tuple(x[k] for k in ('checkpoint_choice','model','score','seed','input'))
for key,group in __import__('itertools').groupby(sorted(tables['point_events'],key=ident),key=ident):
 group=list(group);assert len(group)==52 and len({x['attack_id'] for x in group})==52 and sum(x['eligible']=='True' for x in group)==13
 for x in group:
  a,b=int(x['start_index']),int(x['end_exclusive']);available=None if x['available_at']=='' else int(x['available_at'])
  assert (x['timely']=='True')==(available is not None and a<=available<b)
  if x['model']=='GDN' and x['detected']=='True':assert x['available_at']==x['first_positive']
report_ident=lambda x:ident(x)+tuple(x[k] for k in ('cadence','threshold_kind','quantile'))
for key,group in __import__('itertools').groupby(sorted(tables['report_events'],key=report_ident),key=report_ident):
 group=list(group);assert len(group)==52 and len({x['attack_id'] for x in group})==52
 for x in group:
  if x['timely']=='True':assert int(x['start_index'])<=int(x['first_report'])<int(x['end_exclusive']) and x['clock_possible']=='True'
for row in tables['report_metrics']:
 assert (row['primary']=='True')==(row['threshold_kind']=='report' and row['quantile']=='0.95')
result=dict(status='PASSED',audit='independent stdlib arithmetic and identity audit of authenticated raw small evidence; no model/test prediction rerun',manifest_sha256=sha(raw/'MANIFEST.json'),package_receipt_sha256=sha(p/'package_receipt.json'),source_commit=frozen['source_commit'],artifact_count=len(manifest['artifacts']),job_count=len(job_rows),new_fits=6,normal_calibration_identities=calibration_count,calibration_points=110370,complete_reports={'128':857,'256':428},partial_reports={'128':4,'256':4},full_grid_counts=expected,paired_delta_max_abs_error=max_delta_error,sample_sd_max_abs_error=max_summary_error,all_fits_before_attack_freeze=True,all_test_predictions_before_evaluation=True,expected_events=52,eligible_events=13,fits=fits,verified_utc=datetime.datetime.now(datetime.timezone.utc).isoformat())
print(json.dumps(result,indent=2,allow_nan=False))
