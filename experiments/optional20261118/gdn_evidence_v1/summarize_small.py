"""Summarize authenticated GDN CSVs; preserve all choices/scores/records/seeds."""
from pathlib import Path
import csv,hashlib,json,statistics as s,sys
raw=Path(sys.argv[1]);expected={x['archive_path']:x['sha256'] for x in json.loads((raw/'MANIFEST.json').read_text())['artifacts']}
inputs={}
def read(name):
 relative='package/evaluation/'+name+'.csv';p=raw/relative;digest=hashlib.sha256(p.read_bytes()).hexdigest();assert digest==expected[relative];inputs[relative]=digest
 return list(csv.DictReader(p.open(newline='')))
def stats(values):return dict(mean=s.mean(values),sample_sd=s.stdev(values),seed_values=values)
points=read('point_metrics');reports=read('report_metrics');paired=read('paired_ap_summary');point_rows=[];release_rows=[]
for choice in ('best','terminal'):
 for model,score in [('GDN','TIME'),('GDN','ROBUST'),('CATCH','TIME')]:
  for view in ('B','controller'):
   selected=[r for r in points if (r['model'],r['score'],r['input'],r['checkpoint_choice'])==(model,score,view,choice)]
   row=dict(choice=choice,model=model,score=score,input=view,point_clock=selected[0]['point_clock'],per_record={})
   for record in ('test1','test2','train3','train4'):
    field='ap' if record.startswith('test') else 'normal_fpr';values=[float(r[field]) for r in selected if r['record']==record];assert len(values)==3
    row['per_record'][record]=dict(metric=field,**stats(values))
   row['equal_test_ap']=stats([s.mean(float(r['ap']) for r in selected if r['seed']==str(seed) and r['record'].startswith('test')) for seed in (2021,3021,4021)])
   row['native_timely_52']=[sum(int(r['timely']) for r in selected if r['seed']==str(seed) and r['record'].startswith('test')) for seed in (2021,3021,4021)]
   row['pooled_normal_fpr']=[]
   for seed in (2021,3021,4021):
    normal=[r for r in selected if r['seed']==str(seed) and r['record'].startswith('train')]
    row['pooled_normal_fpr'].append(sum(round(float(r['normal_fpr'])*int(r['normal_points'])) for r in normal)/sum(int(r['normal_points']) for r in normal))
   point_rows.append(row)
   for cadence in ('128','256'):
    selected_report=[r for r in reports if (r['model'],r['score'],r['input'],r['checkpoint_choice'],r['cadence'],r['primary'])==(model,score,view,choice,cadence,'True')]
    row=dict(choice=choice,model=model,score=score,input=view,cadence=int(cadence),report_quantile=.95,per_record={},timely_52=[],pooled_normal_held_fraction=[])
    for seed in (2021,3021,4021):
     row['timely_52'].append(sum(int(r['timely_events']) for r in selected_report if r['seed']==str(seed) and r['record'].startswith('test')))
     normal=[r for r in selected_report if r['seed']==str(seed) and r['record'].startswith('train')]
     row['pooled_normal_held_fraction'].append(sum(int(r['held_alarm_normal_points']) for r in normal)/sum(int(r['normal_points']) for r in normal))
    for record in ('train3','train4'):
     own=[r for r in selected_report if r['record']==record]
     row['per_record'][record]={field:stats([float(r[field]) for r in own]) for field in ('held_alarm_normal_fraction','wholly_false_episodes_per_normal_hour')}
    release_rows.append(row)
print(json.dumps(dict(status='DESCRIPTIVE_SUMMARY',inputs=inputs,seeds=[2021,3021,4021],mean_rule='AP averages the two test records equally within seed, then mean/sample SD over three seeds; per-record summaries retain their own three seeds',normal_pool_rule='Pooled normal FPR/held-alarm fraction weights train3+train4 by supported normal point count within seed',point=point_rows,reports=release_rows,paired=paired),indent=2,allow_nan=False))
