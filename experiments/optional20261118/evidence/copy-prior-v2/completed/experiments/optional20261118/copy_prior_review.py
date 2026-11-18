"""Independent, read-only verification of the completed optional copy/prior tables."""
from collections import Counter,defaultdict
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import statistics
parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--package-dir',required=True,type=Path)
parser.add_argument('--out',required=True,type=Path)
parser.add_argument('--job-results-dir',type=Path)
args=parser.parse_args()
P=args.package_dir.resolve();OUT=args.out.resolve()
R=args.job_results_dir.resolve() if args.job_results_dir else P.parents[1]/'redesign20261118'
verified={}
def need(value,message):
    if not value:raise ValueError(message)
def sha(path):
    with Path(path).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def read(path):return json.loads(Path(path).read_text())
def bind(path,expected=None):
    path=Path(path).resolve();actual=sha(path)
    if expected is not None:need(actual==expected,f'SHA differs: {path}')
    if str(path) in verified:need(verified[str(path)]==actual,f'Input changed while reviewing: {path}')
    verified[str(path)]=actual;return path
def rows(path):
    bind(path)
    with Path(path).open() as f:return list(csv.DictReader(f))
def close(a,b,label):need(math.isclose(float(a),float(b),rel_tol=1e-11,abs_tol=1e-12),label)
def truth(value):return value in (True,'True','true','1')
def summary_check(raw,summary,keys):
    grouped=defaultdict(list)
    for row in raw:grouped[tuple(row[k] for k in keys)].append(row)
    seen=set()
    for row in summary:
        key=tuple(row[k] for k in keys);need(key not in seen,'Duplicate summary');seen.add(key)
        items=grouped[key];need(len(items)==3 and {int(x['seed']) for x in items}=={2021,3021,4021},'Not three paired seeds')
        values=[float(x['value']) for x in items]
        close(row['mean'],statistics.mean(values),'Paired mean differs');close(row['sample_sd'],statistics.stdev(values),'Sample SD differs')
        need((int(row['positive']),int(row['zero']),int(row['negative']))==
             (sum(x>0 for x in values),sum(x==0 for x in values),sum(x<0 for x in values)),'Sign counts differ')
    need(seen==set(grouped),'Summary population differs')

need(not OUT.exists(),'Review output already exists; preserve it')
summary_path=P/'summary/receipt.json';summary=read(bind(summary_path))
need(summary.get('status')=='COMPLETED' and summary['new_fits']==18,'Complete 18-fit summary required')
for item in summary['artifacts']:bind(item['path'],item['sha256'])
frozen=read(bind(P/'source_freeze.json',summary['source_freeze_sha256']))
check=read(bind(P/'checkpoint_freeze.json',summary['checkpoint_freeze_sha256']))
attack=read(bind(P/'attack_freeze.json',summary['attack_freeze_sha256']))
calibration=read(bind(P/'calibration_receipt.json',attack['calibration_receipt_sha256']))
need(frozen['status']==check['status']==attack['status']=='FROZEN','Stage freeze state differs')
need(calibration['status']=='COMPLETED' and calibration['normal_only'] is True and calibration['attack_arrays_read'] is False,'Normal calibration contract differs')
for mapping in (frozen['source_sha256'],frozen['binding_sha256'],check['artifacts'],check['catalog_sha256'],calibration['artifacts'],summary['input_sha256']):
    for path,digest in mapping.items():bind(path,digest)
for name in ('main_package','enhancement_package'):bind(frozen[name]['path'],frozen[name]['sha256'])
need(len(check['new_fits'])==18,'Checkpoint freeze does not contain all new fits')
for row in check['new_fits']:
    folder=Path(row['fit_dir']);fit=read(folder/'fit.json');history=read(folder/'history.json')
    need([x['update'] for x in history]==list(range(200,8001,200)) and all(math.isfinite(x['validation_mse']) for x in history),'Incomplete/nonfinite normal history')
    best=min(history,key=lambda x:(x['validation_mse'],x['update']))
    need(fit['best_update']==best['update'] and fit['best_validation_mse']==best['validation_mse'],'Best is not the earliest normal minimum')
    need(row['checkpoints']['best']['checkpoint_sha256']==fit['best_checkpoint_sha256'] and
         row['checkpoints']['terminal']['checkpoint_sha256']==fit['final_checkpoint_sha256'] and
         row['checkpoints']['terminal']['update']==8000,'Selected/terminal identity differs')
    reference=read(Path(row['reference_fit'])/'fit.json')
    need(all(fit[k]==reference[k] for k in ('initial_state_sha256','order_target_chain_sha256','samples','updates','parameters')),'Paired initialization/order/budget differs')
native_jobs={}
for path in sorted((P/'submissions').glob('*.json')):
    submission=read(bind(path));receipt=read(bind(R/'jobs'/submission['name']/'receipt.json'))
    need(receipt['status']=='COMPLETED' and receipt['exit_code']==0 and receipt['threads']==2,'A current-package job is incomplete')
    need(receipt['command']==submission['command'],'Job command differs from submission')
    command=receipt['command']
    if '--freeze' in command:need(Path(command[command.index('--freeze')+1]).resolve()==P/'source_freeze.json','Fit job belongs to another package')
    else:need('--package-dir' in command and Path(command[command.index('--package-dir')+1]).resolve()==P,'Stage job belongs to another package')
    native_jobs[submission['name']]=receipt
need('opt-copyprior-summarize-v2' in native_jobs,'Completed summary job missing')
phase_names={
    'source_freeze':[n for n in native_jobs if n.startswith('opt-copyprior-source-freeze-')],
    'fit':[n for n in native_jobs if n.startswith('opt-copyprior-fit-')],
    'checkpoint_freeze':['opt-copyprior-freeze-checkpoints-v2'],
    'normal':[n for n in native_jobs if n.startswith('opt-copyprior-normal-')],
    'calibration':['opt-copyprior-calibrate-v2'],
    'attack_freeze':['opt-copyprior-freeze-attacks-v2'],
    'attack':[n for n in native_jobs if n.startswith('opt-copyprior-attack-')],
    'evaluate':[n for n in native_jobs if n.startswith('opt-copyprior-evaluate-')],
    'summary':['opt-copyprior-summarize-v2']}
need(len(phase_names['fit'])==18 and len(phase_names['evaluate'])==4,'Native fit/evaluation job identities differ')
need(len(phase_names['source_freeze'])==1,'Unique completed source-freeze job missing')
need(len(phase_names['normal'])==len(phase_names['attack'])>0,'Unique normal/attack worker population differs')
ordered=list(phase_names)
for left,right in zip(ordered,ordered[1:]):
    ended=max(native_jobs[n]['ended_utc'] for n in phase_names[left])
    started=min(native_jobs[n]['started_utc'] for n in phase_names[right])
    need(ended<=started,f'Stage barrier time order differs: {left}->{right}')

point=rows(P/'summary/point_metrics.csv');events=rows(P/'summary/offline_events.csv')
reports=rows(P/'summary/report_metrics.csv');report_events=rows(P/'summary/report_events.csv')
offline_loc=rows(P/'summary/offline_localization.csv');report_loc=rows(P/'summary/report_localization.csv')
need(len(point)==384 and len(events)==96*52 and len(reports)==96*48 and len(report_events)==96*624,'Raw population counts differ')
need(len(offline_loc)==96*26 and len(report_loc)==96*156,'Localization denominators differ')
groups=defaultdict(list)
for row in events:groups[row['block'],row['checkpoint_choice'],row['id']].append(row)
need(len(groups)==96,'Missing candidate/checkpoint event population')
prepared=Path(frozen['data_dir']);data_manifest=read(bind(prepared/'manifest.json',frozen['common']['data_manifest_sha256']))
bind(prepared/'events.csv',data_manifest['array_sha256']['events.csv'])
event_catalog={(r['record'],r['attack_id']):r for r in rows(prepared/'events.csv')}
need(len(event_catalog)==52,'Prepared event catalog differs')
for key,items in groups.items():
    need(len(items)==52 and len({(x['record'],x['attack_id']) for x in items})==52 and sum(truth(x['eligible']) for x in items)==13,'52/13 population differs')
    need({(x['record'],x['attack_id']) for x in items}==set(event_catalog),'An event was replaced or omitted')
for row in [*events,*report_events]:
    event=event_catalog[row['record'],row['attack_id']]
    need(all(row[k]==event[k] for k in ('start_index','end_exclusive','direct_scored_targets')),'Event metadata changed')
    a,b=int(event['start_index']),int(event['end_exclusive'])
    if truth(row['timely']):need(row['first_report']!='' and a<=int(row['first_report'])<b,'A timely release lies outside the event')
    if row.get('detected')=='True':
        need(a<=int(row['first_positive'])<b and int(row['first_report'])>=int(row['first_positive']),'Offline t/q order differs')
for row in reports:
    need(not truth(row['partial_nominal_calibration_matched']),'A partial report was relabeled as calibrated')
    for numerator,denominator,rate in (('positive_reports','reports','positive_report_fraction'),
            ('complete_positive_reports','complete_reports','complete_positive_fraction'),
            ('held_alarm_normal_points','normal_points','held_alarm_normal_fraction'),
            ('new_episodes_during_normal','normal_hours','new_episodes_per_normal_hour')):
        if float(row[denominator])>0:close(row[rate],float(row[numerator])/float(row[denominator]),'Normal burden denominator differs')
    close(row['normal_hours'],int(row['normal_points'])/3600,'Normal exposure differs')
for row in [*offline_loc,*report_loc]:
    support=set(filter(None,row['direct_scored_targets'].split(';')));rank=list(filter(None,row['ranked_targets'].split(';')))
    need(support and support<=set(data_manifest['targets']) and len(rank)==len(set(rank)),'Localization target population differs')
    for k in (1,3,5):
        hits=len(set(rank[:k])&support)
        need(truth(row[f'hit_at_{k}'])==(hits>0),'Localization Hit differs')
        close(row[f'recall_at_{k}'],hits/len(support),'Localization Recall differs')
        need(truth(row[f'timely_hit_at_{k}'])==((hits>0) and truth(row['timely'])),'Timely localization Hit differs')
        close(row[f'timely_recall_at_{k}'],hits/len(support) if truth(row['timely']) else 0,'Timely localization Recall differs')

native_point={}
catalogs={}
raw_tables=('point_metrics','report_metrics','offline_events','report_events','offline_localization','report_localization',
            'score_sensitivity_metrics','score_sensitivity_fixed_time_localization','offline_localization_summary','report_localization_summary')
summary_raw={name:rows(P/'summary'/f'{name}.csv') for name in raw_tables}
for block,count in (('copy',30),('prior',18)):
    for choice in ('best','terminal'):
        catalog=read(bind(P/block/f'catalog-{choice}.json'));catalogs[block,choice]=catalog
        need(len(catalog['candidates'])==count,'Catalog count differs')
        threshold=read(bind(P/block/f'calibration-{choice}.json'))
        need(threshold['primary']['primary_quantile']==.95 and threshold['primary']['minimum_complete_reports']>=100,'Primary report support differs')
        need(set(threshold['candidates'])=={x['id'] for x in catalog['candidates']},'Threshold identity matrix differs')
        for candidate in threshold['candidates'].values():
            need(len(candidate['score_sensitivity']['thresholds'])==6,'Missing independently calibrated scoring coordinate/form')
        proof=read(bind(P/block/f'evaluation-receipt-{choice}.json'))
        need(proof['status']=='COMPLETED' and proof['attack_freeze_sha256']==sha(P/'attack_freeze.json'),'Evaluation proof differs')
        for path,digest in proof['artifacts'].items():bind(path,digest)
        native=read(bind(P/block/f'evaluation-{choice}'/'evaluation_receipt.json'))
        need(native['expected_events']==52 and native['expected_eligible_events']==13,'Native event denominator differs')
        for name,digest in native['table_sha256'].items():bind(P/block/f'evaluation-{choice}'/f'{name}.csv',digest)
        for name in raw_tables:
            originals=rows(P/block/f'evaluation-{choice}'/f'{name}.csv')
            copied=[{k:v for k,v in row.items() if k not in ('block','checkpoint_choice','variant')}
                    for row in summary_raw[name] if row['block']==block and row['checkpoint_choice']==choice]
            need(Counter(json.dumps(row,sort_keys=True) for row in originals)==Counter(json.dumps(row,sort_keys=True) for row in copied),
                 'Summary changed or dropped a native row: '+name)
        for row in rows(P/block/f'evaluation-{choice}'/'point_metrics.csv'):
            native_point[block,choice,row['id'],row['record']]=row
for row in point:
    original=native_point[row['block'],row['checkpoint_choice'],row['id'],row['record']]
    need(all(row[k]==v for k,v in original.items()),'Summary changed a native point metric')

index={(x['block'],x['checkpoint_choice'],x['variant'],x['mask'],int(x['seed']),x['record']):x for x in point}
need(len(index)==384,'Duplicate point identity')
def ap(block,choice,variant,mask,seed,record):return float(index[block,choice,variant,mask,seed,record]['ap'])
def expected(row,record):
    b,c,v,m,s=row['block'],row['checkpoint_choice'],row['variant'],row['mask'],int(row['seed'])
    if b=='prior':
        comparator=statistics.mean(ap(b,c,f'shuffle{k}','frequency',s,record) for k in (19017,19018,19019)) if v=='mean_three_fixed_shuffles' else ap(b,c,v,'frequency',s,record)
        return ap(b,c,'physical','frequency',s,record)-comparator
    def increment(variant,mask):return ap(b,c,'controller',mask,s,record)-ap(b,c,variant,mask,s,record)
    metric=row['metric']
    if metric=='controller_minus_copy':return increment(v,m)
    if metric=='copy_minus_B':return ap(b,c,v,m,s,record)-ap(b,c,'B',m,s,record)
    if metric=='copy_minus_original_copy':return ap(b,c,v,m,s,record)-ap(b,c,'copy_original',m,s,record)
    interaction=increment(v,'frequency')-increment(v,'shared')
    if metric=='mask_interaction':return interaction
    need(metric=='interaction_minus_original','Unknown paired AP contrast')
    return interaction-(increment('copy_original','frequency')-increment('copy_original','shared'))
paired=rows(P/'summary/paired_AP.csv');ap_summary=rows(P/'summary/paired_AP_summary.csv')
for row in paired:
    value=statistics.mean(expected(row,r) for r in ('test1','test2')) if row['record']=='equal_record_mean' else expected(row,row['record'])
    close(row['value'],value,'Independent paired AP difference differs')
summary_check(paired,ap_summary,('block','checkpoint_choice','record','variant','mask','metric'))
for prefix,keys in (
    ('report',('block','checkpoint_choice','record','cadence','threshold_kind','quantile','primary','variant','mask','metric','contrast')),
    ('normal',('block','checkpoint_choice','variant','mask','metric','contrast'))):
    summary_check(rows(P/f'summary/paired_{prefix}_metrics.csv'),rows(P/f'summary/paired_{prefix}_summary.csv'),keys)

# Recompute raw report/normal contrasts from their authenticated source rows,
# rather than accepting a consistently altered difference plus its summary.
normal=rows(P/'summary/normal_diagnostics.csv')
for row in normal:
    candidates={item['id']:item for item in catalogs[row['block'],row['checkpoint_choice']]['candidates']}
    close(row['validation_mse'],candidates[row['id']]['normal_validation_mse'],'Normal MSE differs from frozen catalog')
for prefix,source,keys in (
        ('report',reports,('record','cadence','threshold_kind','quantile','primary')),
        ('normal',normal,())):
    source_index={tuple(row[k] for k in ('block','checkpoint_choice','seed',*keys,'variant','mask')):row for row in source}
    need(len(source_index)==len(source),'Duplicate paired metric source')
    for row in rows(P/f'summary/paired_{prefix}_metrics.csv'):
        identity=tuple(row[k] for k in ('block','checkpoint_choice','seed',*keys))
        metric=row['metric'];variant=row['variant'];mask=row['mask'];contrast=row['contrast']
        def value(v,m='frequency'):return float(source_index[(*identity,v,m)][metric])
        if row['block']=='prior':
            need(contrast=='physical_minus_comparator','Unknown prior metric contrast')
            comparator=statistics.mean(value(f'shuffle{s}') for s in (19017,19018,19019)) if variant=='mean_three_fixed_shuffles' else value(variant)
            difference=value('physical')-comparator
        elif contrast=='controller_minus_copy':difference=value('controller',mask)-value(variant,mask)
        elif contrast=='copy_minus_B':difference=value(variant,mask)-value('B',mask)
        else:
            need(contrast=='mask_interaction','Unknown copy metric contrast')
            difference=(value('controller','frequency')-value(variant,'frequency'))-(value('controller','shared')-value(variant,'shared'))
        close(row['value'],difference,'Independent paired '+prefix+' difference differs')

# Recompute every off-diagonal paired difference from authenticated normal graphs.
matrices={}
for row in normal:
    if row['block']!='prior':continue
    path=Path(row['graph_path']);graph=read(bind(path,summary['input_sha256'][str(path)]))
    matrix=graph['expected_keep_matrix'];need(len(matrix)==29 and all(len(r)==29 for r in matrix),'Normal graph shape differs')
    need(all(matrix[i][i]==1 for i in range(29)),'Normal graph diagonal differs')
    off=[matrix[i][j] for i in range(29) for j in range(29) if i!=j]
    close(statistics.mean(off),row['expected_offdiagonal_density'],'Normal density arithmetic differs')
    matrices[row['checkpoint_choice'],int(row['seed']),row['variant']]=matrix
columns=frozen['specification']['permutations']['19018']['columns'];positions={name:i for i,name in enumerate(columns)}
edges=rows(P/'summary/expected_edge_differences.csv');need(len(edges)==24360,'Incomplete off-diagonal comparisons')
seen=set()
for row in edges:
    c,s,v=row['checkpoint_choice'],int(row['seed']),row['comparator'];i,j=positions[row['query']],positions[row['key']]
    key=(c,s,v,i,j);need(i!=j and key not in seen,'Duplicate/diagonal edge');seen.add(key)
    close(row['expected_keep_difference'],matrices[c,s,'physical'][i][j]-matrices[c,s,v][i][j],'Independent normal edge difference differs')

OUT.mkdir(parents=True)
lines=['# Copy/prior 独立数值复核','',
       f'结论：通过。本次18个新fit、{len(phase_names["normal"])}组去重checkpoint预测、四份评价均完成；所有消费的原生评价/汇总表、fit与checkpoint冻结、源/父包身份已核验SHA。',
       '384行点指标、96×52事件、每身份13个直接目标事件、两种checkpoint、全部seed/记录/阈值完整保留；阶段开始/结束时间满足全部门槛。',
       '独立从原生点指标重算所有配对AP差异，再等权平均两记录；三seed样本SD与符号计数一致。三个置换在每个训练seed内平均，未当作九个独立seed。所有24360条正常边差与认证normal图一致。',
       '', '| Block | Choice | 固定比较 | Mean AP差 | Sample SD | + / 0 / − |', '|---|---|---|---:|---:|---:|']
for row in ap_summary:
    if row['record']=='equal_record_mean' and (row['metric']=='mask_interaction' or row['block']=='prior'):
        lines.append(f'| {row["block"]} | {row["checkpoint_choice"]} | {row["variant"]}: {row["metric"]} | {float(row["mean"]):.9f} | {float(row["sample_sd"]):.9f} | {row["positive"]} / {row["zero"]} / {row["negative"]} |')
lines += ['', '这些是固定集合/置换的敏感性结果。三seed SD不是置信区间；best/terminal分列，零与负结果均保留。copy集合重叠，不是独立来源样本；同λ/边数不保证每种先验的实现密度相同。预期边差不能证明因果图恢复。',
          '此轮在此前结果已知后冻结，不把原有攻击记录重新称为未见验证；人类clean-checkout独立重放仍未由本AI复核替代。',
          '本复核没有新模型forward、重训或阈值选择；批量预测原件继续留在远端。']
(OUT/'INDEPENDENT_REVIEW.md').write_text('\n'.join(lines)+'\n')
result=dict(status='COMPLETED',scope='independent_optional_copy_prior_review',summary_receipt_sha256=sha(summary_path),
    job_results_dir=str(R),
    reviewer_source_sha256=sha(__file__),new_fits=18,unique_new_checkpoints=len(phase_names['normal']),point_rows=len(point),event_rows=len(events),
    localization_denominator_per_identity=13,normal_edge_difference_rows=len(edges),all_stage_time_order_verified=True,
    no_model_forward=True,no_training=True,no_threshold_selection=True,verified_sha256=verified,
    output_sha256={'INDEPENDENT_REVIEW.md':sha(OUT/'INDEPENDENT_REVIEW.md')})
(OUT/'receipt.json').write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps({k:v for k,v in result.items() if k not in ('verified_sha256','output_sha256')},indent=2))
