"""Read normal outputs only; a PASS permits the existing freeze-attacks byte barrier."""
from datetime import datetime, timezone
from pathlib import Path
import json, math
import numpy as np
from experiments.redesign20261118 import inference_control as c
from experiments.redesign20261118 import data as d

package = (c.OUT / 'inference/all').resolve()
frozen = c.load_package(package)
assert frozen['block'] == 'all' and len(frozen['fits']) == 30
assert frozen['common'] == dict(length=256, batch_size=32, updates=8000, draws=8,
    data_manifest_sha256=frozen['common']['data_manifest_sha256'])
assert not (package / 'attack_freeze.json').exists(), 'This audit must precede first attack authorization'
assert not list((package / 'predictions').glob('**/test*_evaluation_*')), 'Attack outputs predate normal gate'
data_dir = Path(frozen['data_dir'])
manifest = c.read(data_dir / 'manifest.json')
expected_points = sum(end-start for record in ('train1','train2')
    for start,end in d.split_segments(manifest,record,'calibration'))
expected_counts = {'128':857,'256':428}
quantiles = [.9,.95,.975,.99,.995]
identifiers = {row['id'] for row in c.matrix('all')}
case_path = c.OUT / 'CASE_REGISTRY.json'
case_source_path = c.HERE / 'evidence/CASE_REGISTRY.json'
assert c.sha(case_path) == c.sha(case_source_path) == '19ff9eed0e905f83bfdc5ac1007229559eb113de8c044c960bc4d97f3e7a1d1c'
case = c.read(case_path)
assert case['status']=='FROZEN' and case['length']==256
assert all(case[key] is False for key in ('attack_features_read','attack_predictions_read','attack_label_arrays_read'))
assert case['data_manifest_sha256']==frozen['common']['data_manifest_sha256']
c.check_hashes({str(c.HERE/name):value for name,value in case['source_sha256'].items()})
c.check_hashes(case['input_sha256'])

catalogs = {choice:c.read(package/f'catalog-{choice}.json') for choice in ('best','terminal')}
expected_anchors = set()
for choice,catalog in catalogs.items():
    assert catalog['checkpoint_choice']==choice and catalog['length']==256
    assert len(catalog['candidates'])==30 and {row['id'] for row in catalog['candidates']}==identifiers
    for row in catalog['candidates']:
        checkpoint=next(x for x in frozen['fits'] if x['id']==row['id'])['checkpoints'][choice]
        assert row['checkpoint_sha256']==checkpoint['checkpoint_sha256'] and row['checkpoint']==checkpoint['path']
        for record,split in c.NORMAL:
            expected_anchors.add(str(Path(row['prediction_dir'])/f'{record}_{split}_prediction_manifest.json'))

# Authenticate small ledger/native receipts here. The unchanged controller's next
# freeze-attacks stage rehashes every large normal artifact and checkpoint byte.
seen_anchors=set(); task_rows=[]; normal_products={}; calibration_anchors=set(); baseline_count=0
for path in sorted((package/'tasks').glob('*.json')):
    task=c.read(path); kind=task['kind']
    assert kind in ('prediction','baseline-fit','calibration'), f'Unexpected pre-attack task {kind}'
    assert path.stem==task['name'] and task['name']==f"inference-{kind}-{c.digest({k:v for k,v in task.items() if k!='name'})[:20]}"
    assert task['threads']==2 and task['scheduler_slots']==1
    assert all(task['guards'][key]==value for key,value in frozen['source_sha256'].items())
    completion_path=package/'completion'/f"{task['name']}.json"
    completion=c.read(completion_path)
    assert completion['status']=='COMPLETED' and completion['task_sha256']==c.digest(task)
    assert completion['verified_native_terminal_receipt'] is True
    anchor=Path(task['expected']['anchor']); native=c.read(anchor)
    products={row['path']:row['sha256'] for row in completion['artifacts']}
    assert products[str(anchor)]==c.sha(anchor)
    if str(path) in products: assert products[str(path)]==c.sha(path)
    job_path=c.OUT/'jobs'/task['name']/'receipt.json'
    if job_path.exists():
        job=c.read(job_path)
        assert job['status']=='COMPLETED' and job['exit_code']==0 and job['name']==task['name']
        assert job['threads']==2 and str(job['gpu'])==task['gpu']
    else:
        assert kind=='baseline-fit', 'Only the pre-existing baseline cohort may be adopted without a new job'
        assert not (package/'submissions'/f"{task['name']}.json").exists()
    if kind=='prediction':
        assert str(anchor) in expected_anchors and str(anchor) not in seen_anchors
        seen_anchors.add(str(anchor))
        assert native['status']=='COMPLETED' and native['label_arrays_read'] is False
        assert all(native['contract'].get(k)==v for k,v in task['expected']['contract'].items())
        assert native['diagnostics']['R_equals_L_replay']['exact_on_common_support'] is True
        assert {x['mode'] for x in native['artifacts']}=={'offline','R128','R256'}
        for value in native['artifacts']:
            target=str(anchor.parent/value['path'])
            assert products[target]==value['sha256'] and value['points']>0 and value['reports']>0
            normal_products[target]=value['sha256']
        command=task['command']
        for flag,value in (('--draws','8'),('--batch-size','32'),('--window-batch-size','32'),('--threads','2')):
            assert command[command.index(flag)+1]==value
    elif kind=='calibration':
        calibration_anchors.add(str(anchor))
        assert native['attack_performance_read'] is False
    else:
        baseline_count+=1
        assert native['length']==256 and native['attack_performance_read'] is False
        assert len(native['candidates'])==13 and {x['id'] for x in native['candidates']}==c.baseline_ids()
    task_rows.append(dict(name=task['name'],kind=kind,task_sha256=c.sha(path),completion_sha256=c.sha(completion_path),
                          native_anchor=str(anchor),native_sha256=c.sha(anchor),job_sha256=c.sha(job_path) if job_path.exists() else None))
assert seen_anchors==expected_anchors
assert calibration_anchors=={str(package/f'calibration-{choice}.json') for choice in ('best','terminal')}
assert baseline_count==1

summaries=[]
for choice,catalog in catalogs.items():
    cal_path=package/f'calibration-{choice}.json'; cal=c.read(cal_path)
    assert cal['attack_performance_read'] is False and cal['length']==256
    assert cal['data_manifest_sha256']==frozen['common']['data_manifest_sha256'] and cal['catalog_sha256']==c.sha(package/f'catalog-{choice}.json')
    assert set(cal['candidates'])==identifiers
    assert cal['primary']['primary_quantile']==.95 and cal['primary']['minimum_complete_reports']==428
    assert cal['primary']['minimum_nominal_tail_observations']==5 and cal['primary']['independence_claim'] is False
    for candidate in catalog['candidates']:
        ident=candidate['id']; row=cal['candidates'][ident]; prediction=Path(candidate['prediction_dir'])
        assert row['calibration_points']==expected_points
        assert math.isfinite(row['point_threshold']) and row['point_threshold']>=0
        paths=[prediction/f'{record}_calibration_{mode}.npz' for record in ('train1','train2') for mode in ('offline','R128','R256')]
        assert row['input_sha256']=={str(path):normal_products[str(path)] for path in paths}
        assert set(row['reports'])==set(expected_counts)
        sensitivity=row['score_sensitivity']; scales=sensitivity['calibration_rms2']
        assert len(scales)==15 and all(math.isfinite(x) and x>0 for x in scales)
        assert set(sensitivity['thresholds'])=={f'{coordinate}/{form}' for coordinate in ('raw','calibration_rms') for form in ('TIME','FREQ','JOINT')}
        assert all(math.isfinite(x) and x>=0 for x in sensitivity['thresholds'].values())
        for cadence,n in expected_counts.items():
            report=row['reports'][cadence]
            assert report['complete_reports']==n and report['partial_reports']==4
            assert report['partial_policy']=='excluded from fit; same complete-report threshold; nominally unmatched'
            assert report['comparison']=='strict >' and report['quantile_method']=='numpy linear (Hyndman-Fan type 7)'
            assert [x['quantile'] for x in report['operating_points']]==quantiles
            complete_scores=[]; partial_count=0
            for record in ('train1','train2'):
                with np.load(prediction/f'{record}_calibration_R{cadence}.npz',allow_pickle=False) as values:
                    scores=np.asarray(values['score'],dtype=np.float64)
                    complete=np.asarray(values['complete_report'],dtype=bool)
                    assert len(scores)==len(complete) and np.isfinite(scores).all()
                    complete_scores.extend(scores[complete].tolist());partial_count+=int((~complete).sum())
            assert len(complete_scores)==n and partial_count==4
            thresholds=[]
            for point in report['operating_points']:
                threshold=point['threshold']
                assert point['n']==n and math.isfinite(threshold) and threshold>=0
                assert threshold==float(np.quantile(complete_scores,point['quantile'],method='linear'))
                assert point['strict_exceedances']==int(np.count_nonzero(np.asarray(complete_scores)>threshold))
                if point['quantile']==.95: assert point['at_least_five_nominal_tail_observations'] is True
                thresholds.append(dict(quantile=point['quantile'],threshold=threshold))
            summaries.append(dict(checkpoint_choice=choice,id=ident,cadence=int(cadence),complete_reports=n,partial_reports=4,thresholds=thresholds))

print(json.dumps(dict(status='NORMAL_GATE_PASSED',audited_utc=datetime.now(timezone.utc).isoformat(),
    scope='all30_best_and_terminal_normal_only',normal_only=True,attack_performance_read=False,
    label_arrays_read=False,checkpoint_freeze_sha256=c.sha(package/'checkpoint_freeze.json'),
    case_registry_sha256=c.sha(case_path),calibration_sha256={choice:c.sha(package/f'calibration-{choice}.json') for choice in ('best','terminal')},
    catalog_candidate_counts={'best':30,'terminal':30},expected_calibration_points=expected_points,
    expected_complete_reports=expected_counts,partial_reports_per_cadence=4,primary_quantile=.95,
    quantile_grid=quantiles,normal_prediction_tasks=len(seen_anchors),baseline_candidates=13,
    task_receipts=task_rows,thresholds=summaries,
    next_required_byte_barrier='Unmodified inference_control freeze-attacks reauthenticates all large normal artifact and checkpoint hashes before writing attack authorization.'),indent=2,allow_nan=False))
