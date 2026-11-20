"""Read-only, stdlib-only verification of the final SWaT execution archive.

Consumes wrapper metadata and resource observations; never loads model/data arrays.
The complete resource JSONL may be supplied from its separately retained location.
"""
import argparse
import csv
import hashlib
import json
import math
from collections import Counter
from datetime import datetime
from pathlib import Path
from statistics import mean, median


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def require(ok, message):
    if not ok:
        raise ValueError(message)


def stamp(value):
    result = datetime.fromisoformat(value)
    require(result.tzinfo is not None, 'Naive execution timestamp')
    return result.timestamp()


def interval_summary(rows):
    """Independent merged-interval union and start-point peak calculation."""
    spans = sorted((datetime.fromisoformat(r['start']), datetime.fromisoformat(r['end']))
                   for r in rows if r['start'])
    require(all(a.tzinfo is not None and b.tzinfo is not None for a,b in spans), 'Naive execution timestamp')
    require(all(a <= b for a, b in spans), 'Reversed interval')
    spans = [(a, b) for a, b in spans if a != b]
    merged = []
    for a, b in spans:
        if merged and a <= merged[-1][1]:
            merged[-1][1] = max(b, merged[-1][1])
        else:
            merged.append([a, b])
    return dict(peak_concurrent_workers=max((sum(a <= t < b for a, b in spans)
                    for t in {a for a, _ in spans}), default=0),
                interval_union_hours=sum((b-a).total_seconds() for a, b in merged)/3600,
                summed_worker_hours=math.fsum(float(r['seconds']) for r in rows)/3600)


def observations(path):
    data = [json.loads(line) for line in Path(path).read_text().splitlines()]
    times = [stamp(r['utc']) for r in data]
    require(times and all(b > a for a, b in zip(times, times[1:])), 'Non-increasing resource samples')
    gaps = [b-a for a, b in zip(times, times[1:])]
    missing = [dict(after=data[i]['utc'], before=data[i+1]['utc'], seconds=g)
               for i, g in enumerate(gaps) if g > 180]
    devices = {}
    for gpu in ('0', '1'):
        rows = [row for value in data for row in value.get('gpu', []) if row[0] == gpu]
        require(rows, 'Missing device samples')
        memory, util, power = ([float(row[i]) for row in rows] for i in (1, 2, 3))
        devices[gpu] = dict(samples=len(rows), memory_used_mib_max=max(memory),
            memory_used_mib_median=median(memory), utilization_percent_mean_unweighted=mean(util),
            utilization_percent_median=median(util), utilization_percent_max=max(util),
            power_watts_mean_unweighted=mean(power), power_watts_max=max(power))
    return dict(rows=len(data), bytes=Path(path).stat().st_size, sha256=sha(path),
        first_utc=data[0]['utc'], last_utc=data[-1]['utc'], observed_span_hours=(times[-1]-times[0])/3600,
        intended_interval_seconds=90, interval_median_seconds=median(gaps), interval_max_seconds=max(gaps),
        gap_rule='More than twice the intended 90-second sampling interval; no interpolation.',
        gaps_over_180_seconds=missing, observation_errors=[r for r in data if 'observation_error' in r],
        devices=devices, limitations=['Device-wide aggregate samples include other workloads.',
            'Sample maxima are not continuous peaks. Sample means are unweighted observations, not time integrals.',
            'No continuous CPU, cgroup-memory, throttle or power-energy series was collected by this sampler.'])


def verify(folder, resource_log):
    folder = Path(folder)
    manifest = read(folder/'MANIFEST.json')
    for item in manifest['originals']:
        p = folder/item['archive_path']
        require(p.is_file() and p.stat().st_size == item['bytes'] and sha(p) == item['sha256'],
                f'Archive bytes changed: {p}')
    report = read(folder/'execution-complete.json')
    require(report['status'] == 'COMPLETED' and report['closure_run_directly_not_through_tsp'] is True,
            'Closure not completed directly')
    for name, digest in report['output_sha256'].items():
        require(sha(folder/name) == digest, f'Ledger output changed: {name}')
    for role, name in [('calibration_package','calibration-package'), ('calibration_audit','calibration-audit'),
                       ('bridge_summary','bridge-summary'), ('bridge_audit','bridge-audit')]:
        require(sha(folder/f'bindings/{name}.json') == report['packages'][role]['sha256'],
                'Closure final-receipt binding differs')
    rows = list(csv.DictReader((folder/'execution-jobs.csv').open(newline='')))
    require(len({r['name'] for r in rows}) == len(rows), 'Duplicate job names')
    require(dict(Counter(r['status'] for r in rows)) == report['status_counts'], 'Status totals differ')
    indexed = {r['name']: r for r in rows}
    for row in rows:
        name = row['name']; sub = folder/'jobs'/name/'submission.json'
        require(sha(sub) == row['submission_sha256'], 'Submission SHA differs')
        submission = read(sub)
        require(submission['name'] == name and str(submission['gpu']) == row['gpu']
                and int(submission['tsp_id']) == int(row['id']) and submission['socket'] == row['socket']
                and submission['command'] == json.loads(row['command']), 'Submission identity differs')
        if row['status'] == 'CANCELLED_BEFORE_START':
            require(name == 'swat-calibration-label-4021-fit-v1' and not row['start'] and not row['end']
                    and float(row['seconds']) == 0 and not row['receipt_sha256'], 'Invalid pre-start cancellation')
            require(sha(folder/'cancelled-before-start.json') == row['administrative_receipt_sha256'],
                    'Administrative receipt differs')
            continue
        receipt = folder/'jobs'/name/'receipt.json'
        require(sha(receipt) == row['receipt_sha256'], 'Wrapper SHA differs')
        job = read(receipt)
        require(job['name'] == name and job['command'] == submission['command'] and job['threads'] == 2
                and str(job['gpu']) == row['gpu'] and job['status'] == row['status']
                and job['started_utc'] == row['start'] and job['ended_utc'] == row['end']
                and job['seconds'] == float(row['seconds']) and job['exit_code'] == int(row['exit_code']),
                'Wrapper fields differ')
        require((row['status'] == 'COMPLETED') == (int(row['exit_code']) == 0), 'Exit/status mismatch')
        queue = 'cpu' if row['gpu'] == 'cpu' else 'gpu'+row['gpu']
        lines = (folder/f'execution-queue-{queue}.txt').read_text().splitlines()[1:]
        hits = [line for line in lines if line.split(maxsplit=1)[0] == row['id']]
        require(len(hits) == 1, 'Missing/duplicate retained tsp row')
        fields = hits[0].split(maxsplit=5)
        require(fields[1] == row['tsp_state'] == 'finished' and int(fields[3]) == int(row['tsp_exit_code'])
                and int(fields[3]) % 256 == int(row['exit_code']) % 256
                and hashlib.sha256(hits[0].encode()).hexdigest() == row['tsp_line_sha256']
                and f'--name {name} ' in hits[0], 'Signed tsp exit or identity differs')
    actual = {g:interval_summary([r for r in rows if r['gpu'] == g]) for g in ('0', '1', 'cpu')}
    for gpu, result in actual.items():
        for key, value in result.items():
            require(math.isclose(value, report['resources'][gpu][key], rel_tol=1e-12, abs_tol=1e-10),
                    'Independent interval arithmetic differs')
    cal = read(folder/'bindings/calibration-model-freeze.json')
    bridge = read(folder/'bindings/bridge-checkpoint-freeze.json')
    cal_package = read(folder/'bindings/calibration-package.json')
    members = [r for r in cal_package['artifacts'] if r['path'].endswith('/calibration-v2/model_freeze.json')]
    require(len(members) == 1 and members[0]['sha256'] == sha(folder/'bindings/calibration-model-freeze.json'),
            'Calibration model-freeze binding differs')
    require(read(folder/'bindings/bridge-summary.json')['checkpoint_freeze']['sha256']
            == sha(folder/'bindings/bridge-checkpoint-freeze.json'), 'Bridge checkpoint-freeze binding differs')
    calids = {f'calibration-{p}-{s}' for p in ('score','label') for s in (2021,3021,4021)}
    bridgeids = {f'label-{a}-{u}-{s}' for a in ('released','strict') for u in ('released','current') for s in (2021,3021,4021)}
    require(len(cal['cells']) == 6 and {r['id'] for r in cal['cells']} == calids, 'Calibration six-fit registry incomplete')
    require(len(bridge['rows']) == 12 and {r['id'] for r in bridge['rows']} == bridgeids, 'Bridge twelve-identity registry incomplete')
    fresh = []; reused = []
    for cell in cal['cells']:
        name = 'swat-'+cell['id']+'-fit'+('-stable' if cell['mode']=='stable' else '')+'-v2'
        row = indexed[name]
        require(row['status'] == 'COMPLETED', 'Selected calibration fit failed')
        matches = [r for r in cal['members'] if Path(r['path']).parent.name == name and Path(r['path']).name == 'receipt.json']
        require(len(matches) == 1 and matches[0]['sha256'] == row['receipt_sha256'], 'Calibration freeze binds another wrapper')
        argv = json.loads(row['command'])
        require('experiments.swat20261118.calibration_v2' in argv and argv[argv.index('--id')+1] == cell['id'],
                'Selected calibration identity differs')
        fresh.append(dict(module='calibration', id=cell['id'], name=name, mode=cell['mode']))
    for cell in bridge['rows']:
        if cell['reused']:
            require(cell['attention'] == cell['update'] == 'released', 'Wrong bridge reference cell')
            reused.append(dict(id=cell['id'], origin=cell['origin'], new_worker_hours_charged=0))
        else:
            name = Path(cell['outer_job']['path']).parent.name
            require(indexed[name]['status'] == 'COMPLETED' and indexed[name]['receipt_sha256'] == cell['outer_job']['sha256'],
                    'Selected bridge fit differs')
            fresh.append(dict(module='bridge', id=cell['id'], name=name, mode=cell['sampler']))
    require(len(fresh) == 15 and len(reused) == 3, 'Fresh/reused scope differs')
    short_jobs = []
    for stage in ('calibrate','evaluate'):
        entries = [json.loads(line) for line in (folder/f'short-queue-{stage}.jsonl').read_text().splitlines()]
        require(entries[0]['action']=='START' and entries[-1]['action']=='COMPLETE', 'Short-forward journal unfinished')
        admissions = [r for r in entries if r['action']=='THIRD_SHORT_WORKER']
        expected = {f'swat-calibration-{p}-{s}-{stage}-v2' for p in ('score','label') for s in (2021,3021,4021)}
        require(len(admissions)==6 and {r['job'] for r in admissions}==expected, 'Short-forward scope differs')
        for admission in admissions:
            row=indexed[admission['job']]
            require(row['status']=='COMPLETED' and row['id']==admission['id'] and row['gpu']==admission['gpu']
                    and admission['min_free_mib']==10240 and admission['free_mib']>=10240
                    and admission['restored_slots']==2 and len(admission['peers'])==2,
                    'Short-forward identity/admission differs')
            peers=[indexed[name] for name in admission['peers']]
            require(all(p['gpu']==row['gpu'] and stamp(p['start'])<=stamp(row['start'])
                        and stamp(row['end'])<=stamp(p['end']) for p in peers), 'Claimed heavy-fit overlap differs')
            short_jobs.append(row['name'])
    bridge_admission=read(folder/'bridge-evaluation-admission.json')
    require(bridge_admission['checkpoint_freeze_sha256']==sha(folder/'bindings/bridge-checkpoint-freeze.json'),
            'Evaluation admission bound another freeze')
    for gpu, admission in bridge_admission['decisions'].items():
        row=indexed[admission['job']]
        require(row['status']=='COMPLETED' and row['gpu']==gpu and row['id']==admission['id']
                and admission['admitted'] is True and admission['restored_slots']=='2'
                and int(admission['gpu_sample']['memory.free'])>=admission['min_gpu_free_mib']
                and admission['host_available_mib']>=admission['min_host_free_mib'],
                'Bridge evaluation admission identity/headroom differs')
    sample = observations(resource_log)
    sample['first_wrapper_utc']=min(r['start'] for r in rows if r['start'])
    sample['last_wrapper_utc']=max(r['end'] for r in rows if r['end'])
    sample['last_gpu_wrapper_utc']=max(r['end'] for r in rows if r['end'] and r['gpu'] in ('0','1'))
    sample['seconds_before_first_wrapper']=stamp(sample['first_wrapper_utc'])-stamp(sample['first_utc'])
    sample['unobserved_final_wrapper_seconds']=max(0,stamp(sample['last_wrapper_utc'])-stamp(sample['last_utc']))
    sample['unobserved_final_gpu_wrapper_seconds']=max(0,stamp(sample['last_gpu_wrapper_utc'])-stamp(sample['last_utc']))
    retained = read(folder/'retained-remote-files.json')
    require(sample['sha256'] == retained['resource_samples']['sha256']
            and sample['bytes'] == retained['resource_samples']['bytes'], 'Retained resource log differs')
    slurm_rows = list(csv.DictReader((folder/'references/slurm-accounting.psv').open(newline=''), delimiter='|'))
    require(len(slurm_rows) == 3 and {r['JobIDRaw'] for r in slurm_rows} == {'14017927','14017927.batch','14017927.extern'}
            and all(r['State']=='COMPLETED' and r['ExitCode']=='0:0' for r in slurm_rows), 'Slurm terminal records differ')
    allocation = next(r for r in slurm_rows if r['JobIDRaw']=='14017927')
    resources = dict(x.split('=',1) for x in allocation['AllocTRES'].split(','))
    slurm_gpu_seconds = int(allocation['ElapsedRaw'])*int(resources['gres/gpu'])
    require(slurm_gpu_seconds == 50 and int(allocation['CPUTimeRAW']) == 100, 'Slurm allocation accounting differs')
    return dict(status='VERIFIED', scope='execution_metadata_and_sampled_resources',
        source_sha256=sha(__file__), originals_verified=len(manifest['originals']), submission_rows=len(rows),
        executed_wrapper_rows=sum(r['status']!='CANCELLED_BEFORE_START' for r in rows),
        status_counts=report['status_counts'], resources=actual, fresh_fit_identities=fresh,
        gpu_worker_hours_sum=math.fsum(actual[g]['summed_worker_hours'] for g in ('0','1')),
        gpu_active_device_hours_sum=math.fsum(actual[g]['interval_union_hours'] for g in ('0','1')),
        failed_worker_hours_sum=math.fsum(float(r['seconds']) for r in rows if r['status']=='FAILED')/3600,
        historical_reference_identities=reused,
        failed=[dict(name=r['name'],gpu=r['gpu'],exit_code=int(r['exit_code']),seconds=float(r['seconds']))
                for r in rows if r['status']=='FAILED'],
        third_short_forward_jobs=short_jobs, bridge_third_inference_admissions=len(bridge_admission['decisions']),
        resource_samples=sample, model_forward=False, scientific_result_arrays_read=False,
        slurm_probe=dict(job_id='14017927', allocated_gpu_seconds=slurm_gpu_seconds,
                        allocated_cpu_seconds=int(allocation['CPUTimeRAW']),
                        accounting_in_wrapper_csv=False, reference='../inference-memory-debug-v1/slurm-accounting.psv'))


def self_test():
    import tempfile
    base='2026-11-20T00:00:'
    rows=[dict(start=base+'00+00:00',end=base+'10+00:00',seconds=10),
          dict(start=base+'05+00:00',end=base+'15+00:00',seconds=10),
          dict(start=base+'15+00:00',end=base+'20+00:00',seconds=5),
          dict(start='',end='',seconds=0)]
    value=interval_summary(rows)
    require(value['peak_concurrent_workers']==2 and value['interval_union_hours']==20/3600
            and value['summed_worker_hours']==25/3600, 'Overlap/cancellation test failed')
    require(-15 % 256 == 241 and -15 % 256 != 143, 'Signed exit test failed')
    with tempfile.TemporaryDirectory(prefix='swat-execution-resource-fixture-') as temporary:
        p = Path(temporary)/'samples.jsonl'
        points = [dict(utc=t, gpu=[['0',str(m),'50','100'],['1','20','25','50']])
                  for t,m in [('2026-11-20T00:00:00+00:00',10),('2026-11-20T00:01:30+00:00',30),
                              ('2026-11-20T00:05:00+00:00',20)]]
        p.write_text('\n'.join(json.dumps(r) for r in points)+'\n')
        value = observations(p)
        require(value['devices']['0']['memory_used_mib_max'] == 30 and len(value['gaps_over_180_seconds']) == 1,
                'Sample maximum/gap test failed')
        p.write_text(json.dumps(points[1])+'\n'+json.dumps(points[0])+'\n')
        try: observations(p)
        except ValueError: pass
        else: raise ValueError('Reversed resource timestamps were accepted')
    print(json.dumps(dict(status='PASSED', checks=['overlap', 'half_open_tie', 'zero_cancellation', 'signed_exit',
                                                'sample_maximum_and_gap', 'reversed_sample_rejected'])))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--archive',type=Path);p.add_argument('--resource-log',type=Path);p.add_argument('--self-test',action='store_true')
    a=p.parse_args()
    if a.self_test: self_test()
    else:
        require(a.archive and a.resource_log, 'Supply --archive and --resource-log')
        print(json.dumps(verify(a.archive,a.resource_log),indent=2,sort_keys=True,allow_nan=False))
