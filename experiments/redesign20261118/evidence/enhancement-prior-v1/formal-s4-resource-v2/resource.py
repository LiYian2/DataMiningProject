"""Passive aggregate resource receipt; no workload, process commands or project files."""
from datetime import datetime, timezone
from pathlib import Path
import hashlib
import json
import subprocess
import time


def utc():
    return datetime.now(timezone.utc).isoformat()


def cpu_sample():
    root = Path('/sys/fs/cgroup/cpu')
    names = ('cpu.stat', 'cpuacct.usage', 'cpu.cfs_quota_us', 'cpu.cfs_period_us')
    raw = {name: (root/name).read_text() for name in names}
    return {'utc': utc(), 'monotonic': time.monotonic(), 'raw': raw,
            'stat': {key: int(value) for key, value in
                     (line.split() for line in raw['cpu.stat'].splitlines())}}


def gpu_sample():
    command = ['nvidia-smi', '--query-gpu=index,uuid,name,memory.used,memory.total,utilization.gpu,utilization.memory,power.draw,power.limit', '--format=csv,noheader,nounits']
    started = utc()
    result = subprocess.run(command, capture_output=True, text=True, check=True)
    return {'started_utc': started, 'ended_utc': utc(), 'command': command,
            'stdout': result.stdout, 'stderr': result.stderr, 'returncode': result.returncode}


def own_sample():
    result=[]
    root=Path('results/redesign20261118')
    for folder in sorted((root/'secondary/fits').glob('*')):
        if not folder.is_dir():continue
        name='secondary-fit-'+folder.name
        jobpath=root/'jobs'/name/'receipt.json'
        statuspath=folder/'status.json'
        if not jobpath.exists():continue
        job=json.loads(jobpath.read_text())
        status=json.loads(statuspath.read_text()) if statuspath.exists() else {}
        result.append(dict(name=name,gpu=job['gpu'],job_status=job['status'],pid=job['pid'],
            own_wrapper_pid_exists=Path('/proc',str(job['pid'])).exists(),native_status=status.get('status'),
            update=status.get('update',status.get('updates')),started_utc=job['started_utc']))
    return dict(utc=utc(),jobs=result,active_by_gpu={str(g):sum(x['job_status']=='RUNNING' and x['own_wrapper_pid_exists'] and x['gpu']==str(g) for x in result) for g in (0,1)})

start = cpu_sample()
own_start=own_sample()
gpu_start = gpu_sample()
time.sleep(5)
gpu_end = gpu_sample()
own_end=own_sample()
end = cpu_sample()
seconds = end['monotonic']-start['monotonic']
quota = int(end['raw']['cpu.cfs_quota_us'])/int(end['raw']['cpu.cfs_period_us'])
usage = (int(end['raw']['cpuacct.usage'])-int(start['raw']['cpuacct.usage']))/1e9
print(json.dumps({
    'status': 'OBSERVED', 'scope': 'formal_prior_S4_passive_container_aggregate',
    'source_sha256': None,
    'start': start, 'end': end, 'elapsed_seconds': seconds,
    'cpu_quota_cores': quota, 'used_cpu_seconds': usage, 'used_cpu_cores': usage/seconds,
    'throttled_periods': end['stat']['nr_throttled']-start['stat']['nr_throttled'],
    'throttled_seconds': (end['stat']['throttled_time']-start['stat']['throttled_time'])/1e9,
    'gpu_start': gpu_start, 'gpu_end': gpu_end, 'own_start': own_start, 'own_end': own_end,
    'unrelated_process_commands_or_files_read': False,
    'workload_or_performance_probe_added': False,
    'queue_capacity_changed': False,
    'interpretation_limit': 'Bounded passive samples do not establish full-interval utilization or future headroom; OS thread count is not CPU core consumption.'
}, indent=2, allow_nan=False))
