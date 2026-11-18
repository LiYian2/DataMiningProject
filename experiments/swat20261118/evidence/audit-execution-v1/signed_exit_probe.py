"""Read two already-terminal SWaT jobs; no queue or process mutation."""
import datetime
import hashlib
import json
import os
from pathlib import Path
import subprocess
root=Path('/hpc2ssd/JH_DATA/spooler/wchen330/DataMiningProject-redesign-20261118')
base=root/'results/redesign20261118'
names=['swat-bridge-label-strict-current-2021-v1','swat-bridge-label-released-current-3021-v1']
rows=[]
for name in names:
    sp=base/'submissions'/f'{name}.json';jp=base/'jobs'/name/'receipt.json'
    sub=json.loads(sp.read_text());job=json.loads(jp.read_text());env=dict(os.environ,TS_SOCKET=sub['socket'])
    listing=subprocess.check_output(['tsp','-l'],env=env,text=True,timeout=30)
    matches=[line for line in listing.splitlines()[1:] if line.split() and line.split()[0]==str(sub['tsp_id'])]
    assert len(matches)==1
    state=subprocess.check_output(['tsp','-s',str(sub['tsp_id'])],env=env,text=True,timeout=30)
    info=subprocess.check_output(['tsp','-i',str(sub['tsp_id'])],env=env,text=True,timeout=30)
    fields=matches[0].split(maxsplit=5)
    raw=int(fields[3])
    assert fields[1]==state.strip()=='finished'
    assert f'--name {name} ' in matches[0]
    assert raw%256==job['exit_code']%256
    rows.append(dict(name=name,gpu=str(job['gpu']),tsp_id=sub['tsp_id'],socket=sub['socket'],
        wrapper=dict(path=str(jp),sha256=hashlib.sha256(jp.read_bytes()).hexdigest(),status=job['status'],exit_code=job['exit_code']),
        submission=dict(path=str(sp),sha256=hashlib.sha256(sp.read_bytes()).hexdigest()),
        listing_header=listing.splitlines()[0],listing_sha256=hashlib.sha256(listing.encode()).hexdigest(),
        native_tsp_line=matches[0],native_tsp_state=state,native_tsp_info=info,
        native_signed_e_level=raw,normalized_e_level=raw%256,normalized_wrapper_exit=job['exit_code']%256))
print(json.dumps(dict(status='PASSED',scope='two_preserved_swat_bridge_exit_metadata_checks',
    observed_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),rows=rows,
    read_only=True,queue_mutations=False,model_or_array_reads=False),indent=2))
