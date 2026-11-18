from pathlib import Path
import json,datetime,hashlib,subprocess,os,collections,socket
from experiments.redesign20261118 import campaign
r=campaign.OUT
ledger=r/'resource-ledger-v1/receipt.json'
lj=json.loads((r/'jobs/resource-ledger-v1/receipt.json').read_text())
assert lj['status']=='COMPLETED' and lj['exit_code']==0
paths={'main':r/'main-package-receipt.json','enhancement':r/'enhancement-v1/enhancement-package-receipt.json','resource':ledger}
queues={}
for name in ['cpu','gpu0','gpu1']:
 sock=f'/tmp/catch-redesign-20261118-{name}.sock'
 txt=subprocess.check_output(['tsp','-l'],env=dict(os.environ,TS_SOCKET=sock),text=True)
 counts=collections.Counter()
 for line in txt.splitlines():
  fields=line.split()
  if fields and fields[0].isdigit():counts[fields[1]]+=1
 assert not counts.get('running') and not counts.get('queued'),(name,dict(counts))
 queues[name]={'socket':sock,'states':dict(counts),'raw_listing':txt}
value={'status':'COMPLETED','captured_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'hostname':socket.gethostname(),'package_receipts':{k:{'path':str(p),'sha256':hashlib.sha256(p.read_bytes()).hexdigest()} for k,p in paths.items()},'queues':queues,'resource_job_terminal':lj,'resource_job_receipt_sha256':hashlib.sha256((r/'jobs/resource-ledger-v1/receipt.json').read_bytes()).hexdigest(),'scope':'only this campaign dedicated tsp queues; unrelated queues and processes untouched','resource_ledger_snapshot_left_unchanged':True}
p=r/'selection/campaign-terminal-snapshot-v1.json'
assert not p.exists()
campaign.write(p,value)
print(json.dumps({'path':str(p),'sha256':hashlib.sha256(p.read_bytes()).hexdigest(),'queue_states':{k:v['states'] for k,v in queues.items()},'resource_job_seconds':lj['seconds']}))
