import datetime
import hashlib
import json
from pathlib import Path
import sys
import numpy as np

root=Path(sys.argv[1]).resolve();freeze=root/'results/redesign20261118/official-freeze.json'
v=json.loads(freeze.read_text());cache=v['cache'];folder=Path(cache['path'])
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
assert sha(folder/'manifest.json')==cache['sha256']['manifest.json']
manifest=json.loads((folder/'manifest.json').read_text())
assert manifest['sha256']==cache['raw_sha256'] and manifest['shape']==[944919,51]
result=dict(status='VERIFIED_METADATA_ONLY',utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
    root=str(root),official_freeze_sha256=sha(freeze),cache_manifest_sha256=sha(folder/'manifest.json'),
    raw=dict(path=cache['raw_path'],exists=Path(cache['raw_path']).is_file(),
             bytes=Path(cache['raw_path']).stat().st_size,pinned_sha256=cache['raw_sha256'],rehash_performed=False),
    arrays={},new_model_forward=False,array_values_read=False,queue_changed=False)
assert result['raw']['bytes']==manifest['source_bytes']==976006181
for name in ('features.npy','labels.npy'):
    path=folder/name;array=np.load(path,mmap_mode='r')
    result['arrays'][name]=dict(path=str(path),bytes=path.stat().st_size,shape=list(array.shape),dtype=str(array.dtype),
        pinned_sha256=cache['sha256'][name],bulk_rehash_performed=False)
assert result['arrays']['features.npy']['shape']==[944919,51]
assert result['arrays']['labels.npy']['shape']==[944919]
sources={name:sha(root/name) for name in v['runtime']['official_sources']}
assert sources==v['runtime']['official_sources']
result['official_sources_unchanged']=True
result['normal_rows']=495000;result['test_rows']=449919
print(json.dumps(result,indent=2))
