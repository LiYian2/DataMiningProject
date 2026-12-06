"""Pin the GPU experiment plus unchanged CPU and upstream dependencies."""
import hashlib
import json
from pathlib import Path
here=Path(__file__).resolve().parent; root=here.parents[1]
files=[here/name for name in ['config.json','support.py','neural.py','runtime.py','run_neural.py','checks.py','audit.py','analyze.py','PROTOCOL.md','freeze.py']]
old=root/'experiments/relation_followup/FREEZE_neural.json'
files += [root/name for name in json.loads(old.read_text())['sha256']]
files += [old]
hashes={str(p.relative_to(root)):hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(set(files))}
(here/'FREEZE_neural.json').write_text(json.dumps({'sha256':hashes},indent=2)+'\n')
print('Frozen',len(hashes),'files; commit before GPU execution.')
