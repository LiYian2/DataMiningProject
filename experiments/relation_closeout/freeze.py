"""Freeze bounded closeout matrix and every earlier data/model dependency."""
import hashlib,json
from pathlib import Path
here=Path(__file__).resolve().parent;root=here.parents[1]
files=[here/name for name in ['config.json','data.py','support.py','neural.py','runtime.py','run_neural.py','audit.py','analyze.py','checks.py','check_environment.sh','env-spec.json','COMPUTE_ENV.md','PROTOCOL.md','freeze.py']]
old=root/'experiments/relation_gpu/FREEZE_neural.json';files.append(old)
files.extend(root/name for name in json.loads(old.read_text())['sha256'])
files.extend([root/'experiments/relation_gpu/neural.py',root/'refine-logs/EXPERIMENT_PLAN.md',root/'reports/course/EXTENSION_A_CLOSEOUT_PLAN.md'])
hashes={str(p.relative_to(root)):hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(set(files))}
(here/'FREEZE_neural.json').write_text(json.dumps({'sha256':hashes},indent=2)+'\n')
print('Frozen',len(hashes),'files; commit before execution.')
