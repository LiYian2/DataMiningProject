"""Add a separate freeze for the three-graph diagnostic; preserve GPU confirmation."""
import hashlib
import json
from pathlib import Path
here=Path(__file__).resolve().parent;root=here.parents[1]
files=[here/name for name in ['partner_config.json','partner_adapter.py','partner_train.py','run_partner.py','audit_partner.py','checks_partner.py','PARTNER_PROTOCOL.md','freeze_partner.py']]
for receipt in [here/'FREEZE_neural.json',root/'experiments/relation_followup/FREEZE_partner.json']:
    files.append(receipt);files.extend(root/name for name in json.loads(receipt.read_text())['sha256'])
hashes={str(p.relative_to(root)):hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(set(files))}
(here/'FREEZE_partner.json').write_text(json.dumps({'sha256':hashes},indent=2)+'\n')
print('Frozen',len(hashes),'files; commit before partner execution.')
