"""Preserved diagnostic for failed13120495; no training or threshold changes."""
import json
from pathlib import Path
import sys

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT/'experiments/relations'))
from common import DATA, SPLITS, load_arrays, period_segments, sha, write_json
from diagnose_gdn import SelfOnlyGDN
from train_gdn import residuals
from run import preflight


def main():
    out = ROOT/'results/dynamics/replay-diagnosis-2021'
    out.mkdir(parents=True, exist_ok=False)
    (out/'replay_diagnosis.py').write_bytes(Path(__file__).read_bytes())
    torch.set_num_threads(4)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    real, _ = load_arrays()
    arrays = {r:torch.from_numpy(np.array(real[r], order='C')).cuda() for r in (1,2,3)}
    source = ROOT/'results/relations/gdn-diagnosis-2021'
    manifest = json.loads((source/'manifest.json').read_text())
    info = dict(checkpoint_sha=sha(source/'checkpoint.pt'), expected_checkpoint_sha=manifest['checkpoint_sha256'],
                data_manifest_sha=sha(DATA/'manifest.json'), gpu=torch.cuda.get_device_name(0),
                torch=torch.__version__, precision=torch.get_float32_matmul_precision(),
                matmul_tf32=torch.backends.cuda.matmul.allow_tf32, cudnn_tf32=torch.backends.cudnn.allow_tf32,
                sources={name:dict(current=sha(ROOT/'experiments/relations'/name),saved=sha(source/name))
                         for name in ('diagnose_gdn.py','train_gdn.py','gdn_model.py')})
    write_json(out/'environment.json', info)
    columns = json.loads((DATA/'columns.json').read_text())['all']
    rows = []
    for freeze, check in [(False,False),(True,False),(True,True),(False,True)]:
        net = SelfOnlyGDN().cuda()
        net.load_state_dict(torch.load(source/'checkpoint.pt',weights_only=True,map_location='cuda'))
        net.eval()
        if freeze: net.requires_grad_(False)
        if check: preflight(net,arrays[1],columns)
        for role,r,a,b in period_segments(real):
            current = residuals(net,arrays[r],max(a,5),b)
            saved = np.load(source/f'self-only/{role}_residuals.npy')
            diff = np.abs(current.astype(float)-saved)
            row = dict(frozen=freeze,preflight=check,role=role,max_abs=float(diff.max()),
                       different=int(np.count_nonzero(diff)),shape=list(current.shape),
                       current_mse=float(np.square(current.astype(float)).mean()),
                       saved_mse=float(np.square(saved.astype(float)).mean()))
            rows.append(row)
            if role == 'validation1': np.save(out/f'val1-frozen{freeze}-preflight{check}.npy',current)
        print(rows[-5:],flush=True)
        write_json(out/'replay.json',rows)
    write_json(out/'status.json',dict(status='COMPLETED',training=False))


if __name__ == '__main__': main()
