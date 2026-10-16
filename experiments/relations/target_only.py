"""One normal-only pure-target control using the unchanged matched CATCH loop."""
import os
from pathlib import Path
import traceback

import numpy as np
import torch

from common import ROOT, inputs as original_inputs, load_arrays, sha, write_json
import train_catch as runner

HERE = Path(__file__).parent
OUT = ROOT / 'results/relations/target-only-context-2021'
PREFLIGHT = ROOT / 'results/relations/target-only-preflight-2021'


def target_only_inputs(real, noise, mode, record, indices):
    assert mode == 'target-only'
    values = original_inputs(real, noise, 'existing', record, indices)
    values[..., 15:] = 0
    assert np.all(values[..., 15:] == 0)
    return values


def main():
    # These three explicit substitutions define the control. The optimizer,
    # initialization, training/evaluation functions and fixed budget are shared.
    runner.MODES = ['target-only']
    runner.inputs = target_only_inputs
    runner.OUT = OUT
    runner.PREFLIGHT = PREFLIGHT
    PREFLIGHT.mkdir(parents=True, exist_ok=False)
    write_json(PREFLIGHT / 'status.json', {'status': 'RUNNING', 'job_id': os.environ.get('SLURM_JOB_ID')})
    try:
        torch.set_num_threads(4)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        real, noise = load_arrays()
        runner.checks(runner.backbone_config(), real, noise, PREFLIGHT)
        write_json(PREFLIGHT / 'status.json', {'status': 'COMPLETED', 'job_id': os.environ.get('SLURM_JOB_ID')})
        runner.main()
    except Exception:
        write_json(PREFLIGHT / 'adapter_failure.json', {'traceback': traceback.format_exc()})
        raise
    finally:
        for folder in (PREFLIGHT, OUT):
            if folder.exists():
                for name in ('target_only.py', 'TARGET_ONLY_PROTOCOL.md'):
                    (folder / name).write_bytes((HERE / name).read_bytes())
                write_json(folder / 'adapter_manifest.json', {
                    'normal_only': True, 'attack_candidate': False,
                    'adapter_sha256': sha(HERE / 'target_only.py'),
                    'shared_training_source_sha256': sha(HERE / 'train_catch.py'),
                    'scope_addendum_sha256': sha(HERE / 'TARGET_ONLY_PROTOCOL.md')})


if __name__ == '__main__':
    main()
