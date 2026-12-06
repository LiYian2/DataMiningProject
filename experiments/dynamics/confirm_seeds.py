"""Adapter: vary only the new branch initialization, keeping the self model fixed."""
import json
from pathlib import Path

import run


def main():
    for seed in (3021,4021):
        run.CONFIG=dict(run.CONFIG,seed=seed)
        run.MODES=('sparse','physical','shuffled')
        run.OUT=run.ROOT/f'results/dynamics/context-seeds/{seed}'
        print(f'Contextual seed {seed}; self checkpoint remains2021',flush=True)
        try:
            run.main()
        finally:
            if run.OUT.is_dir():
                for name in ('confirm_seeds.py','SEED_PROTOCOL.md','confirm_seeds.sbatch'):
                    (run.OUT/name).write_bytes((Path(__file__).parent/name).read_bytes())
                (run.OUT/'adapter.json').write_text(json.dumps(dict(
                    contextual_seed=seed,self_seed=2021,modes=list(run.MODES),
                    adapter_sha256=run.sha(Path(__file__)),
                    protocol_sha256=run.sha(Path(__file__).parent/'SEED_PROTOCOL.md')),
                    indent=2)+'\n')


if __name__=='__main__': main()
