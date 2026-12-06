"""Create the source/input ledger without parsing the unseen normal CSV."""
import subprocess
from triage_core import *

if __name__ == '__main__':
    destination = ROOT/'experiments/triage/FREEZE.json'
    assert not destination.exists()
    names = subprocess.check_output(['git','-C',str(ROOT),'ls-files'],text=True).splitlines()
    sources = [n for n in names if n.startswith('experiments/') and n.endswith('.py')]
    sources += [n for n in names if n.startswith('experiments/triage/') and not n.endswith('.py')]
    sources += ['pyproject.toml','uv.lock']
    sources += ['CATCH/'+n for n in subprocess.check_output(['git','-C',str(ROOT/'CATCH'),'ls-files'],text=True).splitlines() if n.endswith('.py')]
    inputs = {name:sha(ROOT/name) for name in input_paths()}
    assert inputs[RAW] == RAW_SHA
    write(destination,dict(source_sha256={n:sha(ROOT/n) for n in sorted(set(sources))},
        input_sha256=inputs,gpu_input_sha256={f'{REF}/checkpoint.pt':CHECKPOINT_SHA,
        f'{REF}/backbone_config.json':sha(ROOT/REF/'backbone_config.json')},
        raw_values_parsed=False,source_commit=subprocess.check_output(['git','-C',str(ROOT),'rev-parse','HEAD'],text=True).strip()))
    print('Frozen source and inputs; train4 values not parsed.')
