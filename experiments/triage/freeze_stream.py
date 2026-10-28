"""Bind the single-cadence screen to existing weights, arrays and committed code."""
import subprocess
from triage_core import *

if __name__=='__main__':
    path=ROOT/'experiments/triage/STREAM_FREEZE.json';assert not path.exists()
    old=read(ROOT/'experiments/triage/FREEZE.json')
    verify(ROOT,old,gpu=True)
    sources=old['source_sha256'].copy()
    for name in ('run_stream.py','freeze_stream.py','stream.sbatch','STREAM_PROTOCOL.md'):
        relative=f'experiments/triage/{name}';sources[relative]=sha(ROOT/relative)
    inputs={**old['input_sha256'],**old['gpu_input_sha256']}
    for name in [f'{CPU}/train4_inputs.npy',f'{CPU}/manifest.json']+[
        f'results/relations/attack-data-2021/{name}' for name in ('test1_real.npy','test2_real.npy','data_manifest.json')]:
        inputs[name]=sha(ROOT/name)
    write(path,dict(source_sha256=sources,input_sha256=inputs,
        source_commit=subprocess.check_output(['git','-C',str(ROOT),'rev-parse','HEAD'],text=True).strip(),
        exploratory=True,new_holdout=False,cadence=128,window=2048,training=False))
    print('Single-cadence source and saved-input hashes frozen.')
