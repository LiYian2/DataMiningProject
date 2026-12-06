"""Bind saved inputs using existing verified manifests; do not read data arrays."""
import hashlib
import argparse
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]
HERE=Path(__file__).resolve().parent


def read(path): return json.loads(path.read_text())


def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda:stream.read(1024*1024),b''):h.update(block)
    return h.hexdigest()


def input_names():
    names=['results/context/attack-eligibility/event_eligibility.csv',
        'results/relations/normal-data-2021/columns.json',
        'results/next19/localization-pilot-v1/geometry.npz',
        'results/triage/cpu-v2/real_events.csv','results/triage/cpu-v2/train4_inputs.npy',
        'results/triage/cpu-v2/train4_loo_residuals.npy','results/triage/cpu-v2/train4_loo_scores.npy',
        'results/triage/catch-v1/train4_scores.npy',
        'results/triage/diagnosis-v1/all_target_drift.csv',
        'results/triage/diagnosis-v1/normal_eight_blocks.csv']
    for model in ['path-ridge-v1']+[f'reference-{s}-v1' for s in (2021,3021,4021)]:
        base='results/evidence_paths/'+model
        names += [base+'/thresholds.json']+[base+f'/calibration{r}_residuals.npy' for r in (1,2)]
    for record in (1,2):
        names += [f'results/relations/attack-data-2021/test{record}_real.npy',
                  f'results/evidence_paths/ridge-attacks-v1/test{record}_labels.npy']
        names += [f'results/evidence_paths/ridge-attacks-v1/loo29-ridge_test{record}_{kind}.npy' for kind in ('residuals','scores')]
        for seed in (2021,3021,4021):
            names += [f'results/evidence_paths/reference-attacks-v1/reference-{seed}_test{record}_residuals.npy',
                      f'results/evidence_paths/reference-attacks-v1/reference-{seed}-time_test{record}_scores.npy']
    return sorted(names)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,default=HERE/'FREEZE.json')
    output=parser.parse_args().out
    assert not output.exists(), 'Do not replace an existing freeze.'
    known={}
    provenance={}
    for name in ('FREEZE.json','STREAM_FREEZE.json'):
        p=ROOT/'experiments/triage'/name
        frozen=read(p);provenance[str(p.relative_to(ROOT))]=sha(p)
        for key in ('input_sha256','gpu_input_sha256'):
            for path,digest in frozen.get(key,{}).items():
                assert path not in known or known[path]==digest,path
                known[path]=digest
    for name in ('cpu-v2','catch-v1','diagnosis-v1'):
        p=ROOT/'experiments/triage/evidence'/name/'manifest.json'
        manifest=read(p);assert manifest['status']=='COMPLETED'
        provenance[str(p.relative_to(ROOT))]=sha(p)
        for path,digest in manifest['output_sha256'].items():
            full=f'results/triage/{name}/{path}'
            assert full not in known or known[full]==digest,full
            known[full]=digest
    inputs={name:known[name] for name in input_names()}
    companion='experiments/triage/evidence/drift-companion/all_targets_eight_blocks.csv'
    inputs[companion]=sha(ROOT/companion)
    sources={str(p.relative_to(ROOT)):sha(p) for p in sorted(HERE.iterdir())
             if p.name!='FREEZE.json' and p.suffix in ('.py','.md','.sbatch')}
    core='experiments/triage/triage_core.py';sources[core]=sha(ROOT/core)
    result=dict(protocol='inspection_cases-2026-10-31-v1',base_commit='d044cf0c2eb7fef2ecf267be05d65a91d87bbf54',
        frozen_from_existing_manifest_hashes=True,manifest_provenance_sha256=provenance,
        source_sha256=sources,input_sha256=inputs,training=False,model_forwards=0,
        normal_threshold_updates=0,new_holdout=False,seeds=[2021,3021,4021],
        partial_target_events=13,detection_events=52,trailing_samples=64,window=2048,
        case_selection=['earliest eligible: A102','longest eligible: A233'],runtime_budget_seconds=270)
    result['implementation_freeze_file']=output.name
    if output.name=='FREEZE-v2.json':
        result['prior_failed_freeze_sha256']=sha(HERE/'FREEZE.json')
        result['repair_scope']='Matplotlib axis API and exact replay of 17 saved numerical products.'
    output.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print(f'Frozen {len(sources)} sources and {len(inputs)} existing saved inputs; no result arrays read.')


if __name__=='__main__':main()
