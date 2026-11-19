"""Three native detect_score batch shapes on synthetic inputs; no SWaT reads or jobs."""
from __future__ import annotations
import argparse
from contextlib import ExitStack
import hashlib
import inspect
import json
import os
from pathlib import Path
import pickle
import platform
import resource
import subprocess
import sys
import time
from types import SimpleNamespace
import traceback
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import StandardScaler

from . import calibration_common as c
from . import calibration_run as r
from . import calibration_v2 as v2

BATCHES = 3
GIB = 1024**3


def geometry(profile):
    config=c.config_for(profile)
    return dict(batch=config['batch_size'],length=config['seq_len'],channels=config['c_in'],
        inference_patch=config['inference_patch_size'],inference_stride=config['inference_patch_stride'],
        score_lambda=config['score_lambda'],sampler='stable' if profile=='score' else 'released')


def headroom(peak_reserved, process_sample_bytes):
    """Planning allowance, not an allocation guarantee or automatic scheduler."""
    measured=max(peak_reserved,process_sample_bytes or 0)
    process_allowance=measured+max(GIB,.25*measured)
    return dict(measured_process_reference_bytes=measured,
        process_allowance_bytes=int(np.ceil(process_allowance)),
        co_load_margin_bytes=2*GIB,
        suggested_min_free_bytes=int(np.ceil(process_allowance+2*GIB)),
        rule='max(peak_reserved, own-PID NVML sample high-water) + max(1 GiB,25%) + 2 GiB co-load margin',
        limitations='Three fixed batch shapes do not prove a global peak or safe future concurrency. Recheck current free memory and runtime/device compatibility; at most one short inference worker per card.')


def nvidia_query():
    """Retain only this PID's memory rows and its GPU metadata, never other jobs."""
    result=dict(pid=os.getpid(),process_samples=[],gpu_metadata=[],driver_versions=[],error=None)
    try:
        process=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid,gpu_uuid,used_gpu_memory',
            '--format=csv,noheader,nounits'],text=True,timeout=15)
        for line in process.splitlines():
            fields=[part.strip() for part in line.split(',')]
            if len(fields)==3 and fields[0]==str(os.getpid()):
                c.require(fields[2].isdigit(),'NVML own-PID memory unavailable')
                result['process_samples'].append(dict(pid=os.getpid(),gpu_uuid=fields[1],used_memory_mib=int(fields[2])))
        gpu=subprocess.check_output(['nvidia-smi','--query-gpu=uuid,name,driver_version,memory.total',
            '--format=csv,noheader,nounits'],text=True,timeout=15)
        identities={row['gpu_uuid'] for row in result['process_samples']}
        drivers=set()
        for line in gpu.splitlines():
            fields=[part.strip() for part in line.split(',')]
            if len(fields)==4:drivers.add(fields[2])
            if len(fields)==4 and fields[0] in identities:
                result['gpu_metadata'].append(dict(uuid=fields[0],name=fields[1],driver_version=fields[2],total_memory_mib=int(fields[3])))
        result['driver_versions']=sorted(drivers)
    except (OSError,subprocess.SubprocessError,ValueError) as exc:
        result['error']=repr(exc)
    return result


def source_receipt(formal):
    source=c.source_freeze() if formal else dict(sha256=c.source_hashes(),committed=False)
    own={}
    for name in ('calibration_inference_probe.py','calibration_inference_probe_checks.py','calibration_inference_probe.md'):
        path=c.HERE/name;relative=str(path.relative_to(c.ROOT));digest=c.sha(path);own[relative]=digest
        if formal:
            raw=subprocess.check_output(['git','show',f"{source['commit']}:{relative}"],cwd=c.ROOT)
            c.require(hashlib.sha256(raw).hexdigest()==digest,'Commit resource-probe source before GPU execution')
    return dict(calibration=source,probe_sha256=own)


def smoke_inputs(folder,profile):
    folder=folder.resolve();receipt=c.read(folder/'receipt.json')
    c.require(receipt.get('status')=='COMPLETED' and receipt.get('scope')=='synthetic_normal_calibration_v2_training_smoke'
        and receipt.get('fixture') is True and receipt.get('formal_profile_geometry') is True
        and receipt.get('cpu_geometry_fixture') is False and receipt.get('profile')==profile,
        'Requires the completed formal-shape synthetic smoke, not a SWaT fit')
    c.require(receipt['formal_config']==c.config_for(profile) and receipt['sampler']==geometry(profile)['sampler'],
        'Synthetic smoke geometry or sampler differs')
    c.require(receipt['source']['calibration']['sha256']==c.source_hashes(),'Frozen inference dependencies changed since smoke')
    job=c.verify_job(receipt['job'])
    selected={}
    for name in ('best.pt','scaler.pkl','post_training_rng.pt','scaler_parameters.json'):
        path=folder/name;c.require(c.sha(path)==receipt['output_sha256'][name],f'Synthetic smoke input changed: {name}')
        selected[name]=c.descriptor(path)
    c.require(c.read(folder/'scaler_parameters.json')['n_samples']==receipt['fit_bounds'][1]-receipt['fit_bounds'][0],
        'Wrong synthetic fit-only scaler support')
    return receipt,selected,[c.descriptor(folder/'receipt.json'),job,*selected.values()]


def batch_plan(config):
    length,batch=config['seq_len'],config['batch_size']
    calibration_points=c.SPEC['calibration'][1]-c.SPEC['calibration'][0]
    test_points=c.SPEC['test'][1]-c.SPEC['test'][0]
    plan=[batch,(calibration_points//length)%batch,(test_points//length)%batch]
    c.require(all(value>0 for value in plan),'Probe expects the frozen nonempty final-batch sizes')
    return plan


def synthetic(config):
    plan=batch_plan(config);points=sum(plan)*config['seq_len']
    values=np.random.default_rng(20261119).normal(size=(points,config['c_in']))
    values[:,-1]=1.25
    frame=pd.DataFrame(values,columns=[f'normal_{index}' for index in range(config['c_in'])])
    cut=(plan[0]+plan[1])*config['seq_len']
    return [frame.iloc[:cut],frame.iloc[cut:]],hashlib.sha256(values.tobytes()).hexdigest(),plan


def run(args):
    v2.install()
    from experiments.redesign20261118 import official
    from ts_benchmark.utils.random_utils import fix_random_seed
    out=args.out.resolve();c.require(not out.exists(),'Preserve prior probe; use a fresh output directory')
    cpu=args.cpu_fixture;torch.set_num_threads(2)
    c.require(cpu or (torch.cuda.is_available() and torch.cuda.device_count()==1),'Require exactly one allocated CUDA device')
    job=None
    if not cpu:
        if args.job_name:job=c.wrapper_guard(args.job_name,'cuda')
        else:
            c.require(os.environ.get('SLURM_JOB_ID') and os.environ.get('CUDA_VISIBLE_DEVICES'),
                      'Direct invocation requires a Slurm GPU allocation; otherwise use job.py')
            c.require(all(os.environ.get(key)=='2' for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS')),
                      'Direct Slurm invocation requires the two-thread environment')
    source=source_receipt(not cpu);formal=c.config_for(args.profile);config=dict(formal)
    mode=geometry(args.profile)['sampler'];inputs=[];smoke=None;selected=None
    if cpu:
        config.update(seq_len=16,batch_size=2,c_in=3,enc_in=3,dec_in=3,c_out=3,d_model=4,cf_dim=4,d_ff=8,
            e_layers=1,n_heads=2,head_dim=2,patch_size=4,patch_stride=4,inference_patch_size=4,inference_patch_stride=1)
    else:
        c.require(args.smoke_dir is not None,'GPU measurement needs the completed synthetic smoke directory')
        smoke,selected,inputs=smoke_inputs(args.smoke_dir,args.profile)
    frames,input_sha,plan=synthetic(config);out.mkdir(parents=True,exist_ok=False)
    start=time.perf_counter();memory=[];forwards=[];frequency=[]
    receipt=dict(status='RUNNING',scope='synthetic_native_detect_score_resource_probe',fixture=True,
        cpu_geometry_fixture=cpu,formal_profile_geometry=not cpu,profile=args.profile,sampler=mode,
        started_utc=c.utc(),pid=os.getpid(),job=job,slurm_job_id=os.environ.get('SLURM_JOB_ID'),
        source=source,inputs=inputs,formal_config=formal,effective_config=config,batches=BATCHES,
        batch_sizes=plan,native_calls=2,synthetic_rows=sum(len(frame) for frame in frames),synthetic_input_sha256=input_sha,real_swat_values_read=False,
        training=False,scientific_result_inference=False,allocator_cap_applied=False,
        environment=dict(python=sys.version,numpy=np.__version__,torch=torch.__version__,cuda=torch.version.cuda,
            cudnn=None if cpu else torch.backends.cudnn.version(),hostname=platform.node(),threads=torch.get_num_threads(),
            cuda_visible_devices=os.environ.get('CUDA_VISIBLE_DEVICES'),gpu=None if cpu else torch.cuda.get_device_name(0),
            gpu_total_bytes=None if cpu else torch.cuda.get_device_properties(0).total_memory))
    c.write(out/'receipt.json',receipt)
    def snapshot(where):
        if cpu:return
        torch.cuda.synchronize();free,total=torch.cuda.mem_get_info()
        memory.append(dict(where=where,elapsed_seconds=time.perf_counter()-start,
            allocated_bytes=torch.cuda.memory_allocated(),reserved_bytes=torch.cuda.memory_reserved(),
            peak_allocated_bytes=torch.cuda.max_memory_allocated(),peak_reserved_bytes=torch.cuda.max_memory_reserved(),
            device_free_bytes=free,device_total_bytes=total,nvidia=nvidia_query()))
    try:
        with ExitStack() as stack:
            if cpu:
                stack.enter_context(patch.object(torch.cuda,'is_available',return_value=False))
                stack.enter_context(patch.object(torch.cuda,'get_rng_state_all',return_value=[]))
            else:
                torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats();snapshot('before_model')
            fix_random_seed(args.seed)
            module=official.module_for(mode);native_score=module.CATCH.detect_score
            native_source=inspect.getsource(native_score);native_code=native_score.__code__
            owner=module.CATCH(**config)
            owner.model=module.CATCHModel(owner.config).to('cpu' if cpu else 'cuda')
            if cpu:
                state={name:value.detach().cpu().clone() for name,value in owner.model.state_dict().items()}
                owner.scaler=StandardScaler().fit(frames[0].iloc[:32].to_numpy())
            else:
                state=torch.load(c.verify_descriptor(selected['best.pt']),map_location='cpu',weights_only=True)
                c.require(r.tensor_state_finite(state),'Nonfinite synthetic smoke weights')
                with c.verify_descriptor(selected['scaler.pkl']).open('rb') as stream:owner.scaler=pickle.load(stream)
                r.restore_rng(torch.load(c.verify_descriptor(selected['post_training_rng.pt']),map_location='cpu',weights_only=True))
            owner.early_stopping=SimpleNamespace(check_point=state)
            c.require(not hasattr(owner,'optimizer') and not hasattr(owner,'optimizerM'),'Inference probe constructed training optimizers')
            snapshot('model_and_cpu_checkpoint_ready')
            def before_forward(model,args):
                forwards.append(dict(shape=list(args[0].shape),dtype=str(args[0].dtype),training=bool(model.training),
                    gradients_enabled=torch.is_grad_enabled()))
            handle=owner.model.register_forward_pre_hook(before_forward)
            stack.callback(handle.remove)
            native_frequency=module.frequency_criterion
            class ObservedFrequency(native_frequency):
                def forward(self,outputs,batch_y):
                    value=super().forward(outputs,batch_y)
                    frequency.append(dict(input_shape=list(outputs.shape),output_shape=list(value.shape)))
                    snapshot(f'frequency_batch_{len(frequency)}_returned')
                    return value
            stack.enter_context(patch.object(module,'frequency_criterion',ObservedFrequency))
            c.require(owner.detect_score.__func__ is native_score and native_score.__code__ is native_code,
                      'Native scoring function changed')
            inference_start=time.perf_counter()
            pieces=[];loader_counts=[]
            for index,frame in enumerate(frames,1):
                pieces.append(r.native_scores(owner,frame,len(frame)))
                loader_counts.append(len(owner.thre_loader));snapshot(f'native_score_call_{index}_complete')
            scores=np.concatenate(pieces);infer_seconds=time.perf_counter()-inference_start
            shapes=[[batch,config['seq_len'],config['c_in']] for batch in plan]
            c.require(loader_counts==[2,1] and len(forwards)==len(frequency)==BATCHES
                and [row['shape'] for row in forwards]==shapes
                and all(row['dtype']=='torch.float32' and not row['training'] and not row['gradients_enabled'] for row in forwards),
                'Expected exactly one full batch and both frozen tail-batch shapes')
            c.require(all(row['input_shape']==row['output_shape']==shape for row,shape in zip(frequency,shapes)),
                      'Native frequency geometry differs')
            c.require(np.isfinite(scores).all() and len(scores)==sum(len(frame) for frame in frames),'Synthetic native score failed')
            observed=owner.model.mask_generator.forward.__func__.__name__
            c.require(observed==('stable_forward' if mode=='stable' else 'forward'),'Sampler differs from selected profile')
            nvml=[item['used_memory_mib']*1024**2 for row in memory for item in row['nvidia']['process_samples']]
            peak_reserved=None if cpu else torch.cuda.max_memory_reserved()
            peak_allocated=None if cpu else torch.cuda.max_memory_allocated()
            receipt['environment']['driver_versions']=sorted({version for row in memory for version in row['nvidia']['driver_versions']})
            receipt['environment']['own_pid_gpu_metadata']=[item for row in memory for item in row['nvidia']['gpu_metadata']][:1]
            observations=dict(forwards=forwards,frequency_calls=frequency,memory=memory,
                native_detect_score_sha256=hashlib.sha256(native_source.encode()).hexdigest(),native_function_unchanged=True,
                loader_unmodified=True,loader_batches_per_call=loader_counts,weights_source='tiny random CPU fixture' if cpu else selected['best.pt'],
                scaler_samples=int(owner.scaler.n_samples_seen_),
                scaler_role='synthetic smoke scaler, not the formal 297000-point SWaT scaler',
                allocator_note='No empty_cache, allocator cap, autocast, compilation or scoring/loader rewrite.',
                peak_allocated_bytes=peak_allocated,peak_reserved_bytes=peak_reserved,
                own_pid_nvml_sample_high_water_bytes=max(nvml) if nvml else None,
                nvml_note='Synchronized own-PID samples are a lower bound on process high-water; PyTorch peaks cover this process allocator independently of other GPUs/jobs.',
                suggested_headroom=None if cpu else headroom(peak_reserved,max(nvml) if nvml else None))
            c.write(out/'measurements.json',observations)
            receipt.update(status='COMPLETED',ended_utc=c.utc(),seconds=time.perf_counter()-start,
                inference_seconds_including_synchronized_observers=infer_seconds,
                parameter_count=sum(p.numel() for p in owner.model.parameters()),actual_batches=len(forwards),
                native_frequency_batches=len(frequency),output_points=len(scores),scores_finite=True,
                synthetic_score_sha256=hashlib.sha256(scores.tobytes()).hexdigest(),
                peak_gpu_allocated_bytes=peak_allocated,peak_gpu_reserved_bytes=peak_reserved,
                own_pid_nvml_sample_high_water_bytes=max(nvml) if nvml else None,
                peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                interpretation='Bounded shape/resource measurement; no model quality, global peak or concurrency guarantee.')
    except BaseException as exc:
        receipt.update(status='FAILED',ended_utc=c.utc(),seconds=time.perf_counter()-start,error=repr(exc),traceback=traceback.format_exc())
        c.write(out/'partial_measurements.json',dict(memory=memory,forwards=forwards,frequency_calls=frequency))
        raise
    finally:
        receipt['output_sha256']=c.outputs(out);c.write(out/'receipt.json',receipt)
    return dict(receipt=c.descriptor(out/'receipt.json'),status=receipt['status'],profile=args.profile,
        peak_allocated_bytes=receipt['peak_gpu_allocated_bytes'],peak_reserved_bytes=receipt['peak_gpu_reserved_bytes'])


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--profile',choices=('score','label'),required=True);parser.add_argument('--smoke-dir',type=Path)
    parser.add_argument('--out',type=Path,required=True);parser.add_argument('--job-name')
    parser.add_argument('--threads',type=int,choices=(2,),default=2);parser.add_argument('--seed',type=int,default=2021)
    parser.add_argument('--cpu-fixture',action='store_true')
    print(json.dumps(run(parser.parse_args()),indent=2,allow_nan=False))


if __name__=='__main__':main()
