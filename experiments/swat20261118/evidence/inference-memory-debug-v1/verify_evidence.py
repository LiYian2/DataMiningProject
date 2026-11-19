"""Read the small archived resource originals; never load weights/scalers or SWaT."""
import argparse
import csv
import datetime as dt
from fractions import Fraction
import hashlib
import json
import math
from pathlib import Path

MIB=1024**2;GIB=1024**3


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(path):return json.loads(Path(path).read_text())


def verify(folder,repo):
    originals=[]
    for line in (folder/'remote_sha256.txt').read_text().splitlines():
        digest,name=line.split(maxsplit=1);path=folder/name
        assert path.is_file() and sha(path)==digest,name
        originals.append(dict(path=name,sha256=digest,bytes=path.stat().st_size))
    assert len(originals)==6
    with (folder/'slurm-accounting.psv').open() as stream:jobs=list(csv.DictReader(stream,delimiter='|'))
    assert {row['JobIDRaw'] for row in jobs}=={'14017927','14017927.batch','14017927.extern'}
    assert all(row['State']=='COMPLETED' and row['ExitCode']=='0:0' and row['ElapsedRaw']=='50' and row['AllocCPUS']=='2' for row in jobs)
    main=next(row for row in jobs if row['JobIDRaw']=='14017927')
    assert main['Partition']=='debug' and main['NodeList']=='gpu3-9' and 'gres/gpu:a40=1' in main['AllocTRES']
    assert 'JobState=COMPLETED' in (folder/'slurm-job.txt').read_text()
    script=(folder/'slurm-batch-script.sh').read_text()
    assert 'for profile in score label' in script and '--gres=gpu:a40:1' in script and 'set -euo pipefail' in script
    assert '--profile "$profile"' in script and 'CUDA_VISIBLE_DEVICES=' not in script
    assert (folder/'inference-debug-14017927.err').stat().st_size==0
    formal=read(folder/'formal-container-environment.json')
    assert formal['cuda_context_requested'] is False
    formal_gpus=[]
    for line in formal['nvidia_gpu_metadata'].splitlines():
        index,uuid,name,driver,total,free,util=[value.strip() for value in line.split(',')]
        formal_gpus.append(dict(index=int(index),uuid=uuid,name=name,driver=driver,total_mib=int(total),free_mib=int(free),utilization=int(util)))
    assert len(formal_gpus)==2 and all(row['name']=='NVIDIA A40' and row['driver']=='570.195.03' for row in formal_gpus)
    prior_dir=repo/'experiments/swat20261118/evidence/calibration-v2-gpu-smoke-v1'
    prior_index={row['path']:row for row in read(prior_dir/'MANIFEST.json')['originals']}
    results=[];receipts=[];source_maps=[]
    for profile,sizes,length,patch,stride,weight,mode,count in (
        ('score',[32,15,27],2048,256,32,0,'stable',386727232),
        ('label',[64,56,39],192,32,1,.05,'released',230106816)):
        directory=folder/f'inference-memory-{profile}-debug-v1';receipt=read(directory/'receipt.json');measure=read(directory/'measurements.json')
        assert receipt['status']=='COMPLETED' and receipt['scope']=='synthetic_native_detect_score_resource_probe'
        assert receipt['fixture'] is True and receipt['formal_profile_geometry'] is True and receipt['cpu_geometry_fixture'] is False
        assert receipt['slurm_job_id']=='14017927' and receipt['job'] is None and receipt['profile']==profile and receipt['sampler']==mode
        assert receipt['parameter_count']==count and receipt['actual_batches']==receipt['native_frequency_batches']==3 and receipt['native_calls']==2
        assert receipt['batch_sizes']==sizes and receipt['synthetic_rows']==receipt['output_points']==sum(sizes)*length and receipt['scores_finite'] is True
        assert receipt['real_swat_values_read'] is receipt['training'] is receipt['scientific_result_inference'] is False
        assert receipt['allocator_cap_applied'] is False and measure['native_function_unchanged'] is measure['loader_unmodified'] is True
        assert measure['loader_batches_per_call']==[2,1]
        assert receipt['output_sha256']=={'measurements.json':sha(directory/'measurements.json')}
        expected=[[batch,length,51] for batch in sizes]
        assert [row['shape'] for row in measure['forwards']]==expected
        assert all(row['dtype']=='torch.float32' and row['training'] is False and row['gradients_enabled'] is False for row in measure['forwards'])
        assert all(row['input_shape']==row['output_shape']==shape for row,shape in zip(measure['frequency_calls'],expected))
        config=receipt['formal_config'];assert (config['seq_len'],config['batch_size'],config['c_in'],config['inference_patch_size'],config['inference_patch_stride'],config['score_lambda'])==(length,sizes[0],51,patch,stride,weight)
        for mapping in (receipt['source']['probe_sha256'],receipt['source']['calibration']['sha256']):
            for name,digest in mapping.items():assert sha(repo/name)==digest,name
        source_maps.append(receipt['source']['calibration']['sha256'])
        prior_path=prior_dir/f'{profile}/native/receipt.json';assert sha(prior_path)==prior_index[f'{profile}/native/receipt.json']['sha256']
        prior=read(prior_path);assert prior['formal_config']==config and prior['source']['calibration']['sha256']==source_maps[-1]
        assert measure['scaler_samples']==prior['fit_bounds'][1]-prior['fit_bounds'][0]
        supplied={Path(item['path']).name:item['sha256'] for item in receipt['inputs'] if Path(item['path']).name!='receipt.json'}
        assert supplied=={name:prior['output_sha256'][name] for name in ('best.pt','scaler.pkl','post_training_rng.pt','scaler_parameters.json')}
        env=receipt['environment']
        assert env['hostname']==main['NodeList'] and env['gpu']=='NVIDIA A40' and env['driver_versions']==['575.57.08']
        for key in ('python','numpy','torch','cuda','cudnn','threads'):assert env[key]==formal[key],key
        assert len(env['own_pid_gpu_metadata'])==1
        uuid=env['own_pid_gpu_metadata'][0]['uuid']
        samples=[]
        for row in measure['memory']:
            assert row['nvidia']['pid']==receipt['pid'] and row['nvidia']['error'] is None
            for sample in row['nvidia']['process_samples']:
                assert sample['pid']==receipt['pid'] and sample['gpu_uuid']==uuid
                samples.append(sample['used_memory_mib']*MIB)
        allocated=max(row['peak_allocated_bytes'] for row in measure['memory'])
        reserved=max(row['peak_reserved_bytes'] for row in measure['memory'])
        nvml=max(samples)
        assert allocated==receipt['peak_gpu_allocated_bytes']==measure['peak_allocated_bytes']
        assert reserved==receipt['peak_gpu_reserved_bytes']==measure['peak_reserved_bytes']
        assert nvml==receipt['own_pid_nvml_sample_high_water_bytes']==measure['own_pid_nvml_sample_high_water_bytes']
        reference=max(reserved,nvml);allowance=Fraction(reference)+max(Fraction(GIB),Fraction(reference,4));entry=allowance+2*GIB
        assert measure['suggested_headroom']['measured_process_reference_bytes']==reference
        assert measure['suggested_headroom']['process_allowance_bytes']==math.ceil(allowance)
        assert measure['suggested_headroom']['suggested_min_free_bytes']==math.ceil(entry)
        extra_driver=GIB;operational=math.ceil((entry+extra_driver)/GIB)*1024
        results.append(dict(profile=profile,pid=receipt['pid'],gpu_uuid=uuid,batch_sizes=sizes,sequence_length=length,
            allocated_peak_mib=allocated/MIB,reserved_peak_mib=reserved/MIB,own_pid_nvml_sample_high_water_mib=nvml/MIB,
            formula_entry_mib=float(entry/MIB),additional_driver_reserve_mib=1024,
            entry_with_driver_reserve_mib=math.ceil((entry+extra_driver)/MIB),recommended_operational_min_free_mib=operational,
            native_seconds=receipt['seconds'],observer_inclusive_inference_seconds=receipt['inference_seconds_including_synchronized_observers'],
            receipt_sha256=sha(directory/'receipt.json'),measurements_sha256=sha(directory/'measurements.json')))
        receipts.append(receipt)
    assert source_maps[0]==source_maps[1]
    assert receipts[0]['pid']!=receipts[1]['pid']
    assert dt.datetime.fromisoformat(receipts[0]['ended_utc'])<dt.datetime.fromisoformat(receipts[1]['started_utc'])
    return dict(status='VERIFIED',scope='bounded_inference_resource_evidence',slurm_job_id='14017927',
        slurm_state='COMPLETED',slurm_exit_code='0:0',slurm_allocated_gpu_seconds=50,slurm_allocated_cpu_seconds=100,
        slurm_total_cpu=main['TotalCPU'],node=main['NodeList'],profiles=results,
        runtime=dict(shared={key:formal[key] for key in ('python','numpy','torch','cuda','cudnn','threads')},
            debug_driver='575.57.08',formal_driver='570.195.03',same_gpu_model='NVIDIA A40',
            formal_observed_utc=formal['observed_utc'],formal_gpu_snapshot=formal_gpus),
        native_and_slurm_terminals_verified=True,all_archived_original_hashes_verified=True,all_frozen_source_hashes_verified=True,
        no_bulk_inputs_copied_or_rehashed_in_this_review=True,no_new_swat_array_reads=True,no_queue_mutations=True,
        limitations=['NVML values are synchronized own-PID samples, not continuous-process peaks.',
            'Three synthetic batch shapes do not certify future allocator peaks or all concurrent training phases.',
            'One GiB for driver differences is an explicit conservative scheduling allowance, not an empirically isolated driver effect.',
            'Entry requires a fresh free-memory check, unchanged formal shape/source/precision, and no more than one extra short inference worker per card.',
            'GPU allocation seconds, native receipt seconds and observer-inclusive inference seconds are different quantities; no throughput speedup is claimed.'],
        originals=originals)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--archive',type=Path,required=True);parser.add_argument('--repo',type=Path,required=True)
    args=parser.parse_args();print(json.dumps(verify(args.archive.resolve(),args.repo.resolve()),indent=2))
