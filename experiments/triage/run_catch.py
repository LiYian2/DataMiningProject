"""One short A40 inference job on the frozen train4 confirmation; no training."""
import os
import shutil
import signal
import sys
import time
import traceback
from types import SimpleNamespace

from triage_core import *


def stop(signum, frame):
    raise TimeoutError('Fixed 540s GPU budget reached; retain last input and partial output.')


def main():
    out = ROOT/GPU; out.mkdir(parents=True,exist_ok=False)
    began=time.perf_counter(); phase='freeze'; checks=[]; last={}
    signal.signal(signal.SIGALRM,stop); signal.signal(signal.SIGTERM,stop); signal.alarm(540)
    write(out/'status.json',dict(status='RUNNING',job_id=os.environ.get('SLURM_JOB_ID')))
    try:
        frozen=read(ROOT/'experiments/triage/FREEZE.json'); verify(ROOT,frozen,gpu=True)
        cpu=read(ROOT/CPU/'manifest.json')
        assert cpu['status']=='COMPLETED' and read(ROOT/CPU/'status.json')['status']=='COMPLETED'
        assert cpu['freeze_sha256']==sha(ROOT/'experiments/triage/FREEZE.json')
        for name,digest in cpu['output_sha256'].items(): assert sha(ROOT/CPU/name)==digest,name
        shutil.copyfile(ROOT/'experiments/triage/FREEZE.json',out/'freeze.json')
        write(out/'cpu_identity.json',dict(manifest_sha256=sha(ROOT/CPU/'manifest.json'),
            confirmation=read(ROOT/CPU/'confirmation.json'),meaning='CATCH comparator runs regardless of readout outcome.'))
        allocation=os.environ.get('CUDA_VISIBLE_DEVICES')
        import torch
        sys.path.insert(0,str(ROOT/'experiments/evidence_paths'))
        import context_factorial as cf
        sys.path.insert(0,str(ROOT/'experiments/next19'))
        import localization_stress as stress
        # The old helper hides CUDA at import; preserve exactly the Slurm allocation.
        if allocation is None:
            os.environ.pop('CUDA_VISIBLE_DEVICES',None)
        else:
            os.environ['CUDA_VISIBLE_DEVICES']=allocation
        torch.set_num_threads(4)
        torch.backends.cudnn.benchmark=False; torch.backends.cudnn.deterministic=True
        assert torch.cuda.is_available() and 'A40' in torch.cuda.get_device_name(0)
        metadata=read(ROOT/REF/'manifest.json')
        assert metadata['torch_version']==torch.__version__ and metadata['checkpoint_sha256']==CHECKPOINT_SHA
        config=read(ROOT/REF/'backbone_config.json')
        model,initial=cf.initial_model(SimpleNamespace(**config),'frequency')
        assert initial==metadata['initial_state_sha256']
        handles=cf.strict_attention(model)
        model.load_state_dict(torch.load(ROOT/REF/'checkpoint.pt',map_location='cpu',weights_only=True))
        model.eval(); before=cf.state_digest(model)
        flags={n:p.requires_grad for n,p in model.named_parameters()}
        forwards=[]

        def forward(values,record,start,label):
            nonlocal last
            assert values.shape==(WIDTH,50) and values.dtype==np.float32 and np.all(values[:,29:]==0)
            rng=2021+record*100000+start//WIDTH
            cf.seed(rng)
            before_rng=sha_rng()
            last=dict(label=label,record=record,start=start,rng=rng)
            np.save(out/'last_input.npy',values); write(out/'last_forward.json',last)
            with torch.inference_mode():
                x=torch.from_numpy(np.ascontiguousarray(values[None])).cuda()
                output,frequency,dc=model(x)
                assert all(torch.isfinite(v).all() for v in (output,frequency,dc))
                error=np.ascontiguousarray((x-output)[0,:,:15].cpu().numpy(),dtype=np.float32)
            after_rng=sha_rng()
            forwards.append(dict(**last,before_rng=before_rng,after_rng=after_rng))
            return error

        def sha_rng():
            return hashlib.sha256(torch.get_rng_state().numpy().tobytes()+torch.cuda.get_rng_state().cpu().numpy().tobytes()).hexdigest()

        phase='historical_exact_replay'
        for period,record,start in (('validation1',1,198656),('train3',3,0)):
            raw=np.load(ROOT/DATA/f'train{record}_real.npy',mmap_mode='r')
            x=np.array(raw[start:start+WIDTH],dtype=np.float32,order='C');x[:,29:]=0
            error=forward(x,record,start,period)
            expected=np.load(ROOT/REF/f'{period}_residuals.npy',mmap_mode='r')[0]
            np.save(out/f'replay_{period}.npy',error)
            assert np.array_equal(error,expected),period
            checks.append('exact_reference_window/'+period)
        phase='train4_normal'
        data=np.load(ROOT/CPU/'train4_inputs.npy',mmap_mode='r')
        blocks=[]; clean_rng={}
        for start in range(0,len(data),WIDTH):
            blocks.append(forward(np.array(data[start:start+WIDTH],copy=True),4,start,f'normal-{start}'))
            clean_rng[start]=(forwards[-1]['before_rng'],forwards[-1]['after_rng'])
        normal_error=np.stack(blocks); normal_score=error2(normal_error).mean(1)
        np.save(out/'train4_residuals.npy',normal_error); np.save(out/'train4_scores.npy',normal_score)
        threshold=read(ROOT/REF/'thresholds.json')['time']; rms=calibration_rms(ROOT,REF)
        write(out/'normal_burden.json',burden(normal_score>threshold));np.save(out/'calibration_rms2.npy',rms)
        specs=read(ROOT/CPU/'train4_case_specs.json');assert len(specs)==832
        residuals=np.lib.format.open_memmap(out/'case_residuals.npy',mode='w+',dtype=np.float32,shape=(832,WIDTH,15))
        rows=[];phase='train4_stress';doses=[]
        for spec in specs:
            cid,start=spec['case_id'],spec['absolute_start']
            clean=np.array(data[start-HISTORY:start+WIDTH],dtype=np.float32,order='C')
            changed,a,b=stress.intervene(clean,spec)
            error=forward(changed[HISTORY:],4,start,f'case-{cid}');residuals[cid]=error
            assert (forwards[-1]['before_rng'],forwards[-1]['after_rng'])==clean_rng[start]
            a-=HISTORY;b-=HISTORY
            score=error2(error).mean(1);baseline=normal_score[start:start+WIDTH]>threshold
            delta=changed[HISTORY+a:HISTORY+b,:29].astype(np.float64)-clean[HISTORY+a:HISTORY+b,:29].astype(np.float64)
            actual=np.flatnonzero(np.any(delta!=0,axis=0)).tolist()
            nominal=[j for j in spec['nominal_support'] if j<15]
            support=nominal if set(nominal)<=set(actual) else []
            doses.append(dict(case_id=cid,support=actual,total_rms=float(np.sqrt(np.square(delta).sum(1).mean()))))
            for arm,energy in dict(raw=error2(error),calibration_rms=error2(error)/rms).items():
                row=event_metrics(score>threshold,energy,a,b,support,baseline)
                row.update(dataset='train4',model='catch-2021',arm=arm,case_id=cid,
                           family=spec['family'],window=spec['window'],target=spec.get('target'),
                           nominal_support=json.dumps(spec['nominal_support']),actual_support=json.dumps(actual))
                if nominal and not support:
                    for k in (1,2,3,5):
                        for p in ('joint_first','joint_first_all','joint_coverage','joint_all_coverage','oracle_joint','oracle_joint_all'):
                            row[f'{p}{k}']=0.0
                rows.append(row)
        residuals.flush();del residuals
        cpu_doses=read(ROOT/CPU/'train4_realized_doses.json')
        assert [{k:v for k,v in r.items() if k!='dataset'} for r in cpu_doses]==doses
        checks.append('all832_exact_same_interventions_and_paired_rng')
        assert before==cf.state_digest(model) and flags=={n:p.requires_grad for n,p in model.named_parameters()}
        assert all(p.grad is None for p in model.parameters())
        checks.append('unchanged_weights_flags_no_gradients')
        table=pd.DataFrame(rows);table.to_csv(out/'train4_cases.csv',index=False)
        for name,group,keys in (
            ('singles',table[table.family.isin(stress.SINGLE)],['arm']),
            ('by_background',table[table.family.isin(stress.SINGLE)],['arm','window']),
            ('by_family',table[table.family.isin(stress.SINGLE)],['arm','family']),
            ('by_target',table[table.family.isin(stress.SINGLE)],['arm','target']),
            ('pairs',table[table.family=='paired_bias'],['arm']),
            ('context',table[table.family=='context_bias'],['arm'])):
            summarize(group,keys).to_csv(out/f'train4_{name}.csv',index=False)
        write(out/'forward_ledger.json',forwards);write(out/'checks.json',checks)
        verify(ROOT,frozen,gpu=True)
        for handle in handles:handle.remove()
        products={p.name:sha(p) for p in out.iterdir() if p.is_file() and p.name!='status.json'}
        write(out/'manifest.json',dict(status='COMPLETED',output_sha256=products,
            freeze_sha256=sha(ROOT/'experiments/triage/FREEZE.json'),forward_calls=len(forwards),
            seconds=time.perf_counter()-began,peak_cuda_bytes=torch.cuda.max_memory_allocated(),
            training=False,train4_used=True,attack_data_used=False))
        write(out/'status.json',dict(status='COMPLETED',job_id=os.environ.get('SLURM_JOB_ID')))
        print('Frozen CATCH train4 confirmation complete.',flush=True)
    except Exception:
        write(out/'status.json',dict(status='FAILED',phase=phase,last_forward=last,traceback=traceback.format_exc()))
        raise


if __name__=='__main__':
    main()
