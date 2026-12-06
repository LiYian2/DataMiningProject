"""Fixed-weight CATCH, historical2048 window, report last128 samples at block end."""
import os
import signal
import sys
import time
import traceback
from types import SimpleNamespace
from sklearn.metrics import average_precision_score, precision_recall_fscore_support
from triage_core import *

OUT='results/triage/stream128-v1'
STEP,WARMUP=128,1920
ATTACK='results/relations/attack-data-2021'


def main():
    out=ROOT/OUT;out.mkdir(parents=True,exist_ok=False)
    began=time.perf_counter();phase='freeze';last={};last_input=None;forwards=[]
    write(out/'status.json',dict(status='RUNNING',job_id=os.environ.get('SLURM_JOB_ID')))
    def stop(*args):raise TimeoutError('Fixed540s inference screen; no automatic cadence change.')
    signal.signal(signal.SIGALRM,stop);signal.signal(signal.SIGTERM,stop);signal.alarm(540)
    try:
        frozen=read(ROOT/'experiments/triage/STREAM_FREEZE.json')
        for group in ('source_sha256','input_sha256'):
            for name,digest in frozen[group].items():assert sha(ROOT/name)==digest,name
        write(out/'input_source_freeze.json',frozen)
        import torch
        sys.path.insert(0,str(ROOT/'experiments/evidence_paths'))
        import context_factorial as cf
        torch.set_num_threads(4);torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
        assert torch.cuda.is_available() and 'A40' in torch.cuda.get_device_name(0)
        config=read(ROOT/REF/'backbone_config.json');metadata=read(ROOT/REF/'manifest.json')
        assert torch.__version__==metadata['torch_version']
        model,initial=cf.initial_model(SimpleNamespace(**config),'frequency')
        assert initial==metadata['initial_state_sha256']
        handles=cf.strict_attention(model)
        model.load_state_dict(torch.load(ROOT/REF/'checkpoint.pt',map_location='cpu',weights_only=True))
        model.eval();before=cf.state_digest(model);flags={n:p.requires_grad for n,p in model.named_parameters()}

        def forward(values,record,stop,label,old_rng=None):
            nonlocal last,last_input
            x=np.array(values,dtype=np.float32,order='C');assert x.shape==(WIDTH,50);x[:,29:]=0
            rng=2021+record*100000+stop//STEP if old_rng is None else old_rng
            cf.seed(rng);last=dict(record=record,report_end=stop,rng=rng,label=label)
            last_input=x;np.save(out/'last_input.npy',x);write(out/'last_forward.json',last)
            with torch.inference_mode():
                tensor=torch.from_numpy(x[None]).cuda();pred,freq,dc=model(tensor)
                assert all(torch.isfinite(v).all() for v in (pred,freq,dc))
                error=np.ascontiguousarray((tensor-pred)[0,:,:15].cpu().numpy())
            forwards.append(last.copy());return error

        arrays={r:np.load(ROOT/DATA/f'train{r}_real.npy',mmap_mode='r') for r in (1,2,3)}
        checks=[];phase='old_anchor_replay'
        for period,record,start in (('validation1',1,198656),('train3',3,0)):
            error=forward(arrays[record][start:start+WIDTH],record,start+WIDTH,period,
                          old_rng=2021+record*100000+start//WIDTH)
            expected=np.load(ROOT/REF/f'{period}_residuals.npy',mmap_mode='r')[0]
            np.save(out/f'replay_{period}.npy',error)
            assert np.array_equal(error,expected),period;checks.append('exact_anchor/'+period)

        def infer(values,record,a,b,name):
            assert a>=WARMUP and (b-a)%STEP==0
            errors=[]
            for stop in range(a+STEP,b+1,STEP):
                # Both indices are defined by the clock; no event or label enters.
                start=stop-WIDTH;assert start>=0
                errors.append(forward(values[start:stop],record,stop,name)[-STEP:])
            error=np.concatenate(errors);assert error.shape==(b-a,15)
            np.save(out/f'{name}_residuals.npy',error)
            score=error2(error).mean(1);np.save(out/f'{name}_scores.npy',score)
            assert np.isfinite(score).all();return error,score

        phase='normal_calibration'
        normal={};energies={};normal_rows=[]
        for role,a,b in [('calibration',233472,266240),('validation',198656,231424)]:
            for record in (1,2):
                name=f'{role}{record}';error,score=infer(arrays[record],record,a,b,name)
                normal[name]=score;energies[name]=error2(error)
        threshold=float(np.quantile(np.r_[normal['calibration1'],normal['calibration2']],.99))
        rms=np.concatenate([energies['calibration1'],energies['calibration2']]).mean(0)
        assert np.isfinite(rms).all() and (rms>0).all()
        write(out/'threshold.json',dict(time=threshold,rule='pooled normal calibration q99; strict >',
            scored_points=65536,labels_used=False,train3_train4_used_for_calibration=False))
        np.save(out/'calibration_rms2.npy',rms)
        phase='normal_development'
        for record,values,n in [(3,arrays[3],124928),(4,np.load(ROOT/CPU/'train4_inputs.npy',mmap_mode='r'),196608)]:
            _,score=infer(values,record,WARMUP,n,f'train{record}');normal[f'train{record}']=score
        for name,score in normal.items():normal_rows.append(dict(model='stream128',period=name,**burden(score>threshold)))
        pd.DataFrame(normal_rows).to_csv(out/'normal_burden.csv',index=False)
        phase='test_predictions_before_labels'
        predictions={}
        for record,n in [(1,53248),(2,229376)]:
            values=np.load(ROOT/ATTACK/f'test{record}_real.npy',mmap_mode='r');assert values.shape==(n,50)
            error,score=infer(values,record,WARMUP,n,f'test{record}')
            predictions[record]=(error,score,n)
        write(out/'prediction_status.json',dict(status='BOTH_TEST_PREDICTIONS_SAVED_BEFORE_LABEL_PARSE',
            prediction_sha256={f'test{r}_{kind}.npy':sha(out/f'test{r}_{kind}.npy') for r in (1,2) for kind in ('residuals','scores')}))
        phase='exploratory_evaluation'
        targets=read(ROOT/DATA/'columns.json')['targets']
        eligibility=pd.read_csv(ROOT/'results/context/attack-eligibility/event_eligibility.csv',keep_default_na=False)
        assert len(eligibility)==52 and eligibility.direct_eligible.sum()==13
        old_rms=calibration_rms(ROOT,REF)
        with np.load(ROOT/PILOT/'geometry.npz') as z:loo_rms=z['fit_rms2'].copy()
        metrics=[];event_rows=[];warmup=[]
        for record,(error,score,n) in predictions.items():
            labels=np.load(ROOT/f'results/evidence_paths/ridge-attacks-v1/test{record}_labels.npy').astype(bool)
            old_folder=ROOT/'results/evidence_paths/reference-attacks-v1'
            loo_folder=ROOT/'results/evidence_paths/ridge-attacks-v1'
            old_error=np.load(old_folder/f'reference-2021_test{record}_residuals.npy')
            old_energy=error2(old_error)
            assert np.array_equal(old_energy.mean(1),np.load(old_folder/f'reference-2021-time_test{record}_scores.npy'))
            loo_energy=error2(np.load(loo_folder/f'loo29-ridge_test{record}_residuals.npy'))
            assert np.array_equal(loo_energy.mean(1),np.load(loo_folder/f'loo29-ridge_test{record}_scores.npy'))
            current=np.zeros((n,15));current[WARMUP:]=error2(error)
            arms=[('stream128',current,threshold,rms,STEP),
                  ('offline2048',old_energy,read(ROOT/REF/'thresholds.json')['time'],old_rms,WIDTH),
                  ('loo',loo_energy,read(ROOT/LOO/'thresholds.json')['time'],loo_rms,1)]
            selected=eligibility[eligibility.record==record];rebuilt=np.zeros(n,dtype=bool)
            for event in selected.itertuples(index=False):
                a,b=int(event.start_index),int(event.end_exclusive)
                assert not rebuilt[a:b].any();rebuilt[a:b]=True
                if a<WARMUP:warmup.append(dict(record=record,attack_id=event.attack_id,start=a,end=b,
                    unavailable_points=min(b,WARMUP)-a,fully_unavailable=b<=WARMUP))
            assert np.array_equal(labels,rebuilt)
            for method,energy,limit,scale,cadence in arms:
                score=energy.mean(1);alarm=score>limit;alarm[:WARMUP]=False
                # Disallow unreported earlier residuals from contributing to ranks.
                energy=energy.copy();energy[:WARMUP]=0
                precision,recall,f1,_=precision_recall_fscore_support(labels[WARMUP:],alarm[WARMUP:],average='binary',zero_division=0)
                normal_mask=~labels;normal_mask[:WARMUP]=False
                metrics.append(dict(model=method,record=record,evaluated_points=n-WARMUP,threshold=limit,
                    ap=float(average_precision_score(labels[WARMUP:],score[WARMUP:])),
                    precision=float(precision),recall=float(recall),f1=float(f1),**burden(alarm,normal_mask)))
                for arm,contribution in dict(raw=energy,normal_rms=energy/scale).items():
                    ranking=orders(contribution)
                    for event in selected.itertuples(index=False):
                        a,b=int(event.start_index),int(event.end_exclusive)
                        support=[targets.index(t) for t in event.direct_scored_targets.split(';') if t]
                        row=event_metrics(alarm,contribution,a,b,support,ranking=ranking)
                        first=row['first_alarm_index']
                        available=(first//cadence+1)*cadence-1 if first is not None else None
                        row.update(model=method,arm=arm,record=record,attack_id=event.attack_id,
                            first_alarm_available_index=available,available_before_event_end=available is not None and available<b,
                            joint_first1_before_event_end=bool(support and row['detected'] and row['joint_first1'] and available<b),
                            warmup_unavailable_points=max(0,min(b,WARMUP)-a))
                        event_rows.append(row)
        events=pd.DataFrame(event_rows);events.to_csv(out/'events.csv',index=False)
        pd.DataFrame(metrics).to_csv(out/'point_metrics.csv',index=False);write(out/'warmup_events.json',warmup)
        direct=events[events.eligible];assert direct.groupby(['model','arm']).size().eq(13).all()
        summary=direct.groupby(['model','arm']).agg(eligible_events=('eligible','size'),
            detected=('detected','sum'),joint_first1=('joint_first1','sum'),joint_first3=('joint_first3','sum'),
            joint_first1_before_end=('joint_first1_before_event_end','sum'),joint_coverage1=('joint_coverage1','mean')).reset_index()
        summary.to_csv(out/'localization.csv',index=False)
        detection=events.groupby(['model','arm']).agg(events=('detected','size'),detected=('detected','sum'),
            event_coverage=('event_coverage','mean'),available_before_end=('available_before_event_end','sum')).reset_index()
        detection.to_csv(out/'detection.csv',index=False)
        raw=detection.set_index(['model','arm']);loc=summary.set_index(['model','arm'])
        guards={f'{name}_normal_fpr_le_2pct':bool((normal[name]>threshold).mean()<=.02)
                for name in ('validation1','validation2','train3','train4')}
        guards.update(more_available_events=bool(raw.loc[('stream128','raw'),'available_before_end']>raw.loc[('offline2048','raw'),'available_before_end']),
            raw_joint_first1_nondecreased=bool(loc.loc[('stream128','raw'),'joint_first1']>=loc.loc[('offline2048','raw'),'joint_first1']))
        write(out/'screen.json',dict(candidate='fixed-weight historical-window CATCH,report128',conditions=guards,
            passed=all(guards.values()),exploratory=True,new_holdout=False))
        assert len(forwards)==5686 and before==cf.state_digest(model)
        assert flags=={n:p.requires_grad for n,p in model.named_parameters()} and all(p.grad is None for p in model.parameters())
        checks+=['5686_bounded_forwards','unchanged_weights_flags_no_gradients','all52_events_all13_eligible_retained']
        for group in ('source_sha256','input_sha256'):
            for name,digest in frozen[group].items():assert sha(ROOT/name)==digest,name
        write(out/'checks.json',checks);write(out/'forward_ledger.json',forwards)
        for handle in handles:handle.remove()
        products={p.name:sha(p) for p in out.iterdir() if p.is_file() and p.name!='status.json'}
        write(out/'manifest.json',dict(status='COMPLETED',output_sha256=products,seconds=time.perf_counter()-began,
            forward_calls=len(forwards),peak_cuda_bytes=torch.cuda.max_memory_allocated(),training=False))
        write(out/'status.json',dict(status='COMPLETED',job_id=os.environ.get('SLURM_JOB_ID')))
    except Exception:
        if last_input is not None:np.save(out/'failure_input.npy',last_input)
        write(out/'status.json',dict(status='FAILED',phase=phase,last_forward=last,traceback=traceback.format_exc()));raise


if __name__=='__main__':main()
