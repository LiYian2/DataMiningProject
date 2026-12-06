"""One frozen visibility comparison; complete training/calibration before test draws."""
import argparse
import hashlib
import resource
import time
import traceback
from pathlib import Path
import numpy as np
import torch
from support import CONFIG, A2, a2_baselines, sha, array_sha, write, table, metrics, summary, verify_source, commit
from neural import N, build, losses, predict, state_hash, fit_statistics_from, per_channel_scores
from runtime import setup


def data(rep, role, condition):
    return A2.make_normal(rep+N['split_offsets'][role], N['split_sizes'][role], condition).astype(np.float32)


def train(out, rep, condition, arm, fit, validation, statistics, global_deadline):
    tick=time.perf_counter(); folder=out/f'fit-{rep}-{condition}-{arm}'; folder.mkdir()
    deadline=min(tick+N['fit_limit_seconds'],global_deadline)
    torch.cuda.reset_peak_memory_stats()
    model=build(arm,rep,statistics); initial=state_hash(model)
    mask=list(model.core.mask_generator.parameters())
    main=[p for name,p in model.core.named_parameters() if not name.startswith('mask_generator.')]
    optimizer=torch.optim.Adam(main,lr=N['learning_rate'])
    mask_optimizer=torch.optim.Adam(mask,lr=N['mask_learning_rate'])
    batches=len(fit)//N['batch_size']; mask_every=max(1,min(batches//10,100))
    history=[]; best=float('inf'); significant={'all4':float('inf'),'pair01':float('inf')}
    stale={'all4':0,'pair01':0};updates=0;selected=0;stop='max_epochs';order_digest=hashlib.sha256()
    for epoch in range(1,N['max_epochs']+1):
        model.train(); epoch_losses=[]
        order=np.random.default_rng(rep+epoch).permutation(len(fit));order_digest.update(order.tobytes())
        for step,begin in enumerate(range(0,len(fit),N['batch_size'])):
            if time.perf_counter()>=deadline:
                stop='wall_total_limit' if deadline==global_deadline else 'wall_fit_limit';break
            x=torch.from_numpy(fit[order[begin:begin+N['batch_size']]]).to(CONFIG['device'])
            torch.manual_seed(rep+epoch*10000+step)
            optimizer.zero_grad(set_to_none=True)
            output,spectrum,dc=model(x); loss,mse,frequency=losses(model,x,output,spectrum,dc)
            assert torch.isfinite(loss)
            if (step+1)%mask_every==0:
                mask_optimizer.step();mask_optimizer.zero_grad(set_to_none=True)
            loss.backward()
            assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
            optimizer.step();updates+=1
            epoch_losses.append([float(v.detach()) for v in (loss,mse,frequency,dc)])
        if time.perf_counter()>=deadline and history:
            stop='wall_total_limit' if deadline==global_deadline else 'wall_fit_limit'
            break
        prediction,forms=predict(model,validation,rep+500000)
        values={'all4':float(forms['time'].mean()),'pair01':float(np.square((prediction-validation).astype(float)[:,:,:2]).mean())}
        channel_mse=np.square((prediction-validation).astype(float)).mean((0,1))
        if values['all4']<best:
            best=values['all4'];selected=epoch;torch.save(model.state_dict(),folder/'checkpoint.pt')
        for key,value in values.items():
            if value<significant[key]*(1-N['significant_relative_improvement']):
                significant[key]=value;stale[key]=0
            else:stale[key]+=1
        history.append(dict(replicate=rep,condition=condition,arm=arm,epoch=epoch,updates=updates,
            train_loss=float(np.mean(epoch_losses,axis=0)[0]) if epoch_losses else None,
            train_mse=float(np.mean(epoch_losses,axis=0)[1]) if epoch_losses else None,
            validation_mse=values['all4'],validation_pair_mse=values['pair01'],
            **{f'validation_channel{j}_mse':float(channel_mse[j]) for j in range(4)},
            best_validation_mse=best,stale_all4=stale['all4'],stale_pair01=stale['pair01']))
        table(folder/'history.csv',history)
        if epoch%25==0:print(f'TRAIN {rep}/{condition}/{arm} epoch={epoch} val={values} stale={stale} seconds={time.perf_counter()-tick:.1f}',flush=True)
        if stop.startswith('wall_'):break
        if epoch>=N['min_epochs'] and min(stale.values())>=N['plateau_patience']:
            stop='dual_validation_plateau';break
    result=dict(replicate=rep,condition=condition,arm=arm,epochs=len(history),updates=updates,
        selected_epoch=selected,validation_mse=best,stop_reason=stop,initial_state_sha256=initial,
        order_prefix_sha256=order_digest.hexdigest(),checkpoint_sha256=sha(folder/'checkpoint.pt'),
        parameters=sum(p.numel() for p in model.parameters()),seconds=time.perf_counter()-tick,
        device=CONFIG['device'],mask_update_every=mask_every,peak_gpu_allocated_bytes=torch.cuda.max_memory_allocated())
    write(folder/'manifest.json',result)
    print(f'FIT_DONE {rep}/{condition}/{arm} {stop} epoch={len(history)} selected={selected}',flush=True)
    return result


def model_from(out,row,statistics):
    model=build(row['arm'],row['replicate'],statistics)
    model.load_state_dict(torch.load(out/f"fit-{row['replicate']}-{row['condition']}-{row['arm']}/checkpoint.pt",weights_only=True))
    return model


def neural_forms(values,prediction,forms):
    # Descriptive secondary score; it never replaces the frozen all4 primary.
    channels=per_channel_scores(values,prediction)
    return {**forms,'pair_joint':np.asarray(channels['joint'])[:,:2].mean(1)},channels


def execute(out,profile):
    began=time.perf_counter();frozen=verify_source('neural');environment=setup()
    write(out/'environment.json',dict(**environment,source_commit=commit(),source_freeze_sha256=frozen))
    if profile:
        x=A2.make_normal(999,N['batch_size'],'mixed').astype(np.float32);stats=fit_statistics_from(x);measurements=[]
        for arm in N['arms']:
            model=build(arm,999,stats);optimizer=torch.optim.Adam(model.parameters(),lr=N['learning_rate']);tensor=torch.from_numpy(x).cuda()
            torch.cuda.reset_peak_memory_stats()
            for step in range(70):
                if step==20:torch.cuda.synchronize();tick=time.perf_counter()
                optimizer.zero_grad();output,spectrum,dc=model(tensor);loss,_,_=losses(model,tensor,output,spectrum,dc);loss.backward();optimizer.step()
            torch.cuda.synchronize();elapsed=time.perf_counter()-tick
            measurements.append(dict(arm=arm,seconds_per_update=elapsed/50,parameters=sum(p.numel() for p in model.parameters()),peak_gpu_allocated_bytes=torch.cuda.max_memory_allocated()))
        write(out/'profile.json',dict(fixture_seed=999,formal_data_used=False,measurements=measurements,
            rough_max_update_seconds=sum(r['seconds_per_update'] for r in measurements)*16*N['max_epochs']*9))
        return
    training=[];hashes={};deferred=[];statistics={};training_start=time.perf_counter()
    for rep in N['replicates']:
        for condition in N['conditions']:
            fit,validation=data(rep,'fit',condition),data(rep,'validation',condition);cell=f'{rep}-{condition}'
            statistics[cell]=fit_statistics_from(fit)
            for role,values in [('fit',fit),('validation',validation)]:hashes[f'{cell}/{role}']=array_sha(values)
            for arm in N['arms']:
                if time.perf_counter()>=training_start+N['total_training_limit_seconds']-5:
                    deferred.append(dict(replicate=rep,condition=condition,arm=arm,reason='total training cap'));continue
                training.append(train(out,rep,condition,arm,fit,validation,statistics[cell],training_start+N['total_training_limit_seconds']));table(out/'training.csv',training)
            paired=[r for r in training if r['replicate']==rep and r['condition']==condition]
            if paired:assert len({r['initial_state_sha256'] for r in paired})==1
    write(out/'fit_statistics.json',statistics)
    write(out/'training_adequacy.json',dict(expected_fits=18,fits_completed=len(training),plateau_fits=sum(r['stop_reason']=='dual_validation_plateau' for r in training),deferred=deferred))
    # All fitted checkpoints and all normal-only thresholds precede every test draw.
    limits={};threshold_rows=[];classical={};cal_scores={};Baselines=a2_baselines()
    for rep in N['replicates']:
        for condition in N['conditions']:
            cell=f'{rep}-{condition}';calibration=data(rep,'calibration',condition);hashes[f'{cell}/calibration']=array_sha(calibration)
            baseline=Baselines(data(rep,'fit',condition).astype(float),condition);classical[cell]=baseline;baseline.save(out/f'baseline-{cell}.npz')
            forms={method:{'score':v} for method,v in baseline.score(calibration.astype(float)).items()}
            for row in [r for r in training if r['replicate']==rep and r['condition']==condition]:
                model=model_from(out,row,statistics[cell]);prediction,primary=predict(model,calibration,rep+500000)
                forms[row['arm']],_=neural_forms(calibration,prediction,primary)
                hashes[f'{cell}/calibration/{row["arm"]}/prediction']=array_sha(prediction)
            limits[cell]={};cal_scores[cell]={}
            for method,scores in forms.items():
                limits[cell][method]={}
                for form,values in scores.items():
                    threshold=float(np.quantile(values,.95,method='linear'));limits[cell][method][form]=threshold
                    cal_scores[cell][f'calibration/{method}/{form}']=values
                    threshold_rows.append(dict(replicate=rep,condition=condition,method=method,form=form,threshold=threshold,calibration_windows=len(values),calibration_fpr=float((values>threshold).mean())))
    write(out/'limits.json',limits);table(out/'thresholds.csv',threshold_rows)
    write(out/'test_entrance.json',dict(test_generated=False,fits_completed=len(training),threshold_sha256=sha(out/'thresholds.csv'),
        checkpoints={f"fit-{r['replicate']}-{r['condition']}-{r['arm']}/checkpoint.pt":r['checkpoint_sha256'] for r in training}))
    rows=[];channel_rows=[];diagnostics=[];invariance=[];construction=[]
    for rep in N['replicates']:
        for condition in N['conditions']:
            cell=f'{rep}-{condition}';clean=data(rep,'test',condition)
            cases={family:A2.alter(clean.astype(float),family).astype(np.float32) for family in A2.CONFIG['families']}
            raw=dict(cal_scores[cell]);all_scores={}
            for family,values in cases.items():
                hashes[f'{cell}/{family}']=array_sha(values)
                error=float(np.max(abs(abs(np.fft.rfft(values.astype(float),axis=1))-abs(np.fft.rfft(clean.astype(float),axis=1)))))
                assert family=='amplitude2' or error<1e-5
                construction.append(dict(replicate=rep,condition=condition,family=family,max_fft_magnitude_difference=error))
                for method,score in classical[cell].score(values.astype(float)).items():all_scores.setdefault(method,{})[family]={'score':score}
            for row in [r for r in training if r['replicate']==rep and r['condition']==condition]:
                arm=row['arm'];model=model_from(out,row,statistics[cell]);before=state_hash(model);all_scores[arm]={};anchor=None
                for family,values in cases.items():
                    prediction,forms=predict(model,values,rep+500000);forms,channel_forms=neural_forms(values,prediction,forms)
                    all_scores[arm][family]=forms;hashes[f'{cell}/{family}/{arm}/prediction']=array_sha(prediction)
                    for j in range(4):
                        channel_rows.append(dict(replicate=rep,condition=condition,arm=arm,family=family,channel=j,
                            mse=float(channel_forms['time'][:,j].mean()),frequency=float(channel_forms['frequency'][:,j].mean()),joint=float(channel_forms['joint'][:,j].mean())))
                    if family=='clean':anchor=prediction
                    if family=='relation_flip':
                        dx=(values-clean).astype(float);dp=(prediction-anchor).astype(float);norm2=np.square(dx).sum((1,2))
                        diagnostics.append(dict(replicate=rep,condition=condition,arm=arm,prediction_follow_gain=float(((dx*dp).sum((1,2))/norm2).mean()),
                            residual_response_ratio=float(np.sqrt(np.square(dx-dp).sum((1,2))/norm2).mean()),
                            changed_target_prediction_max_difference=float(np.max(abs(prediction[:,:,1]-anchor[:,:,1])))))
                # Trained own-target exclusion test: same RNG, arbitrary own-channel replacement.
                for j in range(4):
                    probe=clean[:32].copy();probe[:,:,j]=3*probe[::-1,:,j]+7
                    p0,_=predict(model,clean[:32],rep+500000);p1,_=predict(model,probe,rep+500000)
                    error=float(np.max(abs(p0[:,:,j]-p1[:,:,j])))
                    if arm=='hidden_fixed':assert error==0
                    invariance.append(dict(replicate=rep,condition=condition,arm=arm,target=j,max_prediction_difference=error,own_target_invariant=error==0))
                assert before==state_hash(model)
            for method,families in all_scores.items():
                for family,forms in families.items():
                    for form,values in forms.items():
                        raw[f'{family}/{method}/{form}']=values
                        rows.append(dict(replicate=rep,condition=condition,method=method,form=form,family=family,
                            **metrics(families['clean'][form],values,limits[cell][method][form],family in A2.CONFIG['anomalous_families'])))
            np.savez_compressed(out/f'scores-{cell}.npz',**raw)
            print(f'EVALUATED {cell}',flush=True)
    table(out/'metrics.csv',rows);table(out/'summary.csv',summary(rows,['condition','method','form','family']))
    table(out/'channel_diagnostics.csv',channel_rows);table(out/'diagnostics.csv',diagnostics);table(out/'target_invariance.csv',invariance);table(out/'construction.csv',construction)
    write(out/'data_prediction_sha256.json',hashes)
    assert frozen==verify_source('neural')
    for r in training:assert sha(out/f"fit-{r['replicate']}-{r['condition']}-{r['arm']}/checkpoint.pt")==r['checkpoint_sha256']
    products={str(p.relative_to(out)):sha(p) for p in sorted(out.rglob('*')) if p.is_file() and p.name!='status.json'}
    write(out/'manifest.json',dict(status='COMPLETED',source_commit=commit(),source_freeze_sha256=frozen,seconds=time.perf_counter()-began,
        fits=len(training),updates=sum(r['updates'] for r in training),hpc_jobs=0,process_peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,output_sha256=products))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);p.add_argument('--profile',action='store_true');args=p.parse_args()
    args.out.mkdir(parents=True,exist_ok=False);write(args.out/'status.json',{'status':'RUNNING'})
    try:execute(args.out.resolve(),args.profile)
    except BaseException:
        write(args.out/'status.json',{'status':'FAILED','traceback':traceback.format_exc()});raise
    write(args.out/'status.json',{'status':'COMPLETED'})
