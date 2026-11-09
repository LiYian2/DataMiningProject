"""Bounded sign-by-size closeout matrix; exactly18 planned fits and no automatic extension."""
import argparse
import hashlib
import os
import platform
import resource
import time
import traceback
from pathlib import Path
import numpy as np
import torch
from support import CONFIG, A2, a2_baselines, sha, array_sha, write, table, metrics, summary, verify_source, commit
from neural import N, build, losses, predict, state_hash
from runtime import setup


def data(rep, role, condition):
    return A2.make_normal(rep+N['split_offsets'][role], N['split_sizes'][role], condition).astype(np.float32)


def train(out, rep, condition, arm, fit, validation):
    tick = time.perf_counter(); folder = out/f'fit-{rep}-{condition}-{arm}'; folder.mkdir()
    torch.cuda.reset_peak_memory_stats()
    model = build(arm, rep); initial = state_hash(model)
    mask = list(model.mask_generator.parameters())
    main = [p for name, p in model.named_parameters() if not name.startswith('mask_generator.')]
    optimizer = torch.optim.Adam(main, lr=N['learning_rate'])
    mask_optimizer = torch.optim.Adam(mask, lr=N['mask_learning_rate'])
    batches = len(fit)//N['batch_size']; mask_every = max(1, min(batches//10, 100))
    history = []; best = significant = float('inf'); stale = 0; updates = 0
    selected = 0; stop = 'max_epochs'; order_digest = hashlib.sha256()
    for epoch in range(1, N['max_epochs']+1):
        model.train(); epoch_losses = []
        order = np.random.default_rng(rep+epoch).permutation(len(fit))
        order_digest.update(order.tobytes())
        for step, begin in enumerate(range(0, len(fit), N['batch_size'])):
            if time.perf_counter()-tick > N['fit_limit_seconds']:
                stop = 'wall_fit_limit'; break
            x = torch.from_numpy(fit[order[begin:begin+N['batch_size']]]).to(CONFIG['device'])
            torch.manual_seed(rep+epoch*10000+step)
            optimizer.zero_grad(set_to_none=True)
            output, spectrum, dc = model(x)
            loss, mse, frequency = losses(model, x, output, spectrum, dc)
            assert torch.isfinite(loss)
            if (step+1) % mask_every == 0:
                mask_optimizer.step(); mask_optimizer.zero_grad(set_to_none=True)
            loss.backward()
            assert torch.stack([torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None]).all()
            optimizer.step(); updates += 1
            epoch_losses.append(torch.stack([v.detach() for v in (loss, mse, frequency, dc)]).cpu().tolist())
        _, forms = predict(model, validation, rep+500000)
        value = float(forms['time'].mean())
        if value < best:
            best, selected = value, epoch
            torch.save(model.state_dict(), folder/'checkpoint.pt')
        if value < significant*(1-N['significant_relative_improvement']):
            significant = value; stale = 0
        else: stale += 1
        row = dict(replicate=rep, condition=condition, arm=arm, epoch=epoch, updates=updates,
            train_loss=float(np.mean(epoch_losses, axis=0)[0]) if epoch_losses else None,
            train_mse=float(np.mean(epoch_losses, axis=0)[1]) if epoch_losses else None,
            validation_mse=value, best_validation_mse=best, stale_epochs=stale)
        history.append(row); table(folder/'history.csv', history)
        if epoch % 25 == 0:
            print(f'TRAIN {condition}/{arm} epoch={epoch} val={value:.6g} seconds={time.perf_counter()-tick:.1f}', flush=True)
        if stop == 'wall_fit_limit': break
        if epoch >= N['min_epochs'] and stale >= N['plateau_patience']:
            stop = 'validation_plateau'; break
    result = dict(replicate=rep, condition=condition, arm=arm, epochs=len(history), updates=updates,
        selected_epoch=selected, validation_mse=best, stop_reason=stop, initial_state_sha256=initial,
        order_prefix_sha256=order_digest.hexdigest(), checkpoint_sha256=sha(folder/'checkpoint.pt'),
        parameters=sum(p.numel() for p in model.parameters()), seconds=time.perf_counter()-tick,
        device=CONFIG['device'], mask_update_every=mask_every, peak_gpu_allocated_bytes=torch.cuda.max_memory_allocated())
    write(folder/'manifest.json', result)
    print(f'FIT_DONE {condition}/{arm} {stop} epoch={len(history)} selected={selected}', flush=True)
    return result


def execute(out, profile):
    began = time.perf_counter(); frozen = verify_source('neural')
    environment = setup()
    write(out/'environment.json', dict(**environment, source_commit=commit(), source_freeze_sha256=frozen))
    if profile:
        measurements=[]
        for arm in N['arms']:
            x=torch.from_numpy(A2.make_normal(999,N['batch_size'],'mixed').astype(np.float32)).to(CONFIG['device'])
            model=build(arm,999); optimizer=torch.optim.Adam(model.parameters(),lr=N['learning_rate'])
            torch.cuda.reset_peak_memory_stats()
            for step in range(70):
                if step==20: torch.cuda.synchronize();tick=time.perf_counter()
                optimizer.zero_grad();output,spectrum,dc=model(x)
                loss,_,_=losses(model,x,output,spectrum,dc);loss.backward();optimizer.step()
            torch.cuda.synchronize();elapsed=time.perf_counter()-tick
            measurements.append(dict(arm=arm,seconds_per_update=elapsed/50,
                parameters=sum(p.numel() for p in model.parameters()),peak_gpu_allocated_bytes=torch.cuda.max_memory_allocated()))
        write(out/'profile.json',dict(fixture_seed=999,warmup_updates=20,measured_updates=50,
            measurements=measurements,rough_max_training_seconds_18fits=sum(r['seconds_per_update'] for r in measurements)*16*N['max_epochs']*9,
            formal_data_used=False))
        return
    training = []; data_hashes = {}; deferred = []; training_start = time.perf_counter()
    for rep in N['replicates']:
        for condition in N['conditions']:
            fit, validation = data(rep, 'fit', condition), data(rep, 'validation', condition)
            for role, values in [('fit', fit), ('validation', validation)]: data_hashes[f'{rep}/{condition}/{role}'] = array_sha(values)
            for arm in N['arms']:
                if time.perf_counter()-training_start > N['total_training_limit_seconds']:
                    deferred.append(dict(replicate=rep, condition=condition, arm=arm, reason='GPU total training budget')); continue
                training.append(train(out, rep, condition, arm, fit, validation)); table(out/'training.csv', training)
    for rep in N['replicates']:
        for arm in N['arms']:
            paired = [r for r in training if r['replicate']==rep and r['arm']==arm]
            if paired: assert len({r['initial_state_sha256'] for r in paired}) == 1
    write(out/'training_adequacy.json', dict(fits_completed=len(training), expected_fits=18,
        plateau_fits=sum(r['stop_reason']=='validation_plateau' for r in training), deferred=deferred,
        interpretation='Normal validation plateau is an operational criterion, not proof of a global optimum; three paired draws/fits on a single GPU backend.'))
    # Freeze every fit and normal threshold before any test record is generated.
    limits = {}; threshold_rows = []; classical = {}; cal_scores = {}
    Baselines = a2_baselines()
    for rep in N['replicates']:
        for condition in N['conditions']:
            cell = f'{rep}-{condition}'; calibration = data(rep, 'calibration', condition)
            data_hashes[f'{rep}/{condition}/calibration'] = array_sha(calibration)
            baseline = Baselines(data(rep, 'fit', condition).astype(float), condition)
            classical[cell] = baseline; baseline.save(out/f'baseline-{cell}.npz')
            forms = {method: {'score': values} for method, values in baseline.score(calibration.astype(float)).items()}
            for row in [r for r in training if r['replicate']==rep and r['condition']==condition]:
                arm = row['arm']; model = build(arm, rep)
                model.load_state_dict(torch.load(out/f'fit-{rep}-{condition}-{arm}/checkpoint.pt', weights_only=True))
                _, forms[arm] = predict(model, calibration, rep+500000)
            limits[cell] = {}; cal_scores[cell] = {}
            for method, scores in forms.items():
                limits[cell][method] = {}
                for form, values in scores.items():
                    threshold = float(np.quantile(values, .95, method='linear'))
                    limits[cell][method][form] = threshold; cal_scores[cell][f'calibration/{method}/{form}'] = values
                    threshold_rows.append(dict(replicate=rep, condition=condition, method=method, form=form,
                        threshold=threshold, calibration_windows=len(values), calibration_fpr=float((values>threshold).mean())))
    write(out/'limits.json', limits); table(out/'thresholds.csv', threshold_rows)
    write(out/'test_entrance.json', dict(test_generated=False, fits_completed=len(training),
        threshold_sha256=sha(out/'thresholds.csv'), checkpoints={f"fit-{r['replicate']}-{r['condition']}-{r['arm']}/checkpoint.pt":r['checkpoint_sha256'] for r in training}))
    rows = []; diagnostics = []; construction = []
    for rep in N['replicates']:
        for condition in N['conditions']:
            cell = f'{rep}-{condition}'; clean = data(rep, 'test', condition)
            cases = {family: A2.alter(clean.astype(float), family).astype(np.float32) for family in A2.CONFIG['families']}
            raw = dict(cal_scores[cell]); all_scores = {}
            for family, values in cases.items():
                data_hashes[f'{rep}/{condition}/{family}'] = array_sha(values)
                error = float(np.max(abs(abs(np.fft.rfft(values.astype(float),axis=1))-abs(np.fft.rfft(clean.astype(float),axis=1)))))
                assert family == 'amplitude2' or error < 1e-5
                construction.append(dict(replicate=rep, condition=condition, family=family, max_fft_magnitude_difference=error))
                for method, score in classical[cell].score(values.astype(float)).items():
                    all_scores.setdefault(method, {})[family] = {'score': score}
            for row in [r for r in training if r['replicate']==rep and r['condition']==condition]:
                arm = row['arm']; model = build(arm, rep)
                model.load_state_dict(torch.load(out/f'fit-{rep}-{condition}-{arm}/checkpoint.pt', weights_only=True)); model_before=state_hash(model)
                all_scores[arm] = {}; anchor = None
                for family, values in cases.items():
                    prediction, forms = predict(model, values, rep+500000); all_scores[arm][family] = forms
                    if family == 'clean': anchor = prediction
                    if family == 'relation_flip':
                        dx = (values-clean).astype(float); dp = (prediction-anchor).astype(float); norm2=np.square(dx).sum((1,2))
                        diagnostics.append(dict(replicate=rep, condition=condition, arm=arm,
                            prediction_follow_gain=float(((dx*dp).sum((1,2))/norm2).mean()),
                            residual_response_ratio=float(np.sqrt(np.square(dx-dp).sum((1,2))/norm2).mean())))
                assert model_before == state_hash(model)
            for method, families in all_scores.items():
                for family, forms in families.items():
                    for form, values in forms.items():
                        raw[f'{family}/{method}/{form}'] = values
                        rows.append(dict(replicate=rep, condition=condition, method=method, form=form, family=family,
                            **metrics(families['clean'][form], values, limits[cell][method][form], family in A2.CONFIG['anomalous_families'])))
            np.savez_compressed(out/f'scores-{cell}.npz', **raw)
            print(f'EVALUATED {cell}', flush=True)
    table(out/'metrics.csv', rows); table(out/'summary.csv', summary(rows, ['condition','method','form','family']))
    table(out/'diagnostics.csv', diagnostics); table(out/'construction.csv', construction)
    write(out/'data_sha256.json', data_hashes)
    assert frozen == verify_source('neural')
    for r in training: assert sha(out/f"fit-{r['replicate']}-{r['condition']}-{r['arm']}/checkpoint.pt")==r['checkpoint_sha256']
    products = {str(p.relative_to(out)): sha(p) for p in sorted(out.rglob('*')) if p.is_file() and p.name!='status.json'}
    write(out/'manifest.json', dict(status='COMPLETED', task='neural', source_commit=commit(), source_freeze_sha256=frozen,
        seconds=time.perf_counter()-began, fits=len(training), updates=sum(r['updates'] for r in training),
        gpu_jobs=1, hpc_jobs=0, process_peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss, output_sha256=products))


if __name__ == '__main__':
    parser=argparse.ArgumentParser(); parser.add_argument('--out',type=Path,required=True); parser.add_argument('--profile',action='store_true')
    args=parser.parse_args(); args.out.mkdir(parents=True,exist_ok=False); write(args.out/'status.json',dict(status='RUNNING'))
    try: execute(args.out.resolve(),args.profile)
    except BaseException:
        write(args.out/'status.json',dict(status='FAILED',traceback=traceback.format_exc())); raise
    write(args.out/'status.json',dict(status='COMPLETED'))
