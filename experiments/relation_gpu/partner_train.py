"""Same frozen GPU training loop, specialized only by the privileged graph builder."""
import hashlib
import time
import numpy as np
import torch
from support import CONFIG, sha, write, table
from neural import N, losses, predict, state_hash
from partner_adapter import build_partner


def train(out, rep, condition, arm, fit, validation):
    tick = time.perf_counter(); folder = out/f'fit-{rep}-{condition}-{arm}'; folder.mkdir()
    torch.cuda.reset_peak_memory_stats()
    model = build_partner(arm, rep); initial = state_hash(model)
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
