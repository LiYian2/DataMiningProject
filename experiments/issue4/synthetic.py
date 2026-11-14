"""Equal-update optimization-policy sensitivity, with the frozen visibility evaluator."""
import hashlib
import os
import sys
import time

import numpy as np
import torch

from base import OUT, ROOT, read, receipt, save, sha, table

sys.path.insert(0, str(ROOT / "experiments/target_visibility"))
import run as historical

EPOCHS = 80


def fixed_fit(out, rep, condition, arm, fit, validation, statistics, global_deadline):
    tick = time.perf_counter()
    folder = out / f"fit-{rep}-{condition}-{arm}"
    folder.mkdir()
    n = historical.N
    torch.cuda.reset_peak_memory_stats()
    model = historical.build(arm, rep, statistics)
    initial = historical.state_hash(model)
    main = [p for key, p in model.core.named_parameters() if not key.startswith("mask_generator.")]
    optimizer = torch.optim.Adam(main, lr=n["learning_rate"])
    mask_optimizer = torch.optim.Adam(model.core.mask_generator.parameters(), lr=n["mask_learning_rate"])
    batches = len(fit) // n["batch_size"]
    mask_every = max(1, min(batches // 10, 100))
    order_hash = hashlib.sha256()
    history = []
    updates = 0
    for epoch in range(1, EPOCHS+1):
        model.train()
        order = np.random.default_rng(rep+epoch).permutation(len(fit))
        order_hash.update(order.tobytes())
        train_mse, train_loss = [], []
        for step, begin in enumerate(range(0, len(fit), n["batch_size"])):
            assert time.perf_counter() < min(global_deadline, tick+n["fit_limit_seconds"])
            x = torch.from_numpy(fit[order[begin:begin+n["batch_size"]]]).cuda()
            torch.manual_seed(rep+epoch*10000+step)
            optimizer.zero_grad(set_to_none=True)
            output, spectrum, dc = model(x)
            loss, mse, _ = historical.losses(model, x, output, spectrum, dc)
            assert torch.isfinite(loss)
            # Preserve the archived two-optimizer update order exactly.
            if (step+1) % mask_every == 0:
                mask_optimizer.step()
                mask_optimizer.zero_grad(set_to_none=True)
            loss.backward()
            assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
            optimizer.step()
            updates += 1
            train_mse.append(float(mse.detach()))
            train_loss.append(float(loss.detach()))
        pred, forms = historical.predict(model, validation, rep+500000)
        error = np.square((pred-validation).astype(float))
        validation_mse = float(forms["time"].mean())
        row = dict(replicate=rep, condition=condition, arm=arm, epoch=epoch, updates=updates,
                   train_mse=float(np.mean(train_mse)), train_loss=float(np.mean(train_loss)),
                   validation_mse=validation_mse, validation_pair_mse=float(error[:,:,:2].mean()))
        row.update({f"validation_channel{i}_mse": float(x) for i, x in enumerate(error.mean((0,1)))})
        history.append(row)
        table(folder/"history.csv", history)
    assert updates == 1280
    checkpoint = folder/"checkpoint.pt"
    torch.save(model.state_dict(), checkpoint)
    result = dict(replicate=rep, condition=condition, arm=arm, epochs=EPOCHS, updates=updates,
                  selected_epoch=EPOCHS, validation_mse=validation_mse, initial_state_sha256=initial,
                  stop_reason="fixed_update_budget", order_prefix_sha256=order_hash.hexdigest(),
                  checkpoint_sha256=sha(checkpoint), parameters=sum(p.numel() for p in model.parameters()),
                  seconds=time.perf_counter()-tick, device="cuda:0", mask_update_every=mask_every,
                  peak_gpu_allocated_bytes=torch.cuda.max_memory_allocated())
    save(folder/"manifest.json", result)
    print("Completed", rep, condition, arm, updates, flush=True)
    return result


def main():
    machine = receipt()
    out = OUT / f"synthetic-{os.environ['SLURM_JOB_ID']}"
    out.mkdir(exist_ok=False)
    save(out/"status.json", {"status": "RUNNING", **machine})
    historical.train = fixed_fit
    try:
        historical.execute(out, False)
        summary = read(out/"manifest.json")
        assert summary["fits"] == 18 and summary["updates"] == 18*1280
        summary.update(machine, hpc_jobs=1, policy="fixed terminal update 1280")
        save(out/"manifest.json", summary)
    except BaseException:
        save(out/"status.json", {"status": "FAILED", **machine})
        raise
    save(out/"status.json", {"status": "COMPLETED", **machine})


if __name__ == "__main__":
    main()
