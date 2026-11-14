"""One matched industrial fit on normal data, or inference after all candidates freeze."""
import argparse
import hashlib
import os
from pathlib import Path
import time

import numpy as np
import torch

from base import (ATTACK, CELLS, HERE, NORMAL, OUT, PERIODS, ROOT, SEEDS, WIDTH,
                  checked, read, receipt, save, sha, table)
from views import adam, build, exclusion_checks, predict_window, update

EPOCHS = 12
FIT_END = 196608
BASE = OUT/"industrial-v1"


def state_digest(model):
    digest = hashlib.sha256()
    for name, value in model.state_dict().items():
        digest.update(name.encode())
        digest.update(memoryview(value.detach().cpu().numpy()).cast("B"))
    return digest.hexdigest()


def load_normal():
    contract = read(ROOT/"experiments/repeatability/FREEZE.json")["input_sha256"]
    paths = [NORMAL/f"train{i}_real.npy" for i in (1,2,3)]
    for path in [NORMAL/"columns.json", NORMAL/"manifest.json", *paths]:
        checked(path, contract)
    return {i: np.load(path, mmap_mode="r") for i, path in enumerate(paths, 1)}


def residuals(model, control, array, first, last, record, cell):
    assert (last-first) % WIDTH == 0
    pieces = []
    for a in range(first, last, WIDTH):
        window = array[a:a+WIDTH]
        pred = predict_window(model, control, window, cell, 2021+record*100000+a//WIDTH)
        pieces.append(window[:, :15] - pred)
    value = np.ascontiguousarray(np.concatenate(pieces), dtype=np.float32)
    assert np.isfinite(value).all()
    return value


def scores(error):
    return np.square(error.astype(np.float64)).mean(1)


def normal_metrics(name, score, threshold):
    alarm = score > threshold
    count = int(np.diff(np.r_[False,alarm].astype(int)).clip(0).sum())
    return dict(period=name, n_points=len(score), point_fpr=float(alarm.mean()),
                episodes=count, episodes_per_normal_hour=count/(len(score)/3600),
                positive_report_fraction=float(alarm.reshape(-1,WIDTH).any(1).mean()),
                threshold=threshold)


def train(seed, cell):
    machine = receipt()
    data = load_normal()
    folder = BASE/"fits"/str(seed)/cell
    folder.mkdir(parents=True, exist_ok=False)
    save(folder/"status.json", dict(status="RUNNING", **machine))
    model, control = build(seed)
    init = state_digest(model)
    parameters = sum(p.numel() for p in model.parameters())
    assert parameters == 386726720
    optimizer = adam(model)
    starts = np.arange(0, FIT_END-WIDTH+1, 128)
    windows = [(r, s) for r in (1,2) for s in starts]
    best = float("inf")
    digest = hashlib.sha256()
    path = folder/"checkpoint.pt"
    history = []
    n_updates = 0
    begin = time.perf_counter()
    torch.cuda.reset_peak_memory_stats()
    for epoch in range(EPOCHS):
        order = np.random.default_rng(seed+epoch).permutation(len(windows))
        digest.update(order.tobytes())
        losses = []
        target_counts = np.zeros(15, dtype=int)
        for step, offset in enumerate(range(0, len(order), 32)):
            rows = []
            for i in order[offset:offset+32]:
                r, a = windows[i]
                rows.append(data[r][a:a+WIDTH])
            selected = (np.arange(len(rows)) + offset + epoch*len(windows)) % 15
            digest.update(selected.tobytes())
            targets = torch.from_numpy(selected).cuda()
            batch = torch.from_numpy(np.stack(rows)).cuda()
            target_counts += np.bincount(selected, minlength=15)
            losses.append(update(model, control, optimizer, batch, targets,
                                 cell, seed+epoch*100000+step))
            n_updates += 1
        assert target_counts.max()-target_counts.min() <= 1
        validation = [float(scores(residuals(model, control, data[r], a, b, r, cell)).mean())
                      for name, r, a, b in PERIODS if name.startswith("validation")]
        mse = float(np.mean(validation))
        if mse < best:
            best, selected_epoch = mse, epoch+1
            torch.save(model.state_dict(), folder/"checkpoint.tmp")
            (folder/"checkpoint.tmp").replace(path)
        history.append(dict(epoch=epoch+1, updates=n_updates, train_mse=float(np.mean(losses, axis=0)[0]),
            train_loss=float(np.mean(losses, axis=0)[1]), validation1_mse=validation[0],
            validation2_mse=validation[1], validation_mse=mse, best_mse=best, selected_epoch=selected_epoch))
        table(folder/"history.csv", history)
        print(seed, cell, epoch+1, n_updates, flush=True)
    assert n_updates == 1152
    del optimizer
    model.load_state_dict(torch.load(path, weights_only=True, map_location="cpu"))
    exclusion = exclusion_checks(model, control, data[1][:WIDTH], cell)
    periods = {name: scores(residuals(model, control, data[r], a, b, r, cell))
               for name, r, a, b in PERIODS}
    threshold = float(np.quantile(np.r_[periods["calibration1"], periods["calibration2"]], .99))
    table(folder/"normal.csv", [normal_metrics(name, score, threshold) for name,score in periods.items()])
    metadata = dict(**machine, seed=seed, cell=cell, updates=n_updates, parameters=parameters,
                    best_validation_mse=best, selected_epoch=selected_epoch, checkpoint_sha256=sha(path),
                    initial_state_sha256=init, order_and_target_sha256=digest.hexdigest(), threshold=threshold,
                    trained_target_perturbation_max_by_target=exclusion, inference_seed_base=2021,
                    peak_gpu_bytes=torch.cuda.max_memory_allocated(), wall_seconds=time.perf_counter()-begin,
                    gpu=torch.cuda.get_device_name(0), torch=torch.__version__, test_features_read=False)
    save(folder/"fit.json", metadata)
    save(folder/"status.json", dict(status="COMPLETED", **machine))


def freeze_candidates(out):
    candidates = {}
    for seed in SEEDS:
        group = []
        for cell in CELLS:
            folder = BASE/"fits"/str(seed)/cell
            meta = read(folder/"fit.json")
            assert read(folder/"status.json")["status"] == "COMPLETED"
            assert (meta["seed"], meta["cell"], meta["updates"]) == (seed, cell, 1152)
            assert meta["checkpoint_sha256"] == sha(folder/"checkpoint.pt")
            candidates[f"{seed}/{cell}"] = meta
            group.append(meta)
        for key in ("initial_state_sha256", "order_and_target_sha256"):
            assert len({m[key] for m in group}) == 1
    save(out/"candidate_freeze.json", candidates)
    return candidates


def infer_tests():
    machine = receipt()
    out = BASE/"predictions"
    out.mkdir(parents=True, exist_ok=False)
    candidates = freeze_candidates(out)
    freeze = read(ROOT/"experiments/repeatability/FREEZE.json")["input_sha256"]
    paths = {r: ATTACK/f"test{r}_real.npy" for r in (1,2)}
    hashes = {str(r):checked(p,freeze) for r,p in paths.items()}
    arrays = {r:np.load(p,mmap_mode="r") for r,p in paths.items()}
    products = []
    for seed in SEEDS:
        for cell in CELLS:
            model, control = build(seed)
            folder = BASE/"fits"/str(seed)/cell
            model.load_state_dict(torch.load(folder/"checkpoint.pt",weights_only=True,map_location="cpu"))
            for r, array in arrays.items():
                tick = time.perf_counter()
                error = residuals(model, control, array, 0, len(array), r, cell)
                name = f"{seed}-{cell}-test{r}.npy"
                np.save(out/name, error)
                products.append(dict(seed=seed, cell=cell, record=r, path=name, sha256=sha(out/name),
                    points=len(array), seconds=time.perf_counter()-tick, threshold=candidates[f"{seed}/{cell}"]["threshold"]))
            del model, control
            print("Predictions saved", seed, cell, flush=True)
    assert len(products) == 24
    table(out/"prediction_manifest.csv", products)
    save(out/"status.json", dict(status="COMPLETED", **machine, input_sha256=hashes,
                                 label_values_read=False, barrier_sha256=sha(out/"candidate_freeze.json")))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["fit","predict"])
    parser.add_argument("--index", type=int, choices=range(12))
    args = parser.parse_args()
    torch.set_num_threads(4)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    if args.mode == "fit":
        index = args.index if args.index is not None else int(os.environ["SLURM_ARRAY_TASK_ID"])
        train(SEEDS[index//4],CELLS[index%4])
    else:
        infer_tests()
