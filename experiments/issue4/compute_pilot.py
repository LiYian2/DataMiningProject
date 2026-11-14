"""P0 normal-only hardware, data and historical-checkpoint inventory on A40."""
import os
import time
import sys

import numpy as np
import torch
from base import ATTACK, CELLS, EXTRAS, HERE, NORMAL, OUT, ROOT, WIDTH, checked, read, receipt, rows, save
from views import adam, build, exclusion_checks, predict_window, update


def run():
    out = OUT / f"profile-{os.environ['SLURM_JOB_ID']}"
    out.mkdir(parents=True, exist_ok=False)
    machine = receipt()
    assert torch.cuda.is_available()
    torch.set_num_threads(4)
    freeze = read(ROOT/"experiments/repeatability/FREEZE.json")["input_sha256"]
    for name in ("manifest.json", "columns.json", "train1_real.npy", "train2_real.npy", "train3_real.npy"):
        checked(NORMAL/name, freeze)
    cols = read(NORMAL/"columns.json")
    target_list = read(ROOT/"experiments/reproduce/contract.json")["targets"]
    assert cols["targets"] == target_list == cols["base"][:15] and cols["extra"] == EXTRAS
    records = []
    for kind, count in (("train", 4), ("test", 2)):
        for r in range(1, count+1):
            name = f"{kind}{r}"
            versions = {}
            for group, prefix, needed in (("hai", "hai", cols["base"]), ("haiend", "end", EXTRAS)):
                p = ROOT/f"dataset/{group}-23.05/{prefix}-{name}.csv"
                if p.exists():
                    with p.open(encoding="utf-8-sig") as stream:
                        head = next(stream).strip().split(",")
                    versions[group] = {"file": p.name, "required_present": all(s in head for s in needed)}
                    assert versions[group]["required_present"]
                else:
                    versions[group] = {"file": p.name, "available_on_account": False}
            records.append({"record": name, "headers": versions})
    old = ROOT/"experiments/target_visibility/evidence/formal-v1"
    history = rows(old/"training.csv")
    epoch_list = [int(row["epochs"]) for row in history]
    saved = read(old/"manifest.json")["output_sha256"]
    meta = dict(**machine, normal_source=read(NORMAL/"manifest.json")["records"],
                test_manifest_only=read(ATTACK/"manifest.json")["records"], schemas=records,
                train4=read(ROOT/"experiments/triage/evidence/cpu-v2/train4_metadata.json"),
                historical_fits=len(history), historical_stop_epochs=epoch_list,
                historical_median_stop=float(np.median(epoch_list)),
                historical_checkpoint_names=[p for p in saved if p.endswith(".pt")],
                historical_selected_epochs=[int(row["selected_epoch"]) for row in history],
                cuda=torch.cuda.get_device_name(0), gpu_bytes=torch.cuda.get_device_properties(0).total_memory,
                cuda_version=torch.version.cuda, torch=torch.__version__, python=sys.version)
    save(out/"inventory.json", meta)
    a = np.load(NORMAL/"train1_real.npy", mmap_mode="r")
    model, control = build(991)
    opt = adam(model)
    batch = torch.from_numpy(a[:32*WIDTH].reshape(32, WIDTH, 50).copy()).cuda()
    targets = torch.arange(32, device="cuda") % 15
    checks = {}
    train_time, eval_time = [], []
    torch.cuda.reset_peak_memory_stats()
    for cell in CELLS:
        checks[cell] = exclusion_checks(model, control, a[:WIDTH], cell)
        for i in range(3):
            torch.cuda.synchronize()
            tick = time.perf_counter()
            update(model, control, opt, batch, targets, cell, 991+i)
            torch.cuda.synchronize()
            if i > 0:
                train_time.append(time.perf_counter()-tick)
        for i in range(3):
            torch.cuda.synchronize()
            tick = time.perf_counter()
            predict_window(model, control, a[i*WIDTH:(i+1)*WIDTH], cell, 991+i)
            torch.cuda.synchronize()
            if i > 0:
                eval_time.append(time.perf_counter()-tick)
    save(out/"industrial_profile.json", dict(**machine, train_seconds=train_time, window_seconds=eval_time,
        peak_allocated=torch.cuda.max_memory_allocated(), available_gpu_bytes=meta["gpu_bytes"],
        parameters=sum(p.numel() for p in model.parameters()), exclusion=checks, new_attack_metrics_read=False))
    print(out, flush=True)


if __name__ == "__main__":
    run()
