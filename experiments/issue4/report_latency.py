"""Fixed reporting candidate: timed single-window inference on normal data only."""
import os
import sys
import time
from types import SimpleNamespace

import numpy as np
import torch

from base import OUT, ROOT, WIDTH, checked, read, receipt, save, table

sys.path.insert(0, str(ROOT/"experiments/evidence_paths"))
import context_factorial as cf


def main():
    machine = receipt()
    out = OUT/f"report-latency-{os.environ['SLURM_JOB_ID']}"
    out.mkdir(exist_ok=False)
    ref = ROOT/"results/evidence_paths/reference-2021-v1"
    normal_dir = ROOT/"results/relations/normal-data-2021"
    stream = ROOT/"results/triage/stream128-v1"
    old_freeze = read(ROOT/"experiments/triage/STREAM_FREEZE.json")["input_sha256"]
    weight_hash = checked(ref/"checkpoint.pt", old_freeze)
    checked(normal_dir/"train1_real.npy", old_freeze)
    data = np.load(normal_dir/"train1_real.npy",mmap_mode="r")
    torch.set_num_threads(4)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    model,_ = cf.initial_model(SimpleNamespace(**read(ref/"backbone_config.json")),"frequency")
    cf.strict_attention(model)
    model.load_state_dict(torch.load(ref/"checkpoint.pt",map_location="cpu",weights_only=True))
    model.eval()
    start = 198656
    expected_offline = np.load(ref/"validation1_residuals.npy",mmap_mode="r")
    expected_stream = np.load(stream/"validation1_residuals.npy",mmap_mode="r").reshape(-1,15)
    measurements = []
    with torch.inference_mode():
        for cadence in (2048,128):
            ends = [start+(i+1)*cadence for i in range(16)]
            for i, stop in enumerate([ends[0]]*4+ends):
                x = np.array(data[stop-WIDTH:stop], dtype=np.float32, order="C",copy=True)
                x[:,29:] = 0
                rng = 102021 + (stop//128 if cadence==128 else (stop-WIDTH)//2048)
                cf.seed(rng)
                torch.cuda.synchronize()
                tick = time.perf_counter()
                tensor = torch.from_numpy(x[None]).cuda()
                pred, _, _ = model(tensor)
                error = (tensor-pred)[0,-cadence:,:15].cpu().numpy()
                _ = np.square(error.astype(np.float64)).mean(1)
                torch.cuda.synchronize()
                elapsed = (time.perf_counter()-tick)*1000
                if i >= 4:
                    j = i-4
                    reference = expected_offline[j] if cadence==2048 else expected_stream[j*128:(j+1)*128]
                    assert np.array_equal(reference, error)
                    measurements.append(dict(cadence=cadence,release=j,stop=stop,milliseconds=elapsed))
    table(out/"measurements.csv",measurements)
    result = {}
    for cadence in (2048,128):
        ms = [x["milliseconds"] for x in measurements if x["cadence"]==cadence]
        result[str(cadence)] = dict(n=len(ms),median_ms=float(np.median(ms)),
            p95_ms=float(np.quantile(ms,.95)),raw_score_anchors_reproduced=16,
            releases_per_2048_points=2048//cadence)
    save(out/"receipt.json",dict(**machine,gpu=torch.cuda.get_device_name(0),checkpoint_sha256=weight_hash,
        result=result,scope="Normal validation1. Input transfer, forward, release residuals to host and score. Excludes disk I/O, transport and operator time."))


if __name__ == "__main__":
    main()
