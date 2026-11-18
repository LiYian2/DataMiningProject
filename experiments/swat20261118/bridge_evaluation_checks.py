"""Small normal fixtures for native capture and downstream barriers/arithmetic."""
from __future__ import annotations
import argparse
from contextlib import redirect_stdout
import copy
import io
import json
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch

from . import bridge, bridge_core as core
from .bridge_checks import native, compare_trees


def capture_check():
    module = native()
    from ts_benchmark.baselines.utils import anomaly_detection_data_provider
    config = dict(seq_len=32, patch_size=4, patch_stride=4, batch_size=8,
                  d_model=2, cf_dim=4, d_ff=8, e_layers=1, n_heads=2, head_dim=2,
                  c_in=3, dropout=.2, anomaly_ratio=3.)
    torch.manual_seed(101)
    owner = module.CATCH(**config)
    owner.model = module.CATCHModel(owner.config)
    owner.early_stopping = SimpleNamespace(check_point=copy.deepcopy(owner.model.state_dict()))
    values = pd.DataFrame(np.random.default_rng(103).normal(size=(105, 3)), columns=list("abc"))
    train = values.iloc[:70].copy()
    owner.scaler.fit(train.values)
    frame = pd.DataFrame(owner.scaler.transform(train.values), columns=train.columns)
    owner.train_data_loader = anomaly_detection_data_provider(frame, batch_size=8, win_size=32, step=1, mode="train")
    reference = copy.deepcopy(owner)
    torch.manual_seed(107)
    with redirect_stdout(io.StringIO()):
        expected_decisions, expected_scores = reference.detect_label(values)
    rng_expected = torch.get_rng_state().clone()
    with tempfile.TemporaryDirectory(prefix="bridge-capture-fixture-") as directory:
        out = Path(directory)
        detector, capture, source = bridge.captured_detector(module.CATCH.detect_label, out)
        torch.manual_seed(107)
        with redirect_stdout(io.StringIO()):
            decisions, scores = detector(owner, values)
        assert np.array_equal(scores, expected_scores)
        assert np.array_equal(decisions[3.0], expected_decisions[3.0])
        assert torch.equal(rng_expected, torch.get_rng_state())
        left, right = (np.load(out/name) for name in ("threshold_train_energy.npy", "threshold_test_energy.npy"))
        assert len(left) == (70-32+1)*32 and len(right) == (105-32+1)*32
        threshold = np.percentile(np.concatenate((left,right)),97)
        assert float(threshold) == capture["thresholds"]["3.0"]["threshold"]
        assert str(np.asarray(threshold).dtype) == capture["thresholds"]["3.0"]["threshold_dtype"]
        assert np.array_equal((scores > threshold).astype(int), decisions[3.0])
        adjacent = np.nextafter(np.float32(1.), np.float32(2.))
        boundary = np.float64(1.) + (np.float64(adjacent)-1.)*.75
        boundary_scores = np.array([1., adjacent], dtype=np.float32)
        assert np.array_equal(boundary_scores > boundary, [False,True])
        assert np.array_equal(boundary_scores.astype(np.float64) > np.float64(float(boundary)), [False,True])
        assert len(scores) == 96
    return dict(native_raw_scores_decisions_and_rng_bitwise_equal=True,
                exact_first_two_pass_arrays_retained=True, percentile_and_strict_decisions_recomputed=True,
                native_nonoverlap_support_retained=True, native_threshold_scalar_dtype_and_nextafter_boundary_checked=True)


def barrier_check():
    rows = [dict(row, path=f"/fixture/{row['id']}") for row in core.identities()]
    bridge.require_checkpoint_rows(rows)
    bad = copy.deepcopy(rows)
    bad[-1]["path"] = bad[-2]["path"]
    altered = copy.deepcopy(rows)
    altered[-1]["attention"] = "released"
    for value in (rows[:-1], rows+rows[:1], bad, altered):
        try:
            bridge.require_checkpoint_rows(value)
        except ValueError:
            pass
        else:
            raise AssertionError("incomplete/duplicate/relabelled checkpoint block accepted")
    with tempfile.TemporaryDirectory(prefix="bridge-byte-fixture-") as directory:
        path = Path(directory)/"receipt.json"
        path.write_text('{"status":"COMPLETED"}\n')
        item = core.artifact(path)
        core.verify_artifact(item)
        path.write_text('{"status":"FAILED"}\n')
        try:
            core.verify_artifact(item)
        except ValueError:
            pass
        else:
            raise AssertionError("changed predecessor bytes accepted")
    return dict(missing_duplicate_relabelled_reused_and_changed_artifacts_rejected=True)


def metadata_and_controller_checks():
    from . import bridge_control
    name = "fixture-summary"
    child = ["python", "-m", "experiments.swat20261118.bridge", "summarize", "--job-name", name]
    env = {k:"2" for k in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS","NUMEXPR_NUM_THREADS")}
    env["CUDA_VISIBLE_DEVICES"] = ""
    for prefix in (["python","-m","experiments.redesign20261118.job"],["python","/repo/job.py"]):
        parent = prefix + ["--name",name,"--gpu","cpu","--threads","2","--"] + child
        receipt = dict(status="RUNNING",pid=991,name=name,gpu="cpu",threads=2,command=child,cuda_visible_devices="")
        def read_bytes(path):
            return b"\0".join(x.encode() for x in (child if str(path) == "/proc/self/cmdline" else parent))
        with patch.dict(os.environ,env), patch("os.getppid",return_value=991), \
                patch.object(Path,"read_bytes",read_bytes), patch.object(core,"read",return_value=receipt):
            assert bridge.metadata_parent(name)["name"] == name
            for key,bad in (("pid",990),("gpu","0"),("threads",4),("command",child[:-1])):
                old=receipt[key];receipt[key]=bad
                try:
                    bridge.metadata_parent(name)
                except ValueError:
                    pass
                else:
                    raise AssertionError("bad metadata outer wrapper accepted")
                receipt[key]=old
    with tempfile.TemporaryDirectory(prefix="bridge-controller-check-") as directory:
        out = Path(directory)
        with patch.object(bridge_control.campaign,"OUT",out):
            assert bridge_control.inspect_jobs([name]) == {name:"QUEUED"}
            folder=out/"jobs"/name;folder.mkdir(parents=True)
            sub=out/"submissions";sub.mkdir()
            (sub/f"{name}.json").write_text(json.dumps(dict(command=child)))
            path=folder/"receipt.json"
            row=dict(name=name,command=child,threads=2,status="RUNNING")
            path.write_text(json.dumps(row));assert bridge_control.inspect_jobs([name])[name]=="RUNNING"
            row.update(status="COMPLETED",exit_code=0)
            path.write_text(json.dumps(row));assert bridge_control.inspect_jobs([name])[name]=="COMPLETED"
            row.update(status="FAILED",exit_code=1)
            path.write_text(json.dumps(row))
            try:
                bridge_control.inspect_jobs([name])
            except RuntimeError:
                pass
            else:
                raise AssertionError("controller would advance a failed predecessor")
    return dict(metadata_parent_pid_device_threads_argv_verified=True,
                module_and_script_wrappers_accepted=True, controller_waits_for_terminal_success=True,
                failure_stops_dependents=True, submissions_in_fixture=0)


def arithmetic_check():
    rows = []
    for row in core.identities():
        a, u = int(row["attention"] == "strict"), int(row["update"] == "current")
        seed = core.SEEDS.index(row["seed"])
        value = .2 + .01*a + .02*u + .03*a*u + .001*seed*a*u
        rows.append(dict(row, affiliation_f1=value, f1=value/2))
    cells, paired, summaries = bridge.summarize_values(rows)
    assert len(cells) == 8 and len(paired) == 30 and len(summaries) == 20
    interaction = next(r for r in summaries if r["contrast"] == "attention_update_interaction" and
                       r["metric"] == "affiliation_f1" and r["n"] == 3)
    assert abs(interaction["mean"]-.031) < 1e-14 and abs(interaction["sample_sd"]-.001) < 1e-14
    assert interaction["positive"] == 3
    return dict(all_twelve_cells_used=True, paired_interaction_and_sample_sd_known_analytic=True,
                two_fresh_seed_sensitivity_separate=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(2)
    with patch("torch.cuda.is_available", return_value=False):
        checks = dict(native_capture=capture_check(), barriers=barrier_check(),
                      metadata_controller=metadata_and_controller_checks(), arithmetic=arithmetic_check())
    result = dict(status="PASSED", checks=checks, device="cpu", real_data_read=False,
                  model_inputs="small deterministic normal fixture only", source_sha256=bridge.stage_sources(),
                  check_sha256=core.sha(__file__))
    if args.out:
        core.write(args.out,result)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
