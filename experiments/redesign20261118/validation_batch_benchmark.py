"""Normal-only evidence for changing actual inference batching, never training batch.

benchmark: same full validation windows, outer32, eight fixed draws, caps32/128/512.
audit-selection: recompute every saved checkpoint against the original batch32
normal-MSE history. Source and original fit artifacts remain unchanged.
"""
from __future__ import annotations
import argparse
from contextlib import contextmanager
import hashlib
import json
from pathlib import Path
import pickle
import random
import time
import traceback

import numpy as np
import torch

from . import train, inference
from .cost import gpu_snapshot
from .data import sha256
from .model import state_digest
from .sampling_diagnostics import predict_with_diagnostics

HERE = Path(__file__).resolve().parent
OUTER = 32
DRAWS = 8
TOLERANCE = dict(component_rtol=1e-5, component_atol=1e-6, mse_rtol=1e-6, mse_atol=1e-8)
SOURCES = ("validation_batch_benchmark.py", "VALIDATION_BATCH_PROTOCOL.md", "train.py", "inference.py",
           "model.py", "data.py", "sampling_diagnostics.py", "cost.py")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix+".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False)+"\n")
    temporary.replace(path)


def sync(device):
    if str(device).startswith("cuda"):
        torch.cuda.synchronize(device)


def array_sha(value):
    value = np.ascontiguousarray(value)
    return hashlib.sha256(str((value.shape, value.dtype)).encode()+value.tobytes()).hexdigest()


def state_snapshot(model):
    gradient = hashlib.sha256()
    for name, parameter in model.named_parameters():
        gradient.update(name.encode())
        gradient.update(b"none" if parameter.grad is None else parameter.grad.detach().cpu().numpy().tobytes())
    state = dict(model=state_digest(model), gradients=gradient.hexdigest(),
        python_rng=hashlib.sha256(pickle.dumps(random.getstate(), protocol=5)).hexdigest(),
        numpy_rng=hashlib.sha256(pickle.dumps(np.random.get_state(), protocol=5)).hexdigest(),
        torch_cpu_rng=array_sha(torch.get_rng_state().numpy()), cuda_rng=[])
    if next(model.parameters()).is_cuda:
        state["cuda_rng"] = [array_sha(value.cpu().numpy()) for value in torch.cuda.get_rng_state_all()]
    return state


@contextmanager
def observe_validation(actual_batch, scope, collected):
    """Only substitute the called predictor; preserve original outer32 aggregation."""
    previous = train.predict_windows
    require(previous is inference.predict_windows, "unexpected existing validation predictor override")
    predictor = inference.predict_windows if scope == "validation" else predict_with_diagnostics
    def observed(model, values, identities, seed, *, draws, batch_size):
        require(batch_size == OUTER, "outer validation batch is no longer32")
        result = predictor(model, values, identities, seed, draws=draws, batch_size=actual_batch)
        for key, value in result.items():
            collected.setdefault(key, []).append(value)
        return result
    train.predict_windows = observed
    try:
        yield
    finally:
        train.predict_windows = previous


def run_pass(model, arrays, timestamps, windows, seed, actual_batch, scope, *, draws=DRAWS, warmup=True):
    device = next(model.parameters()).device
    predictor = inference.predict_windows if scope == "validation" else predict_with_diagnostics
    before = state_snapshot(model)
    sampler = inference.paired_gumbels
    if str(device).startswith("cuda"):
        torch.cuda.empty_cache()
    if warmup:
        values, identities = train.batch_windows(arrays, timestamps, windows[:OUTER], model.config.seq_len)
        predictor(model, values, identities, seed, draws=1, batch_size=actual_batch)
    require(before == state_snapshot(model), "warmup changed model/gradient/global RNG state")
    if str(device).startswith("cuda"):
        torch.cuda.reset_peak_memory_stats(device)
    collected = {}
    sync(device)
    started = time.perf_counter()
    with observe_validation(actual_batch, scope, collected):
        mse, by_record = train.validate(model, arrays, timestamps, windows, seed, OUTER, draws)
    sync(device)
    seconds = time.perf_counter()-started
    after = state_snapshot(model)
    require(before == after and inference.paired_gumbels is sampler,
            "validation changed model/gradient/global RNG state or left a sampler override")
    outputs = {name:np.concatenate(chunks) for name, chunks in collected.items()}
    views = 1 if model.config.access == "ordinary" else model.config.target_count
    batch_lengths = [min(OUTER, len(windows)-offset)*views for offset in range(0, len(windows), OUTER)]
    statistics = dict(seconds=seconds, validation_mse=mse, validation_by_record=by_record,
        actual_model_example_cap=actual_batch, outer_physical_window_batch=OUTER,
        largest_actual_forward_batch=min(actual_batch, max(batch_lengths)), draws=draws,
        access_views=views, model_examples=len(windows)*views*draws,
        forward_calls=sum((n+actual_batch-1)//actual_batch for n in batch_lengths)*draws,
        peak_gpu_allocated_bytes=torch.cuda.max_memory_allocated(device) if str(device).startswith("cuda") else None,
        peak_gpu_reserved_bytes=torch.cuda.max_memory_reserved(device) if str(device).startswith("cuda") else None,
        state_unchanged=True, state_before=before, state_after=after,
        model_eval_after_pass=not model.training, sampler_restored=True,
        component_sha256={name:array_sha(value) for name, value in outputs.items()})
    return statistics, outputs


def differences(actual, reference, rtol, atol):
    actual, reference = np.asarray(actual), np.asarray(reference)
    require(actual.shape == reference.shape and np.isfinite(actual).all() and np.isfinite(reference).all(),
            "comparison shape/nonfinite failure")
    error = actual.astype(np.float64)-reference.astype(np.float64)
    allowed = atol+rtol*np.abs(reference.astype(np.float64))
    return dict(allclose=bool(np.all(np.abs(error) <= allowed)),
        bitwise_equal=actual.dtype == reference.dtype and actual.tobytes() == reference.tobytes(),
        max_absolute_difference=float(np.abs(error).max(initial=0)),
        rms_difference=float(np.sqrt(np.mean(error**2))),
        points_outside_tolerance=int(np.count_nonzero(np.abs(error) > allowed)), rtol=rtol, atol=atol)


def readouts(outputs):
    result = {}
    for component in ("energy", "frequency_energy", "joint_energy"):
        if component not in outputs:
            continue
        values = outputs[component].astype(np.float64)
        point_scores = values.mean(-1)
        ranks = values[:, -64:].mean(1)
        result[component] = dict(point_score=point_scores, rank_energy=ranks,
            rank_order=np.argsort(-ranks, axis=1, kind="stable"))
        for cadence in (128, values.shape[1]):
            cadence = min(cadence, values.shape[1])
            result[component][f"R{cadence}_score"] = point_scores[:, -cadence:].max(1)
            result[component][f"R{cadence}_argmax"] = point_scores[:, -cadence:].argmax(1)
    return result


def compare_outputs(actual, reference, statistics, baseline):
    components = {name:differences(value, reference[name], TOLERANCE["component_rtol"], TOLERANCE["component_atol"])
                  for name, value in actual.items()}
    mse = {record:differences(statistics["validation_by_record"][record], baseline["validation_by_record"][record],
                             TOLERANCE["mse_rtol"], TOLERANCE["mse_atol"])
           for record in ("train1", "train2")}
    mse["equal_record_mean"] = differences(statistics["validation_mse"], baseline["validation_mse"],
                                           TOLERANCE["mse_rtol"], TOLERANCE["mse_atol"])
    a, b = readouts(actual), readouts(reference)
    ranking = {}
    for name in a:
        changed = np.any(a[name]["rank_order"] != b[name]["rank_order"], axis=1)
        topk = {str(k):int(np.count_nonzero(np.any(np.sort(a[name]["rank_order"][:, :k], axis=1) !=
                np.sort(b[name]["rank_order"][:, :k], axis=1), axis=1))) for k in (1, 3, 5)}
        argmax = {key:int(np.count_nonzero(a[name][key] != b[name][key])) for key in a[name] if key.endswith("_argmax")}
        ranking[name] = dict(full_target_order_changed_windows=int(changed.sum()), topk_set_changed_windows=topk,
                             report_argmax_changed_windows=argmax)
    numeric = all(value["allclose"] for value in [*components.values(), *mse.values()])
    discrete = all(not row["full_target_order_changed_windows"] and
                   not any(row["report_argmax_changed_windows"].values()) for row in ranking.values())
    return dict(components=components, mse=mse, rankings=ranking,
        validation_numeric_eligible=numeric and statistics["state_unchanged"],
        prediction_numeric_and_discrete_eligible=numeric and discrete and statistics["state_unchanged"],
        full_checkpoint_selection_proof=False,
        speedup=baseline["seconds"]/statistics["seconds"])


def load_fit(folder, data_dir):
    folder = Path(folder).resolve()
    fit, status, history = read(folder / "fit.json"), read(folder / "status.json"), read(folder / "history.json")
    require(status["status"] == "COMPLETED" and fit["normal_only"] is True and fit["attack_arrays_read"] is False,
            "only completed normal-only pilot fits may be benchmarked")
    require(fit["seed"] == 9001 and fit["length"] == 256 and fit["contract"]["batch_size"] == OUTER
            and fit["contract"]["validation_draws"] == DRAWS, "pilot/training/draw contract differs")
    require(fit["contract"]["source_sha256"] == train.source_hashes(), "original training/inference source changed")
    require(fit["contract"]["data_manifest_sha256"] == sha256(Path(data_dir) / "manifest.json"), "pilot data differs")
    require(len({row["update"] for row in history}) == len(history) and history[-1]["update"] == fit["updates"],
            "pilot validation history is incomplete or duplicated")
    for label in ("best", "final"):
        require(sha256(folder / fit[f"{label}_checkpoint"]) == fit[f"{label}_checkpoint_sha256"],
                "selected or terminal checkpoint changed")
    return fit, history, dict(path=str(folder), fit_sha256=sha256(folder / "fit.json"),
        history_sha256=sha256(folder / "history.json"), status_sha256=sha256(folder / "status.json"))


def model_and_data(path, fit, data_dir, device):
    model, payload = inference.load_model(path, device)
    require(payload["contract"] == fit["contract"] and payload["seed"] == fit["seed"], "checkpoint fit contract differs")
    manifest, arrays, timestamps, hashes = train.normal_data(data_dir, fit["input"])
    require(hashes == fit["contract"]["normal_input_sha256"], "normal input changed after fit")
    windows = train.validation_windows(manifest, model.config.seq_len)
    window_hash = hashlib.sha256(json.dumps(windows, separators=(",", ":")).encode()).hexdigest()
    require(window_hash == payload["validation_window_sha256"], "fixed validation-window identity changed")
    return model, payload, arrays, timestamps, windows, window_hash


def recorded_mse(statistics, history_row):
    values = {record:differences(statistics["validation_by_record"][record], history_row["validation_by_record"][record],
                                TOLERANCE["mse_rtol"], TOLERANCE["mse_atol"])
              for record in ("train1", "train2")}
    values["equal_record_mean"] = differences(statistics["validation_mse"], history_row["validation_mse"],
                                              TOLERANCE["mse_rtol"], TOLERANCE["mse_atol"])
    return dict(allclose=all(row["allclose"] for row in values.values()), comparisons=values)


def save_readouts(path, outputs):
    flattened = {f"{component}__{name}":value for component, values in readouts(outputs).items() for name, value in values.items()}
    np.savez(path, **flattened)
    return sha256(path)


def benchmark_fit(folder, args):
    fit, history, identity = load_fit(folder, args.data_dir)
    chosen = sorted({fit["best_checkpoint"], fit["final_checkpoint"]}) if args.checkpoints == "best-terminal" else [
        f"checkpoint_{row['update']:06d}.pt" for row in history]
    out = args.out / Path(folder).name
    out.mkdir()
    rows = []
    for name in chosen:
        path = Path(folder) / name
        model, payload, arrays, timestamps, windows, window_hash = model_and_data(path, fit, args.data_dir, args.device)
        update = payload["cursor"]["updates"]
        saved = next(row for row in history if row["update"] == update)
        for scope in args.scopes:
            for repeat in range(args.repeats):
                baseline, reference = None, None
                for batch in args.batches:
                    statistics, outputs = run_pass(model, arrays, timestamps, windows, fit["seed"], batch, scope)
                    if batch == OUTER:
                        baseline, reference = statistics, outputs
                    agreement = compare_outputs(outputs, reference, statistics, baseline)
                    original = recorded_mse(statistics, saved)
                    if batch == OUTER:
                        baseline_history_compatible = original["allclose"]
                    agreement["original_batch32_history_compatible"] = baseline_history_compatible
                    agreement["validation_numeric_eligible"] &= baseline_history_compatible
                    agreement["prediction_numeric_and_discrete_eligible"] &= baseline_history_compatible
                    row = dict(checkpoint=name, checkpoint_sha256=sha256(path), update=update,
                        roles=[key for key in ("best", "final") if fit[f"{key}_checkpoint"] == name],
                        scope=scope, repeat=repeat, batch=batch, window_count=len(windows), validation_window_sha256=window_hash,
                        statistics=statistics, comparison=agreement, recorded_batch32_history=original)
                    filename = f"u{update}-{scope}-repeat{repeat}-batch{batch}.npz"
                    row.update(readouts_path=filename, readouts_sha256=save_readouts(out / filename, outputs))
                    rows.append(row)
                    write(out / "progress.json", dict(status="RUNNING", rows=rows))
                    print(json.dumps(dict(fit=Path(folder).name, update=update, scope=scope, batch=batch,
                        seconds=statistics["seconds"], peak_gpu_bytes=statistics["peak_gpu_allocated_bytes"],
                        mse=statistics["validation_mse"], validation_numeric_eligible=agreement["validation_numeric_eligible"],
                        prediction_discrete_eligible=agreement["prediction_numeric_and_discrete_eligible"])), flush=True)
                del baseline, reference
        del model
    require(identity == load_fit(folder, args.data_dir)[2], "pilot changed while benchmarking")
    result = dict(status="COMPLETED", fit=identity, cell={key:fit[key] for key in ("input", "mask", "access", "seed")},
        checkpoints=chosen, checkpoint_coverage=args.checkpoints, rows=rows, full_selection_audit_required=True)
    write(out / "receipt.json", result)
    return result


def selection_decisions(history):
    ordered = sorted(history, key=lambda row: row["update"])
    best = min(ordered, key=lambda row:(row["validation_mse"], row["update"]))
    terminal = ordered[-1]["update"]
    previous = [row["validation_mse"] for row in ordered if row["update"] <= terminal-1000]
    require(bool(previous), "pilot needs a full previous1000-update comparison window")
    before, after = min(previous), best["validation_mse"]
    relative = (before-after)/max(abs(before), 1e-12)
    return dict(best_update=best["update"], best_checkpoint=f"checkpoint_{best['update']:06d}.pt",
        best_validation_mse=after, previous_best=before, relative_improvement_last_1000=relative,
        plateau=relative < .01, updates=terminal)


def audit_fit(folder, args):
    fit, history, identity = load_fit(folder, args.data_dir)
    out = args.out / Path(folder).name
    out.mkdir()
    audited = []
    for saved in history:
        path = Path(folder) / f"checkpoint_{saved['update']:06d}.pt"
        model, payload, arrays, timestamps, windows, window_hash = model_and_data(path, fit, args.data_dir, args.device)
        require(payload["cursor"]["updates"] == saved["update"], "checkpoint update/history identity differs")
        statistics, outputs = run_pass(model, arrays, timestamps, windows, fit["seed"], args.batch_size, "validation")
        audited.append(dict(update=saved["update"], checkpoint_sha256=sha256(path),
            validation_mse=statistics["validation_mse"], validation_by_record=statistics["validation_by_record"],
            statistics=statistics, recorded_batch32_history=recorded_mse(statistics, saved), validation_window_sha256=window_hash))
        write(out / "progress.json", dict(status="RUNNING", checkpoints=audited))
        print(json.dumps(dict(fit=Path(folder).name, selection_checkpoint=saved["update"],
            seconds=statistics["seconds"], mse=statistics["validation_mse"],
            recorded_mse_close=audited[-1]["recorded_batch32_history"]["allclose"])), flush=True)
        del outputs, model
    original, candidate = selection_decisions(history), selection_decisions(audited)
    require(original["best_checkpoint"] == fit["best_checkpoint"], "original history selection differs from fit receipt")
    unchanged = original["best_update"] == candidate["best_update"] and original["plateau"] == candidate["plateau"]
    require(identity == load_fit(folder, args.data_dir)[2], "pilot changed during full checkpoint audit")
    result = dict(status="COMPLETED", fit=identity, cell={key:fit[key] for key in ("input", "mask", "access", "seed")},
        batch=args.batch_size, original=original, candidate=candidate, selection_unchanged=unchanged,
        all_mse_within_tolerance=all(row["recorded_batch32_history"]["allclose"] for row in audited),
        all_states_unchanged=all(row["statistics"]["state_unchanged"] for row in audited), checkpoints=audited,
        archive_reference="original immutable batch32 normal validation history; no fabricated original point-score arrays")
    write(out / "receipt.json", result)
    return result


def run(args):
    require(args.device.startswith("cuda") and torch.cuda.is_available(), "actual benchmark requires an authorized CUDA allocation")
    require(not args.out.exists() and args.threads == 2, "new output and two CPU threads required")
    require(len(set(Path(path).resolve() for path in args.fit)) == len(args.fit), "duplicate fit folders")
    if args.command == "benchmark":
        require(args.batches[0] == OUTER and len(set(args.batches)) == len(args.batches), "start with one batch32 reference")
        require(set(args.batches) <= {32, 128, 512} and args.repeats >= 1, "unexpected batching experiment")
    else:
        require(args.batch_size in (128, 512), "selection audit needs a declared alternative cap")
    torch.set_num_threads(2)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    args.out.mkdir(parents=True)
    snapshots = [gpu_snapshot(torch.device(args.device))]
    sources = {name:sha256(HERE / name) for name in SOURCES}
    started = time.perf_counter()
    try:
        results = []
        for folder in args.fit:
            results.append(benchmark_fit(folder, args) if args.command == "benchmark" else audit_fit(folder, args))
            snapshots.append(gpu_snapshot(torch.device(args.device), snapshots[0]["physical_uuid"]))
        receipt = dict(status="COMPLETED", command=args.command, normal_only=True, label_arrays_read=False,
            training_performed=False, training_batch_unchanged=32, outer_physical_window_batch=OUTER, draws=DRAWS,
            tolerance=TOLERANCE, cells=results, source_sha256=sources,
            data_manifest_sha256=sha256(args.data_dir / "manifest.json"),
            device=str(args.device), torch=str(torch.__version__), numpy=np.__version__, threads=2,
            gpu_snapshots=snapshots, seconds=time.perf_counter()-started,
            full_validation_support=True, exact_rng_model_gradient_state_required=True,
            validation_eligibility="component/MSE tolerances, unchanged state, and separately complete checkpoint-best/1pct-plateau audit; ranks are diagnostic only",
            prediction_eligibility="validation numeric/state checks plus unchanged target orders and report argmax on full normal acceptance scope",
            execution_policy_adopted=False, resume_contract_bypassed=False)
        write(args.out / "receipt.json", receipt)
    except Exception:
        write(args.out / "receipt.json", dict(status="FAILED", normal_only=True, training_performed=False,
            source_sha256=sources, traceback=traceback.format_exc(), seconds=time.perf_counter()-started))
        raise


def self_test():
    from .model import ModelConfig, initialize_model, make_optimizer, paired_gumbels, stable_seed
    checks = 0
    original = [dict(update=u, validation_mse=v) for u,v in ((200,1.), (1000,.9), (1200,.899), (2000,.898))]
    decision = selection_decisions(original)
    assert decision["best_update"] == 2000 and decision["plateau"] is True
    changed = [dict(row, validation_mse=.89) if row["update"] == 1200 else row for row in original]
    assert selection_decisions(changed)["best_update"] == 1200
    checks += 2
    reference = np.tile(np.r_[1., 1., np.arange(3.,16.)], (2,32,1)).astype(np.float32)
    altered = reference.copy(); altered[...,0] -= np.float32(5e-7); altered[...,1] += np.float32(5e-7)
    baseline = dict(seconds=2., validation_mse=1., validation_by_record={"train1":1.,"train2":1.}, state_unchanged=True)
    trial = dict(baseline, seconds=1.)
    outcome = compare_outputs({"energy":altered}, {"energy":reference}, trial, baseline)
    assert outcome["validation_numeric_eligible"] and not outcome["prediction_numeric_and_discrete_eligible"]
    assert differences(np.array([1.]), np.array([1.1]), 1e-5, 1e-6)["allclose"] is False
    checks += 2
    torch.set_num_threads(2)
    cfg = ModelConfig(seq_len=32, n_vars=32, access="hidden")
    a, b = (initialize_model(cfg, 9001, "cpu") for _ in range(2))
    oa, ob = make_optimizer(a), make_optimizer(b)
    rng = np.random.default_rng(9)
    arrays = {record:rng.normal(size=(64,32)).astype(np.float32) for record in ("train1","train2")}
    timestamps = {record:np.arange(64).astype("datetime64[s]").astype("datetime64[ns]") for record in arrays}
    windows = [(record,start) for record in arrays for start in (0,32)]
    values, ids = train.batch_windows(arrays, timestamps, windows[:2], 32)
    batch = torch.from_numpy(values); targets = torch.tensor([0,1])
    for step in (1,2):
        noise = paired_gumbels(9001, ids, [0,1], step, stream="training", channel_ids=cfg.channel_ids)
        for model, optimizer in ((a,oa),(b,ob)):
            train.synchronous_step(model, optimizer, batch, targets, noise,
                                   stable_seed(9001,"dropout",step))
        assert state_digest(a) == state_digest(b)
        checks += 1
        if step == 1:
            sa, ra = run_pass(a, arrays, timestamps, windows, 9001, 32, "validation", draws=2, warmup=False)
            sb, rb = run_pass(b, arrays, timestamps, windows, 9001, 128, "validation", draws=2, warmup=False)
            result = compare_outputs(rb, ra, sb, sa)
            assert result["validation_numeric_eligible"] and sa["state_unchanged"] and sb["state_unchanged"]
            assert all(parameter.grad is not None for parameter in a.parameters())
            checks += 2
    assert inference.paired_gumbels is paired_gumbels and train.predict_windows is inference.predict_windows
    checks += 1
    for key, states in oa.state_dict()["state"].items():
        for name, value in states.items():
            other = ob.state_dict()["state"][key][name]
            assert torch.equal(value,other) if torch.is_tensor(value) else value == other
    checks += 1
    print(json.dumps(dict(status="PASS", checks=checks, tiny_cpu_trajectory_updates=2,
        real_model_fits=0, gpu_tests=0, submissions=0)), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("benchmark", "audit-selection"):
        command = commands.add_parser(name)
        command.add_argument("--data-dir", type=Path, required=True)
        command.add_argument("--fit", type=Path, action="append", required=True)
        command.add_argument("--out", type=Path, required=True)
        command.add_argument("--device", default="cuda:0")
        command.add_argument("--threads", type=int, choices=(2,), default=2)
        if name == "benchmark":
            command.add_argument("--batches", type=int, nargs="+", default=[32,128,512])
            command.add_argument("--scopes", choices=("validation","prediction"), nargs="+", default=["validation"])
            command.add_argument("--checkpoints", choices=("best-terminal","all-history"), default="best-terminal")
            command.add_argument("--repeats", type=int, default=1)
        else:
            command.add_argument("--batch-size", type=int, choices=(128,512), required=True)
    commands.add_parser("self-test")
    args = parser.parse_args()
    if args.command == "self-test":
        self_test()
    else:
        run(args)


if __name__ == "__main__":
    main()
