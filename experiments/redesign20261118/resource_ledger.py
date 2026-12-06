"""Execution-metadata resource inventory after the final main and enhancement packages.

Only R/jobs/*/receipt.json and explicit supersession records are parsed. Package
artifact bytes are authenticated, but no array/model/performance value is loaded.
Worker wall time is not exclusive GPU time, CPU consumption, energy, or queue wait.
"""
from __future__ import annotations

import argparse
import csv
from collections import defaultdict
import datetime as dt
import json
import hashlib
import math
import os
from pathlib import Path
import re

from . import inference_control as io

HERE = Path(__file__).resolve().parent
require, read, sha, write = io.require, io.read, io.sha, io.write
TERMINAL = {"COMPLETED", "FAILED"}


def resolved(value, root=io.ROOT):
    path = Path(value)
    return (path if path.is_absolute() else root / path).resolve()


def timestamp(value):
    if not isinstance(value, str): return None
    try:
        parsed = dt.datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return None
    return parsed.astimezone(dt.timezone.utc) if parsed.tzinfo is not None else None


def finite_seconds(value):
    return value is not None and not isinstance(value, bool) and isinstance(value, (int, float)) and math.isfinite(value) and value >= 0


def option(command, key):
    try:
        index = command.index(key)
        return command[index+1] if index+1 < len(command) and not command[index+1].startswith("--") else None
    except ValueError:
        return None


def classify(job, root):
    command = list(map(str, job.get("command", [])))
    module = option(command, "-m")
    if module is None:
        module = next((Path(word).stem for word in command if word.endswith(".py")), "unknown")
    module = module.rsplit(".", 1)[-1]
    out = option(command, "--out")
    target = str(resolved(out, root)) if out else ""
    name = job.get("name", "")
    category, trajectory = "unclassified", ""
    if module == "train":
        category = "continuous_budget_pilot" if "/pilots/budget/" in target else "window_pilot" if "/pilots/window-" in target else "formal_neural" if "/fits/" in target else "other_neural_training"
        trajectory = target
    elif module == "prior_train":
        category = "prior_pilot" if "/pilots/" in target else "prior_formal"
        trajectory = target
    elif module in {"official", "official_control"}:
        category = "official_formal_attempt" if "fit-auto" in command else "data_preparation" if "prepare" in command else "official_evaluation"
        if category == "official_formal_attempt": trajectory = target
    elif module == "mc_diagnostic": category = "normal_MC_diagnostic"
    elif module == "predict": category = "neural_inference"
    elif module == "inference_control": category = "neural_inference" if job.get("gpu") != "cpu" else "calibration_evaluation_CPU"
    elif module == "enhancement_control":
        stage = option(command, "--stage")
        category = "neural_inference" if stage in {"prior-normal", "prior-attack"} else "synthetic_replay" if stage == "local-phase" else "CPU_baseline_fit" if stage == "e-fit" else "enhancement_CPU_reporting"
    elif module in {"cost", "baseline_cost"}: category = "formal_cost_debug" if name.startswith("cost-formal-") else "baseline_cost_debug" if module == "baseline_cost" else "cost_diagnostic"
    elif module in {"normal_acceptance", "validation_batch_benchmark", "physical_compute_benchmark", "model_checks"}: category = "normal_debug_check"
    elif module == "synthetic_replay": category = "synthetic_replay"
    elif module == "historical_official": category = "historical_admission_CPU" if "admit" in command else "historical_replay"
    elif module == "evaluate": category = "CPU_baseline_fit" if "baselines-fit" in command else "calibration_evaluation_CPU"
    elif module in {"learning_curves", "cost_summary", "results_summary", "figures", "comparison_tables", "diagnostics_summary", "event_sensitivity", "cases", "main_package", "implementation_table", "official_summary", "resource_ledger"}: category = "CPU_reporting"
    elif module in {"data", "data_checks", "official_data"} or any(token in name for token in ("download", "acquire", "prepare")): category = "data_preparation"
    cpu_modules = {"baseline_cost", "learning_curves", "cost_summary", "results_summary", "figures", "comparison_tables", "diagnostics_summary", "event_sensitivity", "main_package", "implementation_table", "official_summary", "data", "data_checks", "resource_ledger"}
    gpu_bound = str(job.get("gpu")) in {"0", "1", "slurm"}
    workload_device = "CPU" if not gpu_bound or module in cpu_modules else "GPU"
    return dict(category=category, module=module, trajectory=trajectory, requested_updates=option(command, "--updates"),
                resume_requested="--resume" in command, workload_device=workload_device, gpu_selected_by_wrapper=gpu_bound)


def union_intervals(intervals):
    """Exact union of completed, natively timestamped wrapper intervals."""
    merged = []
    for start, end in sorted(intervals):
        require(end >= start, "Negative interval")
        if merged and start <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(end, merged[-1][1]))
        else:
            merged.append((start, end))
    return merged


def package_gates(main_path, enhancement_path, inputs):
    main_path, enhancement_path = resolved(main_path), resolved(enhancement_path)
    main, enhancement = read(main_path), read(enhancement_path)
    require(main.get("status") == "COMPLETED" and main.get("scope") == "complete_main_package" and main.get("final_main_package") is True,
            "Resource ledger requires the final main package")
    require(enhancement.get("status") == "COMPLETED" and enhancement.get("scope") == "complete_enhancement_package" and enhancement.get("final_enhancement_package") is True,
            "Resource ledger requires the final enhancement package")
    require(enhancement["main_package"]["path"] == str(main_path) and enhancement["main_package"]["sha256"] == sha(main_path),
            "Enhancement belongs to another main package")
    identities = {}
    for name, path, value in (("main", main_path, main), ("enhancement", enhancement_path, enhancement)):
        require(not value.get("fixture_only") and value.get("data_origin") != "synthetic_fixture", "Fixture is not a completed experiment package")
        require(isinstance(value.get("artifacts"), list) and value["artifacts"], "Final package artifact list is empty")
        seen = set()
        for row in value["artifacts"]:
            artifact = resolved(row["path"])
            require(str(artifact) not in seen and artifact.is_file() and sha(artifact) == row["sha256"], "Duplicate/missing/changed final package artifact")
            seen.add(str(artifact)); inputs[str(artifact)] = row["sha256"]
        inputs[str(path)] = sha(path)
        identities[name] = dict(path=str(path), sha256=sha(path), scope=value["scope"])
    return identities


def supersessions(results, inputs):
    records = {}
    for path in sorted((results / "official").glob("*/superseded.json")):
        value = read(path)
        require(value.get("status") == "SUPERSEDED" and value.get("queue_state") == "finished"
                and value.get("original_training_completed") is False and value.get("artifacts_preserved") is True,
                "Unrecognized supersession evidence")
        name = value["original_job_receipt"]["name"]
        require(name not in records, "Duplicate supersession record")
        admission = resolved(value["admission"], results.parents[1])
        require(admission.is_file() and sha(admission) == value["admission_sha256"], "Supersession admission identity differs")
        inputs[str(path)] = sha(path); inputs[str(admission)] = sha(admission)
        records[name] = dict(path=str(path), sha256=sha(path), value=value)
    return records


def inventory(results, inputs):
    """No recursive receipt search: progress snapshots must never double-count jobs."""
    results = resolved(results); root = results.parents[1]
    administrative = supersessions(results, inputs)
    rows, raw, names = [], [], set()
    jobs = results / "jobs"; require(jobs.is_dir(), "Native jobs directory is missing")
    for folder in sorted(path for path in jobs.iterdir() if path.is_dir()):
        path = folder / "receipt.json"
        observed_utc = dt.datetime.now(dt.timezone.utc).isoformat()
        raw_text, captured_sha = None, None
        if path.is_file():
            payload = path.read_bytes()
            captured_sha = hashlib.sha256(payload).hexdigest()
            raw_text = payload.decode("utf-8")
            job = json.loads(payload)
            require(job.get("name") == folder.name, "Native job name/directory mismatch")
        else:
            job = dict(name=folder.name, status="MISSING_RECEIPT")
        name = job["name"]; require(name not in names, "Duplicate native job identity"); names.add(name)
        native = job.get("status", "UNKNOWN"); effective = native; notes = []
        admin = administrative.get(name)
        observed_tsp_seconds = None
        if admin:
            require(job == admin["value"]["original_job_receipt"], "Native receipt differs from the superseded preserved snapshot")
            effective = "SUPERSEDED"
            found = re.search(r"Time running:\s*([0-9.]+)s", admin["value"].get("job_info", ""))
            observed_tsp_seconds = float(found.group(1)) if found else None
            notes.append("Superseded administrative outcome; tsp observed runtime is a separate snapshot, not native completion runtime")
        strict_input = captured_sha is not None and (native in TERMINAL or admin is not None)
        if strict_input:
            require(str(path) not in inputs or inputs[str(path)] == captured_sha, "Final package/native receipt identity differs")
            inputs[str(path)] = captured_sha
        else:
            require(str(path) not in inputs, "Final package unexpectedly binds an unexplained mutable receipt")
            notes.append("Live or unknown source is a captured observation, not a permanently immutable input")
        runtime = job.get("seconds") if native in TERMINAL and finite_seconds(job.get("seconds")) and not admin else None
        if runtime is None: notes.append("Native wrapper seconds unavailable; no duration imputation")
        if effective not in TERMINAL | {"SUPERSEDED"}: notes.append("Unresolved native wrapper outcome at inventory time")
        if native == "COMPLETED" and job.get("exit_code") != 0: notes.append("COMPLETED status has nonzero/missing exit code")
        start, end = timestamp(job.get("started_utc")), timestamp(job.get("ended_utc"))
        valid_interval = native in TERMINAL and not admin and start is not None and end is not None and end >= start
        if not valid_interval: notes.append("Completed native start/end interval unavailable")
        kind = classify(job, root)
        if native == "RUNNING" and kind["module"] == "resource_ledger" and job.get("pid") == os.getppid():
            effective = "ACCOUNTING_SELF_RUNNING"
            notes = [note for note in notes if not note.startswith("Unresolved native")]
            notes.append("This ledger is still inside its own job wrapper; its final native duration does not yet exist")
        bound = str(job.get("gpu"))
        binding = f"{job['hostname']}/container-index-{bound}" if bound in {"0", "1"} and job.get("hostname") and not job.get("slurm_job_id") else ""
        if bound == "slurm": notes.append("Slurm local CUDA visibility is not a stable physical GPU identity; excluded from container interval union")
        row = dict(name=name, **kind, native_status=native, effective_status=effective, exit_code=job.get("exit_code"),
            native_wrapper_seconds=runtime, native_started_utc=job.get("started_utc"), native_ended_utc=job.get("ended_utc"),
            native_UTC_interval_seconds=(end-start).total_seconds() if valid_interval else None,
            hostname=job.get("hostname"), wrapper_gpu=job.get("gpu"), cuda_visible_devices=job.get("cuda_visible_devices"),
            slurm_job_id=job.get("slurm_job_id"), configured_threads=job.get("threads"), source_commit=job.get("parent_commit"),
            container_gpu_binding=binding, included_in_container_union=bool(binding and valid_interval),
            tsp_observed_running_seconds=observed_tsp_seconds,
            administrative_ended_utc=admin["value"].get("ended_utc") if admin else None,
            supersession_path=admin["path"] if admin else None,
            receipt_path=str(path), receipt_sha256=captured_sha, receipt_observed_utc=observed_utc,
            receipt_authentication="strict_immutable_input" if strict_input else "captured_snapshot_only", notes="; ".join(notes))
        rows.append(row)
        raw.append(dict(receipt_path=str(path), receipt_sha256=captured_sha, observed_utc=observed_utc,
                        strict_immutable_input=strict_input, raw_receipt_text=raw_text, native_receipt=job,
                        supersession=admin, derived=row))
    require(set(administrative) <= names, "Supersession names a job absent from native inventory")
    return rows, raw


def known_hours(rows):
    values = [row["native_wrapper_seconds"] for row in rows if row["native_wrapper_seconds"] is not None]
    return sum(values)/3600 if values else None


def accounting(rows):
    groups = defaultdict(list)
    for row in rows: groups[row["category"], row["effective_status"], row["workload_device"]].append(row)
    categories = []
    for key, values in sorted(groups.items()):
        known = [row for row in values if row["native_wrapper_seconds"] is not None]
        categories.append(dict(category=key[0], effective_status=key[1], workload_device=key[2], wrapper_segments=len(values),
            known_runtime_segments=len(known), missing_runtime_segments=len(values)-len(known),
            summed_known_wrapper_hours=known_hours(known),
            cost_complete=len(known) == len(values), unique_training_trajectories=len({row["trajectory"] for row in values if row["trajectory"]})))
    trajectories = []
    by_trajectory = defaultdict(list)
    for row in rows:
        if row["trajectory"]: by_trajectory[row["trajectory"]].append(row)
    for key, values in sorted(by_trajectory.items()):
        requested = [int(row["requested_updates"]) for row in values if row["requested_updates"] and row["requested_updates"].isdigit()]
        trajectories.append(dict(trajectory=key, category=values[0]["category"], wrapper_segments=len(values),
            completed_segments=sum(row["effective_status"] == "COMPLETED" for row in values),
            failed_segments=sum(row["effective_status"] == "FAILED" for row in values),
            superseded_segments=sum(row["effective_status"] == "SUPERSEDED" for row in values),
            missing_runtime_segments=sum(row["native_wrapper_seconds"] is None for row in values),
            maximum_requested_update_budget=max(requested) if requested else None,
            summed_known_wrapper_hours=known_hours(values),
            segment_names=";".join(row["name"] for row in values)))
    intervals, devices = [], []
    bindings = sorted({row["container_gpu_binding"] for row in rows if row["container_gpu_binding"]})
    for binding in bindings:
        selected = [row for row in rows if row["container_gpu_binding"] == binding]
        included = [row for row in selected if row["included_in_container_union"]]
        merged = union_intervals([(timestamp(row["native_started_utc"]), timestamp(row["native_ended_utc"])) for row in included])
        for index, (start, end) in enumerate(merged):
            intervals.append(dict(container_gpu_binding=binding, interval=index, start_utc=start.isoformat(), end_utc=end.isoformat(), seconds=(end-start).total_seconds()))
        devices.append(dict(container_gpu_binding=binding, completed_native_intervals=len(included), omitted_jobs=len(selected)-len(included),
            union_known_wrapper_interval_hours=sum((end-start).total_seconds() for start, end in merged)/3600,
            summed_known_wrapper_hours=known_hours(selected),
            interpretation="Union of wrapper intervals bound to this container GPU index; not exclusive utilization or energy"))
    known = [row for row in rows if row["native_wrapper_seconds"] is not None]
    summary = dict(native_job_directories=len(rows), known_runtime_jobs=len(known), missing_runtime_jobs=len(rows)-len(known),
        unresolved_job_names=[row["name"] for row in rows if row["effective_status"] not in TERMINAL | {"SUPERSEDED", "ACCOUNTING_SELF_RUNNING"}],
        self_accounting_job_names=[row["name"] for row in rows if row["effective_status"] == "ACCOUNTING_SELF_RUNNING"],
        superseded_job_names=[row["name"] for row in rows if row["effective_status"] == "SUPERSEDED"],
        failed_job_names=[row["name"] for row in rows if row["effective_status"] == "FAILED"],
        unclassified_job_names=[row["name"] for row in rows if row["category"] == "unclassified"],
        summed_known_GPU_workload_worker_hours=known_hours([row for row in known if row["workload_device"] == "GPU"]),
        summed_known_CPU_workload_worker_hours=known_hours([row for row in known if row["workload_device"] == "CPU"]),
        summed_known_GPU_selected_wrapper_hours=known_hours([row for row in known if row["gpu_selected_by_wrapper"]]),
        slurm_GPU_selected_jobs_excluded_from_union=sum(row["wrapper_gpu"] == "slurm" for row in rows),
        native_duration_accounting_complete=len(known) == len(rows), queue_wait_included=False, historical_old_fit_cost_included=False,
        nested_producer_attempt_times_added=False, CPU_thread_seconds_or_energy_estimated=False)
    return dict(jobs=rows, category_summary=categories, trajectories=trajectories, container_gpu_intervals=intervals,
                container_gpu_coverage=devices, incomplete_runtime_jobs=[row for row in rows if row["native_wrapper_seconds"] is None]), summary


def csv_file(path, rows):
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="") as stream:
        if not fields: return
        writer = csv.DictWriter(stream, fieldnames=fields); writer.writeheader()
        writer.writerows({key: "NA" if row.get(key) is None else row[key] for key in fields} for row in rows)


def build(results, main_receipt, enhancement_receipt, output):
    results, output = resolved(results), resolved(output)
    require(not output.exists(), "Resource ledger exists; preserve the original inventory")
    inputs = {}; packages = package_gates(main_receipt, enhancement_receipt, inputs)
    rows, raw = inventory(results, inputs); require(rows, "Empty native job inventory")
    tables, summary = accounting(rows)
    # Inventory and cost completeness are distinct: unresolved or missing runtime
    # rows stay explicit even after the scientific packages themselves complete.
    io.check_hashes(inputs)
    output.mkdir(parents=True)
    for name, values in tables.items(): csv_file(output / f"{name}.csv", values)
    write(output / "native_inventory.json", dict(scope="direct native job receipts only", jobs=raw))
    write(output / "accounting.json", summary)
    display = lambda value: "NA" if value is None else f"{value:.6f}"
    lines = ["# Recorded execution resources", "", f"Native job directories: {summary['native_job_directories']}; known wrapper runtimes: {summary['known_runtime_jobs']}; missing runtimes: {summary['missing_runtime_jobs']}.", "",
        f"Known GPU-workload worker hours (sum of concurrent process runtimes): {display(summary['summed_known_GPU_workload_worker_hours'])}.",
        f"Known CPU-workload wrapper hours: {display(summary['summed_known_CPU_workload_worker_hours'])}. These are elapsed times, not CPU-hours consumed.", "",
        "| Container GPU binding | Covered wrapper interval union (h) | Sum of known wrapper times (h) | Omitted intervals |",
        "|---|---:|---:|---:|"]
    for row in tables["container_gpu_coverage"]:
        lines.append(f"| {row['container_gpu_binding']} | {row['union_known_wrapper_interval_hours']:.6f} | {display(row['summed_known_wrapper_hours'])} | {row['omitted_jobs']} |")
    lines += ["", "The union describes time covered by natively completed wrapper intervals on the same container hostname/index binding. It is not exclusive GPU use, GPU compute-active time, allocated-resource billing, or energy. Container index stability is limited to that container allocation; no cross-host identity is inferred. Slurm worker durations remain separate because local CUDA indices do not establish a stable physical GPU mapping.", "",
        "Superseded attempts retain their original RUNNING receipt and authenticated administrative outcome. Native completion runtime remains NA; the observed tsp runtime snapshot and administrative end timestamp are separate columns and never added to totals. Failed jobs with native runtimes remain included. Unexplained RUNNING, missing receipts, and missing durations remain explicit, without extrapolating to the current time. The ledger\'s own still-running enclosing wrapper, when present, is explicitly marked ACCOUNTING_SELF_RUNNING; its duration is also NA. Live/unknown receipts are captured once as original text plus observation UTC and byte SHA in the authenticated native_inventory.json output; their mutable source paths are excluded from strict input hashes. Terminal and administratively superseded native receipts remain strict inputs. CSV missing values are written as NA.", "",
        "Continuous pilots are grouped by their --out training trajectory and retain every continuation wrapper segment. Maximum requested update budget is not a claim about actual updates executed. Nested producer attempts are not added again to the enclosing wrapper runtime. Queue waiting, unwrapped manual commands/transfers, and historical model training before this campaign are outside this inventory. GPU-selected CPU-only baseline benchmarks are marked CPU workload while retaining their GPU wrapper allocation mode.", "",
        f"Native duration accounting complete: {summary['native_duration_accounting_complete']}. Ledger status COMPLETED means this authenticated inventory was produced; it does not mean every cost was measured."]
    (output / "RESOURCE_LEDGER.md").write_text("\n".join(lines)+"\n")
    receipt = dict(status="COMPLETED", scope="recorded_execution_metadata_inventory", package_receipts=packages,
        results_dir=str(results), native_duration_accounting_complete=summary["native_duration_accounting_complete"],
        unresolved_job_names=summary["unresolved_job_names"], missing_runtime_jobs=summary["missing_runtime_jobs"],
        labels_models_or_performance_arrays_loaded=False, new_measurements=False, scientific_counts_redefined=False,
        source_sha256=sha(__file__), input_sha256=inputs,
        artifacts=[dict(path=str(path), sha256=sha(path)) for path in sorted(output.iterdir())])
    write(output / "receipt.json", receipt)
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, required=True)
    parser.add_argument("--main-package-receipt", type=Path, required=True)
    parser.add_argument("--enhancement-package-receipt", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(); result = build(args.results_dir, args.main_package_receipt, args.enhancement_package_receipt, args.out)
    print(json.dumps({key: result[key] for key in ("status", "scope", "native_duration_accounting_complete", "missing_runtime_jobs", "unresolved_job_names")}))


if __name__ == "__main__": main()
