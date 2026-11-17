"""Join authenticated normal-only neural and baseline processing measurements.

The table keeps all ten selected seed2021 neural cells and thirteen baselines.
It does not convert a cached-window processing measurement into a deployment
latency or combine separately instrumented stages with the main measurement.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from .main_package import Artifacts, baseline_products, read, require, resolved
from .inference_control import matrix, sha


def measured(path, expected, summary):
    require(sha(path) == expected, f"Measurement changed: {path}")
    with path.open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    require(len(rows) == 50, f"Expected fifty measured requests: {path}")
    for metric, reported in summary.items():
        values = np.array([float(row[metric]) for row in rows])
        require(np.isfinite(values).all() and (values >= 0).all(), f"Invalid measurement: {metric}")
        calculated = dict(median=float(np.median(values)),
                          p95=float(np.quantile(values, .95, method="linear")),
                          maximum=float(values.max()))
        require(all(np.isclose(reported[key], value, rtol=1e-12, atol=1e-12)
                    for key, value in calculated.items()), f"Reported measurement differs: {path}/{metric}")
    return summary["total_ms"]


def run(spec_path, output):
    spec_path, output = resolved(spec_path), resolved(output)
    require(not output.exists(), "Preserve previous costs; use a fresh output directory")
    spec = read(spec_path)
    artifacts = Artifacts()
    artifacts.add(spec_path); artifacts.add(__file__)
    freeze_path = resolved(spec["receipts"]["inference"]).parent / "checkpoint_freeze.json"
    frozen = read(artifacts.add(freeze_path))
    identity = lambda row: tuple(row[key] for key in ("id", "family", "input", "mask", "access", "seed"))
    require(frozen.get("status") == "FROZEN" and frozen.get("block") == "all" and
            len(frozen["fits"]) == 30 and {identity(row) for row in frozen["fits"]} ==
            {identity(row) for row in matrix()}, "Complete thirty-fit freeze required")
    common = frozen["common"]
    fits = {row["checkpoints"]["best"]["checkpoint_sha256"]: row for row in frozen["fits"] if row["seed"] == 2021}
    require(len(fits) == len(spec["neural_cost"]) == 10, "Ten selected neural cost identities required")
    baseline_path = resolved(spec["receipts"]["baseline_cost"])
    baseline = artifacts.receipt(baseline_path)
    baseline_products(baseline, baseline_path, common, artifacts)
    expected_baseline = resolved(Path(frozen["baseline_dir"]) / "baseline_fit_manifest.json")
    require(baseline["baseline_fit_manifest"] ==
            dict(path=str(expected_baseline), sha256=sha(artifacts.add(expected_baseline))),
            "Baseline costs belong to another fitted baseline collection")
    baseline_fits = read(expected_baseline)
    require(baseline_fits["length"] == common["length"] and
            baseline_fits["data_manifest_sha256"] == common["data_manifest_sha256"],
            "Baseline fit data/window identity differs")
    baseline_models = {row["id"]: row for row in baseline_fits["candidates"]}
    require(len(baseline_fits["candidates"]) == len(baseline_models) == 13 and
            set(baseline_models) == {row["id"] for row in baseline["candidates"]},
            "Baseline fitted identity registry differs")
    rows, seen = [], set()
    for value in spec["neural_cost"]:
        path = artifacts.add(value); cost = read(path)
        identity = cost["checkpoint_sha256"]
        require(identity in fits and identity not in seen, "Wrong or duplicate neural checkpoint")
        seen.add(identity); fit = fits[identity]
        require(cost.get("normal_only") is True and cost.get("gpu_exclusivity_established") is True
                and cost.get("input_stage") == "raw" and cost.get("score_components") == "time"
                and cost.get("split") == "validation"
                and cost.get("draws") == common["draws"] and cost.get("cadence") == common["length"]
                and cost.get("model_example_batch_size") == 32 and cost.get("physical_window_batch_size") == 1
                and cost.get("cpu_threads") == cost.get("torch_cpu_threads") == 2
                and cost.get("measured_windows") == 50 and cost.get("warmups") == 5
                and cost.get("data_manifest_sha256") == common["data_manifest_sha256"],
                "Neural cost protocol differs")
        config = cost["model_config"]
        views = 1 if fit["access"] == "ordinary" else 15
        require(cost["seed"] == fit["seed"] and cost["input"] == fit["input"] and
                config["seq_len"] == common["length"] and config["target_count"] == 15 and
                config["n_vars"] == (29 if fit["input"] == "B" else 32) and
                config["mask_mode"] == fit["mask"] and config["access"] == fit["access"] and
                cost["access_views_per_window"] == views and
                cost["forward_examples_per_request"] == common["draws"] * views,
                "Neural cost model identity differs")
        raw = artifacts.add(path.parent / "measurements.csv", cost["output_sha256"]["measurements.csv"])
        latency = measured(raw, cost["output_sha256"]["measurements.csv"], cost["main_uninstrumented"])
        artifacts.add(path.parent / "stage_measurements.csv", cost["output_sha256"]["stage_measurements.csv"])
        devices = {snapshot["gpu"]["name"] for snapshot in cost["gpu_snapshots"]}
        drivers = {snapshot["gpu"]["driver_version"] for snapshot in cost["gpu_snapshots"]}
        require(len(devices) == len(drivers) == 1, "Changing cost device identity")
        rows.append(dict(id=fit["id"], method="CATCH-based", input=fit["input"], seed=2021,
            mask=fit["mask"], access=fit["access"], device=next(iter(devices)),
            host=cost["hardware"]["hostname"], driver=next(iter(drivers)), cpu_threads=2,
            input_slots=config["n_vars"], parameters=cost["parameters"],
            length=common["length"], draws=common["draws"],
            model_examples_per_request=cost["forward_examples_per_request"],
            median_ms=latency["median"], p95_ms=latency["p95"], maximum_ms=latency["maximum"],
            peak_allocated_MiB=cost["main_uninstrumented"]["peak_gpu_allocated_bytes"]["maximum"] / 2**20,
            peak_reserved_MiB=cost["main_uninstrumented"]["peak_gpu_reserved_bytes"]["maximum"] / 2**20,
            native_score_availability="window end", receipt=str(path), receipt_sha256=sha(path)))
    for candidate in baseline["candidates"]:
        path = baseline_path.parent / candidate["id"] / "receipt.json"
        cost = read(path)
        fitted = baseline_models[candidate["id"]]
        require(all(cost[key] == candidate[key] == fitted[key] for key in ("id", "kind", "input", "seed", "model_sha256"))
                and cost["fit_receipt_sha256"] == candidate["fit_receipt_sha256"] == fitted["fit_sha256"]
                and cost.get("normal_only") is True and cost.get("training_performed") is False
                and cost["measurements_sha256"] == candidate["measurements_sha256"],
                "Nested baseline model identity differs")
        require(cost["main_uninstrumented"] == candidate["main_uninstrumented"], "Nested baseline summary differs")
        latency = measured(path.parent / "measurements.csv", candidate["measurements_sha256"],
                           candidate["main_uninstrumented"])
        rows.append(dict(id=candidate["id"], method=candidate["kind"], input=candidate["input"],
            seed=candidate["seed"], mask=None, access=None, device="CPU", host=baseline["hardware"]["hostname"],
            driver=None, cpu_threads=2, input_slots=29 if candidate["input"] == "B" else 32,
            parameters=None, length=common["length"], draws=None, model_examples_per_request=None,
            median_ms=latency["median"], p95_ms=latency["p95"], maximum_ms=latency["maximum"],
            peak_allocated_MiB=None, peak_reserved_MiB=None, native_score_availability="same observation",
            receipt=str(path), receipt_sha256=sha(path)))
    require(len(rows) == 23, "Incomplete method cost table")
    output.mkdir(parents=True)
    table = output / "method_costs.csv"
    with table.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)
    lines = ["# Normal validation processing costs", "",
        f"All measurements use one cached raw {common['length']}-point window, two CPU threads, "
        "five warmups and fifty measured windows. Neural cells use the normal-selected seed2021 checkpoint "
        f"and {common['draws']} draws; access cells evaluate all fifteen target views. "
        "Median and p95 describe request variation across these windows, not training-seed uncertainty.", "",
        "| Method / input / seed | Processor | Median ms | p95 ms | Peak allocated MiB |",
        "|---|---|---:|---:|---:|"]
    for row in rows:
        peak = "NA" if row["peak_allocated_MiB"] is None else f"{row['peak_allocated_MiB']:.2f}"
        lines.append(f"| {row['id']} | {row['device']} | {row['median_ms']:.3f} | {row['p95_ms']:.3f} | {peak} |")
    lines += ["", "The CSV retains every measured identity, hardware host/driver, parameter count, request size, "
        "reserved as well as allocated GPU memory, and receipt hashes. CPU peak GPU memory is not applicable. "
        "Input slots count model positions: each hidden-access view has 32 slots comprising 31 observed fields and one query slot. "
        "Baseline native scores use the current observation; batching them into a window here does not impose a history requirement "
        "or change their evaluation clock. IF has no target ranking. LOO total includes its additional fit-RMS ordering, "
        "whose separate time remains in the baseline receipt.", "",
        "The main measurement includes scaling, inference, neural transfer to host, scores and applicable report/rank work. "
        "Neural models use TIME; baselines retain their native scores. "
        "CSV reading, timestamp joining, model loading, artifact writes and network/operator delays are excluded. "
        "The separately instrumented stage profile is not added to the uninstrumented total. "
        "These costs do not change the primary scheduling-clock availability or measure full service latency. "
        "Concurrent training durations and baseline fit costs have different scopes and remain in their separate tables."]
    (output / "METHOD_COSTS.md").write_text("\n".join(lines) + "\n")
    receipt = dict(status="COMPLETED", scope="normal_method_processing_costs", normal_only=True,
        label_or_prediction_arrays_loaded=False, neural_cells=10, baseline_candidates=13,
        checkpoint_freeze_sha256=sha(freeze_path), data_manifest_sha256=common["data_manifest_sha256"],
        input_artifacts=artifacts.rows(),
        artifacts=[dict(path=str(path), sha256=sha(path)) for path in (table, output / "METHOD_COSTS.md")])
    (output / "receipt.json").write_text(json.dumps(receipt, indent=2, allow_nan=False) + "\n")
    return receipt


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spec", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps({key: value for key, value in run(args.spec, args.out).items()
                      if key not in ("input_artifacts", "artifacts")}))
