"""Assemble the complete main package, keeping the pre-case receipt distinct.

The JSON specification maps every role below to its completed receipt and lists
ten neural-cost receipts. Paths resolve against the repository root. This tool
authenticates artifacts and identities; it never loads prediction/label arrays.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from .inference_control import sha  # Per-invocation inode/size/mtime/ctime cache.

ROOT = Path(__file__).resolve().parents[2]
ROLES = ("inference", "official_suite", "official_summary", "implementation",
         "comparison", "diagnostics", "summary", "terminal_summary", "figures",
         "figure1", "events_best", "events_terminal", "baseline_cost", "case_registry",
         "learning_pilot", "learning_formal")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def resolved(path):
    path = Path(path)
    return (path if path.is_absolute() else ROOT / path).resolve()


def read(path):
    return json.loads(Path(path).read_text())


class Artifacts:
    def __init__(self):
        self.files = {}

    def add(self, path, expected=None):
        path = resolved(path)
        require(path.is_file(), f"Missing package artifact: {path}")
        actual = sha(path)
        require(expected is None or actual == expected, f"Artifact changed: {path}")
        require(str(path) not in self.files or self.files[str(path)] == actual,
                f"Conflicting artifact identities: {path}")
        self.files[str(path)] = actual
        return path

    def receipt(self, path, *, frozen=False):
        path = self.add(path); value = read(path)
        require(value.get("status") == ("FROZEN" if frozen else "COMPLETED"),
                f"Incomplete receipt: {path}")
        require(value.get("data_origin") != "synthetic_fixture" and not value.get("not_experiment_results"),
                f"Fixture cannot enter main package: {path}")
        for row in value.get("artifacts", []):
            self.add(row["path"], row["sha256"])
        for name, expected in value.get("output_sha256", {}).items():
            self.add(path.parent / name, expected)
        return value

    def rows(self):
        return [dict(path=path, sha256=digest) for path, digest in sorted(self.files.items())]


def check_identities(values):
    inference = values["inference"]
    require(inference.get("scope") == "industrial_inference_evaluation" and
            inference.get("block") == "all" and inference.get("formal_fits") == 30 and
            set(inference.get("checkpoint_choices", [])) == {"best", "terminal"} and
            inference.get("baseline_candidates") == 13, "Complete main/access inference package required")
    official = values["official_suite"]
    require(official.get("scope") == "six_official_published_metrics", "Complete official suite required")
    require(len(official.get("fits", [])) == 6 and
            {(r["profile"], r["seed"]) for r in official["fits"]} ==
            {(p, s) for p in ("score", "label") for s in (2021, 3021, 4021)},
            "Six authentic official profile/seed identities required")
    implementation = values["implementation"]
    require(implementation.get("main_fits") == 30 and implementation.get("main_method_cells") == 10
            and implementation.get("official_identities") == 6, "Complete A7 identity table required")
    for name in ("summary", "terminal_summary"):
        value = values[name]
        require(value.get("block") == "all" and value.get("detection_denominator") == 52 and
                value.get("localization_denominator") == 13 and value.get("readout_alarm_identity_checked"),
                f"Incomplete main figure/table summary: {name}")


def linked(values, spec, artifacts, inference_path, freeze_path):
    """Join consumers to these exact best/terminal inputs, not only their schema."""
    inference_sha = sha(inference_path)
    require(values["comparison"]["package_receipt_sha256"] == inference_sha,
            "Comparison tables belong to another inference package")
    require(values["diagnostics"]["package_receipt_sha256"] == inference_sha,
            "Diagnostics belong to another inference package")
    require(values["official_summary"]["suite_sha256"] == sha(resolved(spec["receipts"]["official_suite"])),
            "Official summary belongs to another suite")
    require(values["implementation"]["input_sha256"].get(str(freeze_path)) == sha(freeze_path),
            "A7 belongs to another checkpoint freeze")
    frozen = read(freeze_path)
    for mode, count in (("pilot", 10), ("formal", 30)):
        learning = values[f"learning_{mode}"]
        require(learning.get("scope") == "normal_learning_curves" and learning.get("mode") == mode and
                learning.get("fits") == count and learning.get("normal_only") is True and
                learning.get("attack_arrays_read") is False and learning.get("new_selection") is False and
                learning.get("length") == frozen["common"]["length"] and
                learning.get("updates") == frozen["common"]["updates"] and
                learning.get("rows") == count * (frozen["common"]["updates"] // 200) and
                learning.get("data_manifest_sha256") == frozen["common"]["data_manifest_sha256"],
                f"Incomplete or different normal learning curves: {mode}")
        if mode == "formal":
            require(learning["checkpoint_freeze_sha256"] == sha(freeze_path), "Formal curves use another checkpoint freeze")
    require(resolved(spec["receipts"]["summary"]) != resolved(spec["receipts"]["terminal_summary"]),
            "Best and terminal summaries must be distinct products")
    for choice, role in (("best", "summary"), ("terminal", "terminal_summary")):
        evaluation = inference_path.parent / f"evaluation-{choice}" / "evaluation_receipt.json"
        expected = sha(artifacts.add(evaluation))
        require(values[role]["source_sha256"].get(str(evaluation)) == expected,
                f"Summary does not consume its {choice} evaluation")
        for path, digest in values[role]["source_sha256"].items():
            artifacts.add(path, digest)
        event = values[f"events_{choice}"]
        require(event.get("checkpoint_choice") == choice and
                event["input_sha256"].get(str(evaluation)) == expected,
                f"Event sensitivity does not consume its {choice} evaluation")
    summary_path = resolved(spec["receipts"]["summary"])
    require(values["figures"]["source_sha256"].get(str(summary_path)) == sha(summary_path),
            "Primary figures do not consume the selected-best summary")


def baseline_products(value, receipt_path, common, artifacts):
    expected = {(kind, view, seed) for kind, seeds in (("pca", (0,)), ("iforest", (2021, 3021, 4021)))
                for view in ("B", "controller", "copy") for seed in seeds} | {("loo", "B", 0)}
    require(len(value.get("candidates", [])) == 13 and
            {(r["kind"], r["input"], r["seed"]) for r in value["candidates"]} == expected,
            "All thirteen original baseline costs required")
    require(value.get("normal_only") is True and value.get("training_performed") is False and
            value.get("measured_windows") == 50 and value.get("warmups") == 5 and
            value.get("physical_window_batch_size") == 1 and value.get("input_stage") == "raw" and
            value.get("cpu_threads") == value.get("torch_cpu_threads") == 2 and
            value.get("cadence") == common["length"] and value.get("split") == "validation" and
            value.get("data_manifest_sha256") == common["data_manifest_sha256"], "Baseline cost contract differs")
    folder = resolved(receipt_path).parent
    artifacts.add(folder / "method_cost.csv", value["method_cost_table_sha256"])
    for candidate in value["candidates"]:
        require(Path(candidate["id"]).name == candidate["id"], "Invalid baseline cost identity")
        destination = folder / candidate["id"]
        artifacts.add(destination / "receipt.json", candidate["receipt_sha256"])
        artifacts.add(destination / "measurements.csv", candidate["measurements_sha256"])


def official_products(value, implementation, artifacts):
    matches = []
    for row in value["artifacts"]:
        path = resolved(row["path"])
        if path.suffix == ".json" and read(path).get("kind") == "mixed_origin_official_swat_freeze":
            matches.append(path)
    require(len(matches) == 1, "Official suite needs exactly one authenticated mixed-origin freeze")
    freeze_path = matches[0]
    require(implementation["input_sha256"].get(str(freeze_path)) == sha(freeze_path),
            "A7 official identities belong to another frozen suite")
    frozen = read(freeze_path)
    identities = {(row["profile"], row["seed"]):row for row in frozen["fits"]}
    for evaluated in value["fits"]:
        selected = identities[(evaluated["profile"], evaluated["seed"])]
        require(all(evaluated[name] == selected[name] for name in ("origin", "mode", "checkpoint_sha256")),
                "Official result/checkpoint identity differs")
        folder = resolved(selected["path"])
        for name, key in (("checkpoint.pt", "checkpoint_sha256"), ("scaler.pkl", "scaler_sha256"),
                          ("inference_rng.pt", "rng_sha256")):
            artifacts.add(folder / name, selected[key])
        receipt_path = artifacts.add(evaluated["evaluation_receipt_path"], evaluated["evaluation_receipt_sha256"])
        receipt = read(receipt_path)
        require(receipt["freeze_sha256"] == sha(freeze_path), "Official evaluation uses another freeze")
        for name, digest in receipt["artifacts"].items():
            artifacts.add(receipt_path.parent / name, digest)
        if selected["origin"] == "historical_already_observed":
            admission = read(artifacts.add(selected["admission_path"], selected["admission_sha256"]))
            for name, metadata in admission["transfer"]["files"].items():
                artifacts.add(folder / name, metadata["sha256"])
        else:
            artifacts.add(folder / "fit.json", selected["fit_sha256"])
            artifacts.add(folder / "status.json", selected["status_sha256"])


def assemble(spec_path, output, final=False):
    spec_path, output = resolved(spec_path), resolved(output)
    require(not output.exists(), "Package receipt exists; preserve it and use a fresh path")
    spec = read(spec_path)
    require(set(spec["receipts"]) == set(ROLES), "Specification must contain every required role exactly once")
    artifacts = Artifacts(); artifacts.add(spec_path); artifacts.add(__file__)
    values = {role: artifacts.receipt(path, frozen=role == "case_registry")
              for role, path in spec["receipts"].items()}
    check_identities(values)
    inference_path = resolved(spec["receipts"]["inference"])
    owned = {str(resolved(row["path"])): row["sha256"] for row in values["inference"]["artifacts"]}
    freeze_path = inference_path.parent / "checkpoint_freeze.json"
    require(str(freeze_path) in owned, "Checkpoint freeze absent from completed inference package")
    artifacts.add(freeze_path, owned[str(freeze_path)])
    frozen = read(freeze_path); common = frozen["common"]
    catalog_path = inference_path.parent / "catalog-best.json"
    require(str(catalog_path) in owned, "Best catalog absent from completed inference package")
    artifacts.add(catalog_path, owned[str(catalog_path)])
    linked(values, spec, artifacts, inference_path, freeze_path)
    baseline_products(values["baseline_cost"], spec["receipts"]["baseline_cost"], common, artifacts)
    baseline_manifest = resolved(Path(frozen["baseline_dir"]) / "baseline_fit_manifest.json")
    require(str(baseline_manifest) in owned and values["baseline_cost"]["baseline_fit_manifest"] ==
            dict(path=str(baseline_manifest), sha256=owned[str(baseline_manifest)]),
            "Baseline costs do not belong to the evaluated fitted models")
    official_products(values["official_suite"], values["implementation"], artifacts)
    catalog = read(catalog_path)
    candidates = {row["checkpoint_sha256"]: row for row in catalog["candidates"] if row["seed"] == 2021}
    require(len(candidates) == 10 and len(spec["neural_cost"]) == 10, "Exactly ten seed2021 method costs required")
    measured = set()
    for path in spec["neural_cost"]:
        path = artifacts.add(path); cost = read(path)
        identity = cost.get("checkpoint_sha256")
        require(identity in candidates and identity not in measured, "Cost checkpoint is missing, duplicate or not normal-selected seed2021")
        require(cost.get("normal_only") is True and cost.get("draws") == common["draws"] and
                cost.get("physical_window_batch_size") == 1 and cost.get("model_example_batch_size") == 32 and
                cost.get("measured_windows") == 50 and cost.get("warmups") == 5 and
                cost.get("cpu_threads") == cost.get("torch_cpu_threads") == 2 and
                cost.get("score_components") == "time" and cost.get("cadence") == common["length"] and
                cost.get("split") == "validation" and
                cost.get("input_stage") == "raw" and cost.get("gpu_exclusivity_established") is True,
                "Cost does not satisfy the final normal one-window protocol")
        require(cost["data_manifest_sha256"] == common["data_manifest_sha256"], "Cost prepared data differs")
        measured.add(identity)
        for name in ("measurements.csv", "stage_measurements.csv"):
            require(name in cost.get("output_sha256", {}), "Formal cost needs immutable raw measurement hashes")
            artifacts.add(path.parent / name, cost["output_sha256"][name])
    require(measured == set(candidates), "Incomplete neural cost coverage")
    for role in ("summary", "terminal_summary"):
        require(values[role]["data_manifest_sha256"] == common["data_manifest_sha256"], "Summary data identity differs")
    for path in spec.get("additional_artifacts", []):
        artifacts.add(path)
    if final:
        analysis_path = artifacts.add(spec["analysis_receipt"])
        analysis = read(analysis_path)
        require(analysis.get("scope") == "main_analysis_before_cases" and analysis.get("status") == "COMPLETED"
                and analysis.get("final_main_package") is False, "Case predecessor must be the completed analysis package")
        require(analysis["component_receipts"] == {role:dict(path=str(resolved(path)), sha256=sha(resolved(path)))
                for role, path in spec["receipts"].items()}, "Final component identities differ from the pre-case package")
        for row in analysis["artifacts"]:
            artifacts.add(row["path"], row["sha256"])
        case = artifacts.receipt(spec["case_receipt"])
        require(case["main_package"]["sha256"] == sha(analysis_path) and
                case.get("selection_changed_after_predictions") is False and
                case["registry_sha256"] == sha(resolved(spec["receipts"]["case_registry"])),
                "Cases do not belong to the frozen registry and completed analysis package")
        for row in case["outputs"]:
            for product in row.get("artifacts", []):
                artifacts.add(product["path"], product["sha256"])
        artifacts.add(spec["results_markdown"])
    result = dict(status="COMPLETED", scope="complete_main_package" if final else "main_analysis_before_cases",
                  final_main_package=final, formal_fit_identities=36, new_formal_fits=34,
                  admitted_historical_fits=2, superseded_duplicate_attempts=2,
                  common=common, component_receipts={role:dict(path=str(resolved(path)), sha256=sha(resolved(path)))
                      for role, path in spec["receipts"].items()},
                  artifacts=artifacts.rows(), human_independent_team_replay="not claimed; separate human deliverable",
                  label_or_prediction_arrays_loaded=False)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spec", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--final", action="store_true")
    args = parser.parse_args()
    receipt = assemble(args.spec, args.out, args.final)
    print(json.dumps(dict(status=receipt["status"], scope=receipt["scope"], artifacts=len(receipt["artifacts"]))))
