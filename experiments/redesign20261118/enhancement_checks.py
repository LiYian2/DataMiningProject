"""Tagged temporary fixtures only: no actual datasets, models, jobs or CUDA."""
from __future__ import annotations

from contextlib import ExitStack
import copy
import json
import shutil
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from . import enhancement_control as c
from . import secondary_inference as s
from . import e_only_if as e
from .secondary_inference_checks import summary_fixture


def store(path, value):
    c.write(path, value)
    return path


def bytes_file(path, content=b"TAGGED FIXTURE BYTES; NOT EXPERIMENT DATA"):
    path.parent.mkdir(parents=True, exist_ok=True); path.write_bytes(content)
    return path


def fixture(root):
    package = root / "tagged-enhancement-fixture-not-experiment"; package.mkdir()
    comparison = root / "comparison"; comparison.mkdir()
    c.write_table(comparison / "methods_per_record.csv", [dict(id="fixture-reference", record="test1", ap=.5)])
    store(comparison / "receipt.json", dict(status="COMPLETED", artifacts=[c.descriptor(comparison / "methods_per_record.csv")]))
    token = bytes_file(root / "authenticated-main-placeholder")
    main = store(root / "main.json", dict(status="COMPLETED", scope="complete_main_package", final_main_package=True,
        artifacts=[c.descriptor(token), c.descriptor(comparison / "receipt.json"), c.descriptor(comparison / "methods_per_record.csv")],
        component_receipts={"comparison": c.descriptor(comparison / "receipt.json")}))
    common = dict(length=256, batch_size=32, updates=8000, draws=8, data_manifest_sha256="fixture-data")
    archive = root / "archive"; store(archive / "manifest.json", dict(tag="fixture archive only"))
    frozen = dict(status="FROZEN", package_dir=str(package), main_package=c.final_gate(main), common=common,
        python="/fixture/python", source_sha256={}, input_sha256={}, allocated_container_hosts=["fixture-container"],
        paths=dict(data=str(root / "prepared"), prior=str(package / "prior"), e_fit=str(package / "e-fit"),
            e_results=str(package / "e-results"), phase=str(package / "phase"), archive=str(archive)))
    store(package / "commands.json", {"fixture": True}); frozen["commands_sha256"] = c.sha(package / "commands.json")
    store(package / "freeze.json", frozen)
    # Exercise the unchanged real physical summary on deterministic fixture rows.
    prior = summary_fixture(Path(frozen["paths"]["prior"]))
    prior.update(status="FROZEN", package_dir=str(Path(frozen["paths"]["prior"])), main_package=frozen["main_package"], common={**common, "selection_sha256": {}}, input_sha256={})
    physical = dict(selected_strength=.005, unpenalized_pilot={"fit": {"best_validation_mse": .2}},
        candidates=[dict(strength=x, validation_mse=.2, expected_offdiagonal_density=.5) for x in (.00125, .005, .02)])
    generic = dict(selected={"strength": .005}, candidates=[dict(strength=.005*x, validation_mse=.2, expected_offdiagonal_density=.5) for x in (1/16, 1/4, 1, 4, 16)])
    prior["normal_pilot_selection"] = dict(physical=physical, generic=generic)
    folder = Path(frozen["paths"]["prior"])
    for choice in c.CHOICES:
        store(folder / f"calibration-{choice}.json", dict(fixture=True))
        store(folder / f"evaluation-freeze-{choice}.json", dict(fixture=True))
        for name in c.io.TABLES:
            path = folder / f"evaluation-{choice}/{name}.csv"
            if not path.exists(): bytes_file(path)
        native = store(folder / f"evaluation-{choice}/evaluation_receipt.json", dict(
            catalog_sha256=c.sha(folder / f"catalog-{choice}.json"), calibration_sha256=c.sha(folder / f"calibration-{choice}.json"),
            data_manifest_sha256=common["data_manifest_sha256"], freeze_sha256=c.sha(folder / f"evaluation-freeze-{choice}.json"),
            table_sha256={name: c.sha(folder / f"evaluation-{choice}/{name}.csv") for name in c.io.TABLES},
            expected_events=52, expected_eligible_events=13))
        path = folder / f"evaluation-receipt-{choice}.json"; value = c.read(path)
        value["artifacts"].update({str(p): c.sha(p) for p in (folder / f"evaluation-{choice}").iterdir()}); store(path, value)
    prior["catalog_sha256"] = {str(folder / f"catalog-{choice}.json"): c.sha(folder / f"catalog-{choice}.json") for choice in c.CHOICES}
    store(folder / "checkpoint_freeze.json", prior)
    with patch.object(s, "load_package", return_value=prior), patch.object(s, "attack_barrier"):
        s.summarize(folder)
    # E-only normal and native/imposed-report result fixtures.
    fit = Path(frozen["paths"]["e_fit"]); fit.mkdir()
    fitted = dict(status="COMPLETED", candidates=[dict(seed=seed) for seed in c.SEEDS], artifacts=[])
    store(fit / "normal_fit_manifest.json", fitted)
    output = Path(frozen["paths"]["e_results"]); output.mkdir()
    products = []
    for seed in c.SEEDS:
        for record in c.RECORDS:
            for mode in ("offline", "R128", "R256"):
                name = f"{seed}/{record}_evaluation_{mode}.npz"; path = bytes_file(output / name)
                products.append(dict(seed=seed, record=record, path=name, sha256=c.sha(path)))
    store(output / "prediction_manifest.json", dict(status="COMPLETED", products=products, labels_read=False,
        all_three_seeds_both_attack_records_saved=True, main_package=frozen["main_package"], normal_fit_manifest_sha256=c.sha(fit / "normal_fit_manifest.json")))
    points = [dict(seed=seed, record=record, input="E_only", ap=.4, normal_fpr=.01, detected=0, native_timely=0) for seed in c.SEEDS for record in c.RECORDS]
    reports = [dict(seed=seed, record=record, cadence=cadence, threshold_kind=kind, quantile=q, timely_events=0)
        for seed in c.SEEDS for record in c.RECORDS for cadence in (128, 256) for kind, q in c.OPERATIONS]
    events = [dict(seed=seed, record=record, attack_id=f"{record}-{index}", native_timely=False)
        for seed in c.SEEDS for record, n in (("test1", 14), ("test2", 38)) for index in range(n)]
    report_events = [dict(row, cadence=cadence, threshold_kind=kind, quantile=q)
        for row in events for cadence in (128, 256) for kind, q in c.OPERATIONS]
    tables = dict(point_metrics=points, report_metrics=reports, point_events=events, report_events=report_events)
    for name, rows in tables.items(): c.write_table(output / f"{name}.csv", rows)
    store(output / "summary.json", dict(equal_record_ap_by_seed=[dict(seed=seed, ap=.4) for seed in c.SEEDS],
        mean=.4, sample_sd=0., interpretation="TAGGED FIXTURE ONLY"))
    store(output / "evaluation_receipt.json", dict(status="COMPLETED", main_package=frozen["main_package"],
        data_manifest_sha256=common["data_manifest_sha256"], normal_fit_manifest_sha256=c.sha(fit / "normal_fit_manifest.json"),
        source_sha256=e.sources(), expected_events=52, all_predictions_precede_label_load=True,
        prediction_manifest_sha256=c.sha(output / "prediction_manifest.json"),
        table_sha256={name: c.sha(output / f"{name}.csv") for name in tables}, summary_sha256=c.sha(output / "summary.json")))
    # Local-phase producer-shaped byte fixtures: 432 full rows, including 72 primary cells.
    phase_output = Path(frozen["paths"]["phase"]); phase = phase_output / "local_phase"; phase.mkdir(parents=True)
    method_forms = [(arm, form) for arm in c.ARMS for form in c.FORMS] + [(method, "score") for method in c.BASELINES]
    metrics = [dict(replicate=seed, condition=condition, method=method, form=form, family=family, examples=2048,
        threshold_refit=False, ap=.5, alarm_fraction=0., clean_fpr=0., newly_alarming_fraction=0., max_original_benign_alarm_fraction=.05)
        for seed in c.REPLICATES for condition in c.CONDITIONS for method, form in method_forms for family in c.PHASES]
    summary = [dict(condition=condition, method=method, form=form, family=family, replicates=3, ap_mean=.5, ap_sd=0.,
        alarm_fraction_mean=0., alarm_fraction_sd=0., clean_fpr_mean=0., clean_fpr_sd=0., newly_alarming_fraction_mean=0., newly_alarming_fraction_sd=0.)
        for condition in c.CONDITIONS for method, form in method_forms for family in c.PHASES]
    construction = [dict(replicate=seed, condition=condition, degrees=angle, duration=duration, start_seed=64000000+seed+duration,
        phase180_flip_max_difference=1e-7 if angle == 180 and duration == 128 else None)
        for seed in c.REPLICATES for condition in c.CONDITIONS for angle in (45, 180) for duration in (32, 128)]
    for name, rows in dict(metrics=metrics, summary=summary, construction=construction).items(): c.write_table(phase / f"{name}.csv", rows)
    for kind in ("scores", "starts"):
        for seed in c.REPLICATES:
            for condition in c.CONDITIONS: bytes_file(phase / f"{kind}-{seed}-{condition}.npz")
    for name in ("phase_sensitivity.png", "phase_sensitivity.pdf"): bytes_file(phase / name)
    store(phase / "data_prediction_sha256.json", dict(tag="fixture-only"))
    local = dict(status="COMPLETED", angles=[45, 180], durations=[32, 128], new_fits=0, normal_thresholds_reused=True,
        separate_from_historical_replay=True, output_sha256={str(path.relative_to(phase)): c.sha(path) for path in phase.iterdir()})
    store(phase / "manifest.json", local)
    store(phase_output / "replay_gate.json", dict(passed=True, all_original_score_arrays_recomputed=True))
    replay = dict(status="COMPLETED", new_fits=0, archived_fits=18, archived_updates_per_fit=1280, cpu_only=False, local_phase_executed=True,
        historical_archive_manifest_sha256=c.sha(archive / "manifest.json"),
        source_sha256={name: c.sha(c.HERE / name) for name in ("synthetic_replay.py", "SYNTHETIC_REPLAY.md")},
        output_sha256={str(path.relative_to(phase_output)): c.sha(path) for path in phase_output.rglob("*") if path.is_file()})
    store(phase_output / "manifest.json", replay)
    workers = [dict(stage=stage, id=row["id"], checkpoint_choice=row["checkpoint_choice"])
        for row in s.unique_candidates(folder) for stage in (("normal",) if row["variant"] == "none" else ("normal", "attack"))]
    store(folder / "worker_plan.json", dict(jobs=workers, submissions_made=False))
    tasks = [(stage, None, None) for stage in c.STAGES if stage not in {"prior-normal", "prior-attack"}]
    tasks += [("prior-"+row["stage"], row["id"], row["checkpoint_choice"]) for row in workers]
    for stage, candidate, choice in tasks:
        paths = {"prior-summarize": folder / "summary", "e-fit": fit, "e-attack": output, "local-phase": phase_output}
        products = {str(path): c.sha(path) for path in paths[stage].rglob("*") if path.is_file()} if stage in paths else {str(token): c.sha(token)}
        key = c.stage_key(stage, candidate, choice)
        job_execution = None
        if stage in c.GPU_STAGES | c.CPU_STAGES:
            gpu = "0" if stage in c.GPU_STAGES else "cpu"
            identity = dict(name=key, pid=12345, hostname="fixture-container", gpu=gpu, cuda_visible_devices="0" if gpu == "0" else "",
                slurm_job_id=None, command=["fixture-wrapper-child", stage], threads=2, parent_commit="fixture-source")
            job = store(root / "jobs" / key / "receipt.json", dict(status="COMPLETED", exit_code=0, **identity))
            job_execution = dict(path=str(job), identity=identity)
        store(package / f"runs/{key}/receipt.json", dict(status="COMPLETED", exit_code=0, stage=stage,
            main_package_sha256=frozen["main_package"]["sha256"], freeze_sha256=c.sha(package / "freeze.json"),
            source_sha256={}, command=c.command(frozen, stage, candidate, choice), output_sha256=products, hostname="fixture-container",
            job_execution=job_execution))
    return package, frozen, prior, fitted


class AdapterChecks(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="enhancement-fixture-not-experiment-")
        self.root = Path(self.temp.name)

    def tearDown(self):
        self.temp.cleanup()

    def prepared(self):
        package, frozen, prior, fitted = fixture(self.root)
        stack = ExitStack()
        stack.enter_context(patch.object(c, "load_package", return_value=frozen))
        stack.enter_context(patch.object(s, "load_package", return_value=prior))
        stack.enter_context(patch.object(s, "attack_barrier"))
        stack.enter_context(patch.object(s, "normal_barrier", return_value={}))
        stack.enter_context(patch.object(s, "attack_products", return_value={}))
        stack.enter_context(patch.object(e, "validate_fit", return_value=fitted))
        self.addCleanup(stack.close)
        return package, frozen, prior, fitted

    def test_gate_rejects_analysis_missing_final_failed_and_fixture_before_run(self):
        payload = dict(status="COMPLETED", scope="complete_main_package", final_main_package=True, artifacts=[c.descriptor(bytes_file(self.root / "a"))])
        for change in (dict(scope="main_analysis_before_cases"), dict(final_main_package=False), dict(status="RUNNING"), dict(fixture_only=True)):
            path = store(self.root / "main.json", {**payload, **change})
            with patch.object(c.subprocess, "run") as launch:
                with self.assertRaises(ValueError): c.freeze(path, self.root / "must-not-exist")
                launch.assert_not_called()
            self.assertFalse((self.root / "must-not-exist").exists())
        path = store(self.root / "main.json", payload); gate = c.final_gate(path)
        self.assertEqual(gate["sha256"], c.sha(path))
        (self.root / "a").write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "Artifact changed"): c.final_gate(path)

    def test_gate_rejects_duplicate_artifact_paths(self):
        member = c.descriptor(bytes_file(self.root / "a"))
        path = store(self.root / "main.json", dict(status="COMPLETED", scope="complete_main_package", final_main_package=True, artifacts=[member, member]))
        with self.assertRaisesRegex(ValueError, "Duplicate"): c.final_gate(path)

    def test_freeze_and_delegated_gate_bind_exact_final_receipt(self):
        results = self.root / "results"; data = results / "prepared-v2"
        store(data / "manifest.json", {"tag": "metadata fixture only"})
        common = dict(length=256, batch_size=32, updates=8000, draws=8, data_manifest_sha256=c.sha(data / "manifest.json"))
        primary = store(results / "inference/all/checkpoint_freeze.json", dict(block="all", common=common, data_dir=str(data)))
        inference = store(primary.parent / "package_receipt.json", dict(status="COMPLETED"))
        job = store(results / "jobs/fit-main-B-frequency-2021/receipt.json", dict(status="COMPLETED", gpu="0", hostname="fixture-container"))
        extra = bytes_file(self.root / "large-output-placeholder")
        archive = results / "historical/synthetic-13911960"; store(archive / "manifest.json", {"tag": "fixture archive"})
        main = store(self.root / "final-main.json", dict(status="COMPLETED", scope="complete_main_package", final_main_package=True,
            common=common, component_receipts={"inference": c.descriptor(inference)},
            artifacts=[c.descriptor(path) for path in (primary, inference, job, extra)]))
        package = results / "enhancement-fixture"
        with patch.object(c, "OUT", results), patch.object(c, "source_freeze", return_value={}), patch.object(c, "sources", return_value={}):
            frozen = c.freeze(main, package)
            self.assertEqual(c.load_package(package), frozen)
            self.assertEqual(frozen["allocated_container_hosts"], ["fixture-container"])
            self.assertEqual(len(c.read(package / "commands.json")["stages"]), len(c.STAGES))
            extra.write_bytes(b"changed after freeze")
            # The delegated path checks exact receipt identity; the unchanged
            # existing producer barrier performs the full member check next.
            self.assertEqual(c.load_package(package, authenticate_main_artifacts=False), frozen)
            with self.assertRaisesRegex(ValueError, "artifact changed"):
                e.package_gate(main)
            with self.assertRaisesRegex(ValueError, "Artifact changed"):
                c.load_package(package)

    def test_commands_are_existing_producers_with_frozen_paths_and_no_extra_fit(self):
        _, frozen, _, _ = self.prepared()
        for stage in c.STAGES:
            args = ("prior-physical-2021", "best") if stage in {"prior-normal", "prior-attack"} else ()
            argv = c.command(frozen, stage, *args)
            self.assertEqual(argv[0], frozen["python"])
            self.assertNotIn("--resume", argv)
        self.assertIn("--include-local-phase", c.command(frozen, "local-phase"))
        self.assertIn("freeze", c.command(frozen, "physical-freeze"))
        with self.assertRaises(ValueError): c.command(frozen, "prior-attack", "prior-none-2021", "best")

    def test_compute_rejects_login_or_missing_wrapper_before_subprocess(self):
        package, _, _, _ = self.prepared()
        shutil.rmtree(package / "runs/prior-normal-prior-physical-2021-best")
        with patch.object(c.subprocess, "run") as launch:
            with self.assertRaisesRegex(ValueError, "job-name"): c.run(package, "prior-normal", "prior-physical-2021", "best")
            launch.assert_not_called()
        self.assertFalse((package / "runs/prior-normal-prior-physical-2021-best").exists())

    def test_full_fixture_assembly_preserves_negative_zero_and_all_cells(self):
        package, _, _, _ = self.prepared()
        receipt = c.assemble(package)
        self.assertTrue(receipt["final_enhancement_package"])
        self.assertEqual(receipt["total_formal_fit_identities"], 45)
        self.assertFalse(receipt["new_statistics_or_selection"])
        points = c.table(package / "summary/physical_point_metrics.csv")
        self.assertEqual(len(points), 96)
        contrast = c.table(package / "summary/physical_point_contrast_summary.csv")
        self.assertTrue(all(row["negative"] == "3" for row in contrast if row["metric"] == "ap" and row["contrast"] == "physical_minus_none"))
        self.assertTrue(all(row["zero"] == "3" for row in contrast if row["metric"] == "ap" and row["contrast"] == "physical_minus_shuffled"))
        phase = c.table(package / "summary/local_phase_metrics.csv")
        self.assertEqual(len(phase), 432)
        self.assertEqual(len([row for row in phase if row["method"] in c.ARMS and row["form"] == "joint"]), 72)
        self.assertEqual(len(c.table(package / "summary/e_only_point_metrics.csv")), 12)
        self.assertEqual(c.assemble(package), receipt)
        (package / "summary/e_only_point_metrics.csv").write_text("tampered\n")
        with self.assertRaisesRegex(ValueError, "Artifact changed"): c.assemble(package)

    def test_cross_main_physical_package_fails(self):
        package, frozen, prior, _ = self.prepared(); prior["main_package"] = {"sha256": "other"}
        store(Path(frozen["paths"]["prior"]) / "checkpoint_freeze.json", prior)
        with self.assertRaisesRegex(ValueError, "another main"): c.assemble(package)
        self.assertFalse((package / "summary").exists())

    def test_cross_main_e_only_package_fails(self):
        package, frozen, _, _ = self.prepared()
        path = Path(frozen["paths"]["e_results"]) / "evaluation_receipt.json"; value = c.read(path)
        value["main_package"] = {"sha256": "other"}; store(path, value)
        with self.assertRaisesRegex(ValueError, "E-only evaluation identity"): c.assemble(package)

    def test_phase_without_adapter_receipt_is_rejected(self):
        package, _, _, _ = self.prepared()
        (package / "runs/local-phase/receipt.json").unlink()
        with self.assertRaises(FileNotFoundError): c.assemble(package)

    def test_phase_adapter_other_main_and_incomplete_job_rejected(self):
        package, frozen, _, _ = self.prepared()
        path = package / "runs/local-phase/receipt.json"; original = c.read(path)
        store(path, {**original, "main_package_sha256": "other"})
        with self.assertRaisesRegex(ValueError, "another main"): c.assemble(package)
        store(path, original)
        job = Path(original["job_execution"]["path"]); value = c.read(job); value["status"] = "RUNNING"; store(job, value)
        with self.assertRaisesRegex(ValueError, "job did not complete"): c.assemble(package)

    def test_changed_phase_output_and_incomplete_execution_not_silently_accepted(self):
        package, frozen, _, _ = self.prepared()
        path = package / "runs/local-phase/receipt.json"; original = c.read(path)
        store(path, {**original, "status": "FAILED"})
        with self.assertRaisesRegex(ValueError, "did not complete"): c.run(package, "local-phase")
        store(path, original)
        Path(frozen["paths"]["phase"]).joinpath("local_phase/metrics.csv").write_text("tampered\n")
        with self.assertRaisesRegex(ValueError, "Missing/changed"): c.assemble(package)

    def test_all_compute_wrappers_must_finish_after_producer_receipts(self):
        package, frozen, _, _ = self.prepared()
        stages = [(stage, None, None) for stage in c.GPU_STAGES | c.CPU_STAGES if stage not in {"prior-normal", "prior-attack"}]
        stages += [("prior-normal", "prior-physical-2021", "best"), ("prior-attack", "prior-generic-3021", "terminal")]
        for stage, candidate, choice in stages:
            run = c.read(package / "runs" / c.stage_key(stage, candidate, choice) / "receipt.json")
            job = Path(run["job_execution"]["path"]); original = c.read(job)
            for status in ("RUNNING", "FAILED"):
                store(job, {**original, "status": status})
                with self.assertRaisesRegex(ValueError, "job did not complete"):
                    c.verified_job(package, frozen, c.Products(), stage, candidate, choice)
            store(job, original)
        run = c.read(package / "runs/e-fit/receipt.json"); job = Path(run["job_execution"]["path"])
        original = c.read(job); store(job, {**original, "status": "RUNNING"})
        with self.assertRaisesRegex(ValueError, "job did not complete"): c.assemble(package)
        self.assertFalse((package / "summary").exists())

    def test_matrix_rejects_missing_whole_seed_duplicate_and_extra_cell(self):
        expected = [(s, r) for s in c.SEEDS for r in ("test1", "test2")]
        rows = [dict(seed=s, record=r) for s, r in expected]
        c.matrix(rows, ("seed", "record"), expected, "fixture")
        for changed in (rows[:-2], rows[:-1]+[rows[0]], rows+[dict(seed=999, record="test1")]):
            with self.assertRaisesRegex(ValueError, "Missing/duplicate/unexpected"): c.matrix(changed, ("seed", "record"), expected, "fixture")

    def test_phase_missing_cell_even_with_updated_hashes_fails(self):
        package, frozen, _, _ = self.prepared(); output = Path(frozen["paths"]["phase"]); phase = output / "local_phase"
        path = phase / "metrics.csv"; c.write_table(path, c.table(path)[:-1])
        local = c.read(phase / "manifest.json"); local["output_sha256"]["metrics.csv"] = c.sha(path); store(phase / "manifest.json", local)
        replay = c.read(output / "manifest.json")
        for name in ("local_phase/metrics.csv", "local_phase/manifest.json"): replay["output_sha256"][name] = c.sha(output / name)
        store(output / "manifest.json", replay)
        run_path = package / "runs/local-phase/receipt.json"; run = c.read(run_path)
        run["output_sha256"] = {str(p): c.sha(p) for p in output.rglob("*") if p.is_file()}; store(run_path, run)
        with self.assertRaisesRegex(ValueError, "local phase cell"): c.assemble(package)


if __name__ == "__main__":
    unittest.main(verbosity=2)
