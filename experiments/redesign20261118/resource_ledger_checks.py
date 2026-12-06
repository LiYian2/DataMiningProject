"""Small execution metadata fixtures; no production ledger, jobs or model data."""
import csv
import hashlib
import json
import datetime as dt
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from . import resource_ledger as r


def store(path, value):
    r.write(path, value); return path


def job(results, name, start, seconds, *, gpu="0", module="train", output="fits/B", status="COMPLETED", updates=2000):
    base = dt.datetime(2026, 1, 1, tzinfo=dt.timezone.utc)
    command = ["python", "-m", "experiments.redesign20261118."+module, "--out", str(results/output), "--updates", str(updates)]
    value = dict(name=name, hostname="fixture-container", gpu=gpu, cuda_visible_devices="0", command=command,
        threads=2, pid=123, parent_commit="fixture-source", status=status, started_utc=(base+dt.timedelta(seconds=start)).isoformat())
    if seconds is not None:
        value.update(seconds=seconds, ended_utc=(base+dt.timedelta(seconds=start+seconds)).isoformat(), exit_code=0 if status == "COMPLETED" else 1)
    if gpu == "slurm": value["slurm_job_id"] = "fixture-slurm"
    store(results/"jobs"/name/"receipt.json", value)
    return value


def fixture(root):
    results = root/"results/redesign20261118"
    job(results, "pilot-a-2000", 0, 10, output="pilots/budget/a")
    value = job(results, "pilot-a-4000", 20, 10, output="pilots/budget/a", updates=4000)
    value["command"] += ["--resume"]; store(results/"jobs/pilot-a-4000/receipt.json", value)
    job(results, "parallel", 5, 10, output="fits/parallel")
    job(results, "failed", 40, 5, output="fits/failed", status="FAILED")
    job(results, "debug", 0, 100, gpu="slurm", module="cost", output="cost-debug")
    job(results, "baseline-debug", 0, 20, gpu="slurm", module="baseline_cost", output="baseline-debug")
    old = job(results, "official-old", 50, None, module="official", output="official/score-2021", status="RUNNING")
    admission = store(results/"admission.json", {"metadata": "fixture admission only"})
    store(results/"official/score-2021/superseded.json", dict(status="SUPERSEDED", queue_state="finished",
        original_training_completed=False, artifacts_preserved=True, original_job_receipt=old,
        job_info="Time running: 4067.568359s\n", admission=str(admission), admission_sha256=r.sha(admission),
        ended_utc="2026-01-01T02:00:00+00:00"))
    job(results, "pending-native", 100, None, status="RUNNING", output="fits/pending")
    # A progress-copy receipt is deliberately ignored by the direct-only scanner.
    store(results/"evidence/snapshot/jobs/copy/receipt.json", dict(name="not-native", seconds=999999, status="COMPLETED"))
    marker = root/"authenticated-final-placeholder"; marker.write_text("TAGGED FIXTURE; NOT EXPERIMENT RESULTS")
    descriptor = dict(path=str(marker), sha256=r.sha(marker))
    main = store(root/"main.json", dict(status="COMPLETED", scope="complete_main_package", final_main_package=True, artifacts=[descriptor]))
    enhancement = store(root/"enhancement.json", dict(status="COMPLETED", scope="complete_enhancement_package", final_enhancement_package=True,
        main_package=dict(path=str(main), sha256=r.sha(main)), artifacts=[descriptor]))
    return results, main, enhancement


class ResourceChecks(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="resource-ledger-fixture-not-results-")
        self.root = Path(self.temp.name)
        self.results, self.main, self.enhancement = fixture(self.root)

    def tearDown(self): self.temp.cleanup()

    def test_native_segments_and_interval_union_are_distinct(self):
        rows, raw = r.inventory(self.results, {})
        tables, summary = r.accounting(rows)
        self.assertEqual(len(rows), 8)
        self.assertEqual(len(raw), 8)
        self.assertNotIn("not-native", [row["name"] for row in rows])
        gpu = tables["container_gpu_coverage"][0]
        self.assertAlmostEqual(gpu["union_known_wrapper_interval_hours"]*3600, 30)
        self.assertAlmostEqual(gpu["summed_known_wrapper_hours"]*3600, 35)
        self.assertEqual(summary["slurm_GPU_selected_jobs_excluded_from_union"], 2)
        self.assertAlmostEqual(summary["summed_known_GPU_workload_worker_hours"]*3600, 135)
        self.assertAlmostEqual(summary["summed_known_CPU_workload_worker_hours"]*3600, 20)
        self.assertEqual(summary["failed_job_names"], ["failed"])

    def test_superseded_running_is_not_completed_or_unbounded(self):
        rows, _ = r.inventory(self.results, {}); tables, summary = r.accounting(rows)
        old = next(row for row in rows if row["name"] == "official-old")
        self.assertEqual(old["native_status"], "RUNNING")
        self.assertEqual(old["effective_status"], "SUPERSEDED")
        self.assertIsNone(old["native_wrapper_seconds"])
        self.assertEqual(old["tsp_observed_running_seconds"], 4067.568359)
        self.assertFalse(old["included_in_container_union"])
        self.assertEqual(summary["unresolved_job_names"], ["pending-native"])
        self.assertFalse(summary["native_duration_accounting_complete"])
        self.assertIsNone(next(row for row in tables["category_summary"] if row["effective_status"] == "SUPERSEDED")["summed_known_wrapper_hours"])

    def test_continuous_pilot_trajectory_and_wrapper_segments(self):
        rows, _ = r.inventory(self.results, {}); tables, _ = r.accounting(rows)
        selected = [row for row in tables["trajectories"] if row["category"] == "continuous_budget_pilot"]
        self.assertEqual(len(selected), 1)
        self.assertEqual(selected[0]["wrapper_segments"], 2)
        self.assertEqual(selected[0]["maximum_requested_update_budget"], 4000)
        self.assertAlmostEqual(selected[0]["summed_known_wrapper_hours"]*3600, 20)

    def test_missing_native_receipt_and_duration_remain_NA(self):
        (self.results/"jobs/missing").mkdir()
        result = r.build(self.results, self.main, self.enhancement, self.root/"ledger")
        self.assertEqual(result["status"], "COMPLETED")
        self.assertFalse(result["native_duration_accounting_complete"])
        self.assertIn("missing", result["unresolved_job_names"])
        with (self.root/"ledger/jobs.csv").open() as stream: rows = list(csv.DictReader(stream))
        self.assertEqual(next(row for row in rows if row["name"] == "missing")["native_wrapper_seconds"], "NA")
        self.assertFalse(result["labels_models_or_performance_arrays_loaded"])
        self.assertTrue(all(r.sha(item["path"]) == item["sha256"] for item in result["artifacts"]))

    def test_own_wrapper_running_is_explained_and_not_imputed(self):
        job(self.results, "ledger-self", 200, None, gpu="cpu", module="resource_ledger", status="RUNNING")
        with patch.object(r.os, "getppid", return_value=123): rows, _ = r.inventory(self.results, {})
        _, summary = r.accounting(rows)
        self.assertEqual(summary["self_accounting_job_names"], ["ledger-self"])
        self.assertNotIn("ledger-self", summary["unresolved_job_names"])
        self.assertIsNone(next(row for row in rows if row["name"] == "ledger-self")["native_wrapper_seconds"])

    def test_live_receipt_updates_do_not_invalidate_captured_inventory(self):
        value = job(self.results, "ledger-self", 200, None, gpu="cpu", module="resource_ledger", status="RUNNING")
        with patch.object(r.os, "getppid", return_value=123):
            result = r.build(self.results, self.main, self.enhancement, self.root/"ledger")
        source = self.results/"jobs/ledger-self/receipt.json"
        self.assertNotIn(str(source), result["input_sha256"])
        self.assertNotIn(str(self.results/"jobs/pending-native/receipt.json"), result["input_sha256"])
        self.assertIn(str(self.results/"jobs/official-old/receipt.json"), result["input_sha256"])
        captured = next(row for row in r.read(self.root/"ledger/native_inventory.json")["jobs"] if row["native_receipt"]["name"] == "ledger-self")
        self.assertFalse(captured["strict_immutable_input"])
        self.assertEqual(hashlib.sha256(captured["raw_receipt_text"].encode()).hexdigest(), captured["receipt_sha256"])
        self.assertEqual(json.loads(captured["raw_receipt_text"])["status"], "RUNNING")
        self.assertIsNotNone(r.timestamp(captured["observed_utc"]))
        store(source, {**value, "status": "COMPLETED", "exit_code": 0, "seconds": 1., "ended_utc": "2026-01-01T00:03:21+00:00"})
        r.io.check_hashes(result["input_sha256"])
        self.assertTrue(all(r.sha(item["path"]) == item["sha256"] for item in result["artifacts"]))
        self.assertIsNone(captured["derived"]["native_wrapper_seconds"])

    def test_known_model_checks_is_a_debug_check_without_fit_inference(self):
        value = dict(name="preflight-gpu0", gpu="0", command=["python", "-m", "experiments.redesign20261118.model_checks"])
        category = r.classify(value, self.root)
        self.assertEqual(category["category"], "normal_debug_check")
        self.assertEqual(category["trajectory"], "")

    def test_final_gate_and_same_main_required(self):
        value = r.read(self.main); value["final_main_package"] = False; store(self.main, value)
        with self.assertRaisesRegex(ValueError, "final main"): r.build(self.results, self.main, self.enhancement, self.root/"blocked")
        self.assertFalse((self.root/"blocked").exists())
        value["final_main_package"] = True; store(self.main, value)
        enhancement = r.read(self.enhancement); enhancement["main_package"]["sha256"] = "other"; store(self.enhancement, enhancement)
        with self.assertRaisesRegex(ValueError, "another main"): r.build(self.results, self.main, self.enhancement, self.root/"blocked")

    def test_artifact_tamper_or_changed_superseded_native_rejected(self):
        (self.root/"authenticated-final-placeholder").write_text("changed")
        with self.assertRaisesRegex(ValueError, "changed final"): r.build(self.results, self.main, self.enhancement, self.root/"blocked")
        path = self.results/"jobs/official-old/receipt.json"; value = r.read(path); value["status"] = "COMPLETED"; store(path, value)
        with self.assertRaisesRegex(ValueError, "superseded preserved"): r.inventory(self.results, {})

    def test_union_overlapping_touching_disjoint_and_negative(self):
        self.assertEqual(r.union_intervals([(1, 3), (2, 4), (4, 5), (9, 10)]), [(1, 5), (9, 10)])
        with self.assertRaises(ValueError): r.union_intervals([(2, 1)])


if __name__ == "__main__": unittest.main(verbosity=2)
