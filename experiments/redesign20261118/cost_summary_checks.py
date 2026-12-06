"""Temporary 23-method cost-table integration; no model or real array reads."""
import csv
from pathlib import Path
import tempfile
import unittest

from . import cost_summary
from .main_package_integration_checks import PackageFixture, alter, package, write


def measurements(path, coefficients, *, optional_loo=False):
    """Linear sequences have independently known median25.5, p9547.55, max50."""
    path = Path(path)
    rows = []
    for index in range(50):
        row = dict(measurement=index, record="train1" if index < 25 else "train2", start=index*256)
        row.update({key: coefficient*(index+1) for key, coefficient in coefficients.items()})
        if optional_loo and "loo_fit_rms_additional_readout_ms" not in row:
            row["loo_fit_rms_additional_readout_ms"] = None
        rows.append(row)
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    return {key: dict(median=25.5*coefficient, p95=47.55*coefficient, maximum=50*coefficient)
            for key, coefficient in coefficients.items()}


class CostFixture(PackageFixture):
    def __init__(self, root):
        super().__init__(root)
        self.coefficients = dict(preprocessing_ms=1., inference_including_transfer_and_scoring_ms=2.,
                                 report_readout_ms=1., total_ms=4.)
        candidates = {row["id"]: row for row in self.catalogs["best"] if row["seed"] == 2021}
        for filename in self.spec["neural_cost"]:
            path = Path(filename); cell = candidates[path.parent.name.removeprefix("cost-formal-").removesuffix("-v1")]
            coefficients = self.coefficients | dict(peak_gpu_allocated_bytes=2**20, peak_gpu_reserved_bytes=2**21)
            plain = measurements(path.parent / "measurements.csv", coefficients)
            # Separate instrumented total deliberately differs and must not be added.
            detailed = measurements(path.parent / "stage_measurements.csv", coefficients | dict(total_ms=8., model_forward_ms=3.))
            views = 1 if cell["access"] == "ordinary" else 15
            alter(path, seed=2021, input=cell["input"], main_uninstrumented=plain, separate_stage_profile=detailed,
                output_sha256={name: package.sha(path.parent / name) for name in ("measurements.csv", "stage_measurements.csv")},
                model_config=dict(seq_len=256, n_vars=29 if cell["input"] == "B" else 32, target_count=15,
                                  mask_mode=cell["mask"], access=cell["access"]),
                parameters=12345, access_views_per_window=views, forward_examples_per_request=8*views,
                hardware=dict(hostname="fixture-host", device="cuda:0"),
                gpu_snapshots=[dict(gpu=dict(name="fixture-GPU", driver_version="fixture-driver"), physical_uuid="fixture-UUID")])
        path = self.paths["baseline_cost"]; baseline = package.read(path)
        baseline["hardware"] = dict(hostname="fixture-host", device="cpu")
        for candidate in baseline["candidates"]:
            folder = path.parent / candidate["id"]
            coefficients = self.coefficients | ({"loo_fit_rms_additional_readout_ms": .125} if candidate["kind"] == "loo" else {})
            candidate["main_uninstrumented"] = measurements(folder / "measurements.csv", coefficients, optional_loo=True)
            candidate["measurements_sha256"] = package.sha(folder / "measurements.csv")
            write(folder / "receipt.json", {key: value for key, value in candidate.items() if key != "receipt_sha256"})
            candidate["receipt_sha256"] = package.sha(folder / "receipt.json")
        write(path, baseline)

    def consume(self):
        return cost_summary.run(self.spec_path, self.root / "cost-summary")


class CostSummaryChecks(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory(prefix="catch-cost-summary-fixture-", dir="/tmp")
        self.addCleanup(temporary.cleanup)
        self.fixture = CostFixture(Path(temporary.name))

    def test_all23_units_cpu_na_and_uninstrumented_total(self):
        f = self.fixture; receipt = f.consume(); output = f.root / "cost-summary"
        with (output / "method_costs.csv").open() as stream:
            rows = list(csv.DictReader(stream))
        self.assertEqual(len(rows), 23)
        self.assertEqual(len({row["id"] for row in rows}), 23)
        neural = [row for row in rows if row["method"] == "CATCH-based"]
        cpu = [row for row in rows if row["device"] == "CPU"]
        self.assertEqual((len(neural), len(cpu)), (10, 13))
        for row in rows:
            self.assertAlmostEqual(float(row["median_ms"]), 102.)
            self.assertAlmostEqual(float(row["p95_ms"]), 190.2)
            self.assertAlmostEqual(float(row["maximum_ms"]), 200.)
            self.assertEqual(int(row["input_slots"]), 29 if row["input"] == "B" else 32)
        for row in neural:
            self.assertEqual(float(row["peak_allocated_MiB"]), 50.)
            self.assertEqual(float(row["peak_reserved_MiB"]), 100.)
            self.assertEqual(int(row["model_examples_per_request"]), 8 if row["access"] == "ordinary" else 120)
        self.assertTrue(all(row["peak_allocated_MiB"] == row["peak_reserved_MiB"] == "" for row in cpu))
        markdown = (output / "METHOD_COSTS.md").read_text()
        self.assertEqual(markdown.count("| NA |"), 13)
        self.assertIn("31 observed", markdown)
        self.assertFalse(receipt["label_or_prediction_arrays_loaded"])
        for row in receipt["artifacts"]:
            self.assertEqual(package.sha(row["path"]), row["sha256"])

    def test_raw_csv_tampering_rejected(self):
        f = self.fixture; path = Path(f.spec["neural_cost"][0]).parent / "measurements.csv"
        original = path.read_text(); path.write_text(original.replace("0,train1,0,", "0,train1,1,", 1))
        self.assertEqual(path.stat().st_size, len(original.encode()))
        with self.assertRaisesRegex(ValueError, "Artifact changed"):
            f.consume()

    def test_nonselected_checkpoint_rejected(self):
        f = self.fixture; path = Path(f.spec["neural_cost"][0]); value = package.read(path)
        row = next(row for row in package.read(f.freeze)["fits"]
                   if row["checkpoints"]["best"]["checkpoint_sha256"] == value["checkpoint_sha256"])
        alter(path, checkpoint_sha256=row["checkpoints"]["terminal"]["checkpoint_sha256"])
        with self.assertRaisesRegex(ValueError, "Wrong or duplicate neural checkpoint"):
            f.consume()

    def test_different_draw_count_rejected(self):
        f = self.fixture; alter(f.spec["neural_cost"][0], draws=16)
        with self.assertRaisesRegex(ValueError, "Neural cost protocol differs"):
            f.consume()

    def test_reported_statistic_recomputed(self):
        f = self.fixture; path = Path(f.spec["neural_cost"][0]); cost = package.read(path)
        cost["main_uninstrumented"]["total_ms"]["median"] = 103.; write(path, cost)
        with self.assertRaisesRegex(ValueError, "Reported measurement differs"):
            f.consume()

    def test_receipt_identity_cannot_be_relabeled(self):
        f = self.fixture; alter(f.spec["neural_cost"][0], seed=3021)
        with self.assertRaisesRegex(ValueError, "Neural cost model identity differs"):
            f.consume()

    def test_thirty_entries_require_exact_registry(self):
        f = self.fixture; frozen = package.read(f.freeze)
        rows = [index for index, row in enumerate(frozen["fits"]) if row["seed"] != 2021]
        frozen["fits"][rows[0]] = frozen["fits"][rows[1]]; write(f.freeze, frozen)
        with self.assertRaisesRegex(ValueError, "Complete thirty-fit freeze required"):
            f.consume()

    def test_nested_baseline_identity_matches_original_fit(self):
        f = self.fixture; parent = f.paths["baseline_cost"]; baseline = package.read(parent)
        candidate = baseline["candidates"][0]
        child = parent.parent / candidate["id"] / "receipt.json"
        alter(child, seed=9999)
        candidate["receipt_sha256"] = package.sha(child); write(parent, baseline)
        with self.assertRaisesRegex(ValueError, "Nested baseline model identity differs"):
            f.consume()

    def test_access_request_count_matches_contract(self):
        f = self.fixture
        path = next(Path(path) for path in f.spec["neural_cost"] if "access-controller-hidden" in path)
        alter(path, forward_examples_per_request=8)
        with self.assertRaisesRegex(ValueError, "Neural cost model identity differs"):
            f.consume()


if __name__ == "__main__":
    unittest.main()
