"""Stubbed prior-wrapper lifecycle checks; no data, model updates, or GPU."""
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

from . import prior_train as prior


class PriorLifecycleChecks(unittest.TestCase):
    def arguments(self, out):
        return ["prior_train", "--data-dir", "unused", "--out", str(out),
                "--input", "B", "--mask", "frequency", "--access", "ordinary",
                "--length", "256", "--updates", "2000", "--seed", "9001",
                "--device", "cpu", "--variant", "physical", "--strength", ".005"]

    def fake_train(self, args):
        out = Path(args.out)
        fit = dict(family="mask", updates=2000, best_update=1800, best_checkpoint="checkpoint.pt")
        prior.base.write_json(out / "fit.json", fit)
        prior.base.write_json(out / "status.json", dict(status="COMPLETED", updates=2000, best_update=1800))
        self.assertEqual(json.loads((out / "status.json").read_text())["status"], "TRAINED_AWAITING_DENSITY")
        return fit

    def test_density_failure_is_failed_and_restores_frozen_base_helpers(self):
        source, step, writer = prior.base.source_hashes, prior.base.synchronous_step, prior.base.write_json
        with tempfile.TemporaryDirectory(prefix="prior-density-failure-") as name:
            out = Path(name)
            with patch.object(sys, "argv", self.arguments(out)), \
                 patch.object(prior.base, "train", self.fake_train), \
                 patch.object(prior, "load_model", return_value=(None, None)), \
                 patch.object(prior, "validation_density", side_effect=RuntimeError("density failure")):
                with self.assertRaisesRegex(RuntimeError, "density failure"):
                    prior.main()
            status = json.loads((out / "status.json").read_text())
            self.assertEqual(status["status"], "FAILED")
            self.assertEqual(status["stage"], "validation_density")
            self.assertFalse((out / "density.json").exists())
            self.assertEqual(json.loads((out / "fit.json").read_text())["family"], "mask")
        self.assertIs(prior.base.source_hashes, source)
        self.assertIs(prior.base.synchronous_step, step)
        self.assertIs(prior.base.write_json, writer)

    def test_existing_different_specification_is_not_overwritten(self):
        with tempfile.TemporaryDirectory(prefix="prior-preserve-spec-") as name:
            out = Path(name)
            original = b'{"variant":"physical","strength":0.02,"design":{"original":true}}\n'
            status = b'{"status":"COMPLETED","original":true}\n'
            (out / "prior.json").write_bytes(original)
            (out / "status.json").write_bytes(status)
            with patch.object(sys, "argv", self.arguments(out)), patch.object(prior.base, "train") as train:
                with self.assertRaisesRegex(ValueError, "existing prior specification differs"):
                    prior.main()
                train.assert_not_called()
            self.assertEqual((out / "prior.json").read_bytes(), original)
            self.assertEqual((out / "status.json").read_bytes(), status)

    def test_complete_only_after_density_and_augmented_fit_receipts(self):
        with tempfile.TemporaryDirectory(prefix="prior-complete-") as name:
            out = Path(name)
            density = dict(expected_offdiagonal_density=.4, by_record={"train1":.39, "train2":.41})
            def inspect_status(*args):
                self.assertEqual(json.loads((out / "status.json").read_text())["status"], "TRAINED_AWAITING_DENSITY")
                return density
            with patch.object(sys, "argv", self.arguments(out)), \
                 patch.object(prior.base, "train", self.fake_train), \
                 patch.object(prior, "load_model", return_value=(None, None)), \
                 patch.object(prior, "validation_density", side_effect=inspect_status):
                prior.main()
            status = json.loads((out / "status.json").read_text())
            fit = json.loads((out / "fit.json").read_text())
            self.assertEqual(status["status"], "COMPLETED")
            self.assertEqual(fit["family"], "physical")
            self.assertEqual(fit["validation_density"], density)
            self.assertEqual(json.loads((out / "density.json").read_text()), density)
            self.assertEqual(status["density_sha256"], prior.base.sha256(out / "density.json"))
            self.assertEqual(status["fit_sha256"], prior.base.sha256(out / "fit.json"))


if __name__ == "__main__":
    unittest.main(verbosity=2)
