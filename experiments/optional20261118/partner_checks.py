"""Analytic/software fixtures only; no formal fit, calibration or test is read."""
from __future__ import annotations
import hashlib
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score

from . import partner_data as d
from . import partner_common as c
from . import partner_models as m
from . import partner_run as run
from .partner_summary import validate_tables, contrasts, grouped, audit_saved_scores, audit_calibration
from experiments.redesign20261118.model import initialize_model, paired_gumbels, state_digest, mask_statistics


def fake_tables():
    """Deliberately artificial table-schema fixture; never written as real results."""
    metrics = []; benign = []
    for cell in d.cells():
        kinds = [(choice, "CATCH", form) for choice in d.SPEC["choices"] for form in ("TIME", "FREQ", "JOINT")]
        if cell["arm"] == "frequency":
            kinds += [("normal_fit", name, "diagnostic") for name in d.SPEC["baseline_names"]]
        for choice, method, form in kinds:
            available = not (method == "known_relation" and cell["condition"] == "none")
            base = .05 + .01*cell["replicate"]
            effect = (.01 if cell["condition"] == "same" else -.01) if cell["arm"] == "frequency" else 0
            key = dict(**cell, choice=choice, method=method, score_form=form, available=available)
            for family in d.FAMILIES:
                if family in d.BENIGN:
                    benign.append(dict(**key, family=family, clean_fpr=.05 if available else None,
                                       benign_fpr=.05 if available else None, newly_alarming_fraction=0. if available else None))
                else:
                    for prevalence in (.05, .5):
                        metrics.append(dict(**key, family=family, prevalence_requested=prevalence,
                            prevalence_actual=int(prevalence*2048)/2048, records=2048, positive_records=int(prevalence*2048),
                            ap=base+effect if available else None, recall=.1 if available else None,
                            fpr=.05 if available else None, clean_fpr=.05 if available else None))
    return pd.DataFrame(metrics), pd.DataFrame(benign)


class PartnerChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def test_01_exact_matrix_and_disjoint_seeds(self):
        cells = d.cells()
        self.assertEqual(len(cells), 30)
        self.assertEqual(len({row["id"] for row in cells}), 30)
        for rep in range(1, 6):
            rows = [row for row in cells if row["replicate"] == rep]
            self.assertEqual({(row["condition"], row["arm"]) for row in rows}, {(x,y) for x in d.CONDITIONS for y in d.ARMS})
        self.assertNotIn(999, [row["data_seed"] for row in cells])
        self.assertEqual(len(set(d.OFFSETS.values())), 4)

    def test_02_target_and_nuisance_exact_pairing(self):
        values = {condition: d.normal(999, 17, condition) for condition in d.CONDITIONS}
        for condition in d.CONDITIONS:
            np.testing.assert_array_equal(values[condition][:, :, [0,3]], values["same"][:, :, [0,3]])
            self.assertEqual(values[condition].shape, (17,128,4))
        same, different = [np.fft.rfft(values[x].astype(float), axis=1) for x in ("same", "different")]
        for left, right in d.BANDS[:2]:
            np.testing.assert_allclose(same[:, left:right], different[:, left:right], atol=2e-6, rtol=1e-6)
        for left, right in d.BANDS[2:]:
            np.testing.assert_allclose(same[:, left:right, 1], different[:, left:right, 2], atol=2e-6, rtol=1e-6)

    def test_03_marginal_law_and_relation_construction(self):
        for condition in d.CONDITIONS:
            x = d.normal(999, 512, condition, dtype=np.float64)
            np.testing.assert_allclose(x.var(axis=(0,1)), np.ones(4), atol=.045)
            z = np.fft.rfft(x, axis=1)
            for band, (left, right) in enumerate(d.BANDS):
                target = z[:, left:right, 0].ravel(); expected = d.partner(condition, band)
                for channel in (1,2,3):
                    context = z[:, left:right, channel].ravel()
                    coherence = abs(np.vdot(target, context))/np.sqrt(np.vdot(target,target).real*np.vdot(context,context).real)
                    self.assertGreater(coherence, .9) if channel == expected else self.assertLess(coherence, .08)

    def test_04_spectral_and_benign_controls(self):
        for condition in d.CONDITIONS:
            x = d.normal(999, 33, condition)
            for row in d.construction_audit(x, condition):
                self.assertTrue(row["finite"])
                if row["preserves_whole_record_spectral_magnitude"]:
                    self.assertLess(row["magnitude_max_error"], 1e-5)
            scaler = d.fit_scaler(x); fitted = m.fit_baselines(x, scaler, condition)
            clean = m.baseline_scores(x, scaler, condition, fitted)
            for family in ("phase90_low", "phase90_high", "phase45_low", "phase45_high"):
                changed = m.baseline_scores(d.alter(x, family, condition), scaler, condition, fitted)
                np.testing.assert_allclose(clean["target_power"], changed["target_power"], rtol=1e-5, atol=1e-5)
            if condition == "none":
                self.assertIsNone(clean["known_relation"])
            else:
                for family in d.BENIGN:
                    changed = m.baseline_scores(d.alter(x, family, condition), scaler, condition, fitted)
                    np.testing.assert_allclose(clean["known_relation"], changed["known_relation"], rtol=1e-5, atol=1e-5)

    def test_05_fit_scaler_only_and_deterministic_splits(self):
        cell = dict(replicate=999, data_seed=999, condition="different")
        fit = d.split(cell, "fit", count=19); val = d.split(cell, "validation", count=19)
        self.assertNotEqual(d.array_sha(fit), d.array_sha(val))
        np.testing.assert_array_equal(fit, d.split(cell, "fit", count=19))
        scaled = d.standardize(fit, d.fit_scaler(fit))
        np.testing.assert_allclose(scaled.mean((0,1)), 0, atol=1e-6)
        np.testing.assert_allclose(scaled.std((0,1)), 1, atol=1e-6)

    def test_06_identical_initial_parameters_and_shared_mask(self):
        cells = [dict(replicate=999, model_seed=999, condition="same", arm=arm) for arm in d.ARMS]
        models = [initialize_model(m.config(cell), 999) for cell in cells]
        self.assertEqual(state_digest(models[0]), state_digest(models[1]))
        x = torch.from_numpy(d.normal(999, 3, "same"))
        ids = d.identities(cells[0], "fit", range(3))
        noise = paired_gumbels(999, ids, [-1]*3, 0, channel_ids=range(4))
        for model in models:
            model.eval(); out = model(x, gumbel_noise=noise)
            self.assertEqual(mask_statistics(out)["blocked_attention_max"], 0)
            self.assertTrue(torch.isfinite(out.prediction).all())
        shared = models[1](x, gumbel_noise=noise)
        self.assertTrue(torch.equal(shared.mask, shared.mask[:, :1].expand_as(shared.mask)))

    def test_07_tie_grouped_ap_and_nested_prevalence(self):
        y = np.array([0,1,1,0,0,1]); scores = np.array([0,0,1,1,2,2],float)
        self.assertAlmostEqual(m.average_precision(y, scores), average_precision_score(y, scores))
        cell = dict(data_seed=999)
        order = d.positive_order(cell); positive = order[:1024]
        row = m.detection_metrics(np.zeros(2048), np.ones(1024), positive, .05, .5)
        self.assertEqual(row["positive_records"], 102); self.assertEqual(row["ap"], 1); self.assertEqual(row["recall"], 1)
        self.assertEqual(row["fpr"], 0); self.assertEqual(row["prevalence_actual"], 102/2048)

    def test_08_summary_preserves_null_negative_and_five_pairs(self):
        metrics, benign = fake_tables(); validate_tables(metrics, benign)
        paired = contrasts(metrics)
        self.assertEqual(len(paired), 1500)
        self.assertTrue((paired.difference < 0).any()); self.assertTrue((paired.difference > 0).any())
        summary = grouped(paired, ["contrast","condition","reference_condition","choice","family","score_form","prevalence_requested"], ["difference"])
        self.assertEqual(len(summary), 300); self.assertTrue((summary.replicates == 5).all())
        with self.assertRaisesRegex(ValueError, "count"):
            validate_tables(metrics.iloc[:-1], benign)
        with self.assertRaisesRegex(ValueError, "five"):
            grouped(paired.iloc[1:], ["contrast","condition","reference_condition","choice","family","score_form","prevalence_requested"], ["difference"])

    def test_09_main_gate_rejects_intermediate_or_changed_artifacts(self):
        with tempfile.TemporaryDirectory() as name:
            root = Path(name); artifact = root / "a"; artifact.write_text("fixed")
            receipt = root / "receipt.json"
            value = dict(status="COMPLETED", scope="industrial_inference_evaluation", final_main_package=False, artifacts=[c.descriptor(artifact)])
            c.write(receipt, value)
            with self.assertRaisesRegex(ValueError, "final MAIN"):
                c.final_main(receipt)
            value.update(scope="complete_main_package", final_main_package=True); c.write(receipt, value)
            c.final_main(receipt)
            artifact.write_text("changed")
            with self.assertRaisesRegex(ValueError, "Changed input"):
                c.final_main(receipt)

    def test_10_completed_native_requires_completed_matching_outer_job(self):
        with tempfile.TemporaryDirectory() as name:
            root = Path(name); job = root / "job.json"; identity = dict(name="fixture", threads=2)
            for status in ("RUNNING", "FAILED"):
                c.write(job, dict(**identity, status=status, exit_code=0 if status == "RUNNING" else 1))
                with self.assertRaisesRegex(ValueError, "Outer job"):
                    c.verify_job(dict(path=str(job), identity=identity))
            c.write(job, dict(**identity, status="COMPLETED", exit_code=0))
            c.verify_job(dict(path=str(job), identity=identity))
            with self.assertRaisesRegex(ValueError, "identity"):
                c.verify_job(dict(path=str(job), identity=dict(name="other")))

    def test_11_native_input_and_output_tamper_rejected(self):
        with tempfile.TemporaryDirectory() as name:
            root = Path(name); (root / "freeze.json").write_text("freeze")
            source = root / "input"; source.write_text("frozen")
            out = root / "out"; out.mkdir(); (out / "scores").write_text("scores")
            frozen = dict(package=str(root), source_sha256={"fixture":"fixture"})
            value = dict(status="COMPLETED", stage="evaluate", scope="optional_partner_30", cell=None,
                freeze_sha256=c.sha(root / "freeze.json"), source_sha256=frozen["source_sha256"],
                output_sha256={"scores":c.sha(out / "scores")}, inputs=[c.descriptor(source)])
            c.write(out / "receipt.json", value); c.verify_receipt(out / "receipt.json", frozen, "evaluate", jobs=False)
            source.write_text("modified")
            with self.assertRaisesRegex(ValueError, "Changed input"):
                c.verify_receipt(out / "receipt.json", frozen, "evaluate", jobs=False)
            source.write_text("frozen"); (out / "scores").write_text("changed")
            with self.assertRaisesRegex(ValueError, "Changed native output"):
                c.verify_receipt(out / "receipt.json", frozen, "evaluate", jobs=False)

    def test_12_no_test_generation_before_all_thresholds(self):
        with tempfile.TemporaryDirectory() as name:
            frozen = dict(package=name)
            with patch.object(d, "split", side_effect=AssertionError("test generator must not run")) as generator:
                with self.assertRaises(FileNotFoundError):
                    run.evaluate(frozen, d.cells()[0], "cpu", "fixture")
                generator.assert_not_called()

    def test_13_training_smoke_code_cannot_read_calibration_or_test(self):
        with tempfile.TemporaryDirectory() as name:
            cell = dict(id="excluded-normal-fixture", replicate=999, data_seed=999, model_seed=999,
                        condition="same", arm="shared")
            original = d.split
            def normal_only(cell, role, **kwargs):
                self.assertIn(role, ("fit", "validation"))
                return original(cell, role, **kwargs)
            with patch.object(m, "split", side_effect=normal_only):
                result = m.train_cell(Path(name), cell, "cpu", smoke=True)
            self.assertTrue(result["fixture"]); self.assertEqual(result["updates"], 4)
            self.assertEqual(result["validation_points"], 2)
            self.assertTrue(np.isfinite(result["best_validation_mse"]))

    def test_14_foreign_fixture_not_reusable_as_formal(self):
        with tempfile.TemporaryDirectory() as name:
            root = Path(name); c.write(root / "receipt.json", dict(status="COMPLETED", fixture=True,
                scope="optional_partner_30", stage="fit"))
            with self.assertRaisesRegex(ValueError, "foreign"):
                c.verify_receipt(root / "receipt.json", {}, "fit")


    def test_15_normal_score_and_mask_profile_roundtrip(self):
        with tempfile.TemporaryDirectory() as name:
            folder = Path(name)
            cell = dict(id="excluded-score-fixture", replicate=999, data_seed=999, model_seed=999,
                        condition="different", arm="shared")
            model = initialize_model(m.config(cell), 999); checkpoint = folder / "model.pt"
            m.save_checkpoint(checkpoint, model, cell, 0, 0., state_digest(model), "fixture")
            fit = d.normal(999, 32, "different"); validation = d.normal(1000, 7, "different")
            scaler = d.fit_scaler(fit)
            scores, diagnostic = m.model_scores(checkpoint, validation, scaler, cell, "validation", range(7), "cpu")
            for values in scores.values():
                self.assertEqual(values.shape, (7,)); self.assertTrue(np.isfinite(values).all())
            np.testing.assert_array_equal(scores["JOINT"], scores["TIME"]+.05*scores["FREQ"])
            self.assertLess(diagnostic["decomposition_max_error"], 2e-6)
            profile = m.normal_mask_profile(checkpoint, validation, scaler, cell, "cpu")
            self.assertEqual(profile["sampled_across_patch_std"], 0)
            self.assertEqual(profile["blocked_attention_max"], 0)
            order = [6,3,0,5,1,4,2]
            shuffled, _ = m.model_scores(checkpoint, validation[order], scaler, cell, "validation", order, "cpu")
            original_noise = paired_gumbels(999, d.identities(cell, "validation", range(7)), [-1]*7, 0, channel_ids=range(4))
            reordered_noise = paired_gumbels(999, d.identities(cell, "validation", order), [-1]*7, 0, channel_ids=range(4))
            self.assertTrue(torch.equal(original_noise[order], reordered_noise))
            # Float32 batched operator layouts need not be byte-identical after
            # reordering. Exact stateless RNG identity is the pairing contract.
            np.testing.assert_allclose(scores["TIME"][order], shuffled["TIME"], rtol=1e-6, atol=1e-7)

    def test_16_independent_raw_score_replay_rejects_changed_metrics(self):
        cell = d.cells()[0]; indices = d.positive_order(cell)[:1024]
        clean = np.linspace(0,1,2048); changed = clean[indices]+.2; threshold = .95
        row = dict(**cell, choice="best", method="CATCH", score_form="TIME", family="phase90_low", available=True,
                   **m.detection_metrics(clean, changed, indices, .05, threshold))
        benign = pd.DataFrame([dict(**cell, choice="best", method="CATCH", score_form="TIME", family="common_phase90",
            available=True, threshold=threshold, clean_fpr=float((clean>threshold).mean()),
            benign_fpr=float((clean>threshold).mean()), newly_alarming_fraction=0.)])
        values = dict(positive_indices=indices, best_CATCH_TIME_clean=clean, best_CATCH_TIME_phase90_low=changed,
                      best_CATCH_TIME_common_phase90=clean.copy())
        metrics = pd.DataFrame([row]); audit_saved_scores(metrics, benign, values, cell)
        metrics.loc[0,"ap"] += .01
        with self.assertRaisesRegex(ValueError, "independent"):
            audit_saved_scores(metrics, benign, values, cell)

    def test_17_normal_calibration_replay_and_incomplete_matrix_rejection(self):
        with tempfile.TemporaryDirectory() as name:
            folder = Path(name); values = np.linspace(0,1,2048)
            np.savez_compressed(folder / "normal_scores.npz", best_TIME=values)
            calibration = dict(candidates=dict(best=dict(thresholds=dict(TIME=float(np.quantile(values,.95,method="linear"))))), baselines={})
            audit_calibration(folder, calibration)
            calibration["candidates"]["best"]["thresholds"]["TIME"] += .01
            with self.assertRaisesRegex(ValueError, "threshold"):
                audit_calibration(folder, calibration)
            (folder / "freeze.json").write_text("freeze")
            frozen = dict(package=str(folder), source_sha256={}, cells=d.cells())
            c.write(folder / "model_freeze.json", dict(status="FROZEN", scope="optional_partner_30", stage="models",
                freeze_sha256=c.sha(folder / "freeze.json"), source_sha256={}, cells=d.cells()[:-1], members=[]))
            with self.assertRaisesRegex(ValueError, "full 30"):
                run.metadata(frozen, "model_freeze.json", "models")


if __name__ == "__main__":
    unittest.main(verbosity=2)
