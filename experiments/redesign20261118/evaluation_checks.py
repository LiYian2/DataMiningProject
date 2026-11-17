"""Small analytic clock/calibration/retrieval checks; no project data or GPU."""
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from evaluate import (average_precision, calibration_diagnostics, choose_primary_quantile,
                      evaluate_offline, evaluate_reports, frequency_energy, offline_schedule,
                      paired_interactions, report_burden, report_schedule, stable_order)
from evaluate import scoring_view, fixed_offline_scoring_readouts


def fixture(schedule, targets=3):
    point_rows, energy, available = [], [], []
    rank, scores = [], []
    for row in schedule:
        # Window-dependent values expose accidental rephasing or stale tail reuse.
        full = np.arange(row["window_start"], row["window_end_exclusive"], dtype=float)[:, None]
        full = full + np.arange(targets)[None, :] + 100*row["window_start"]
        lo = row["emit_start"] - row["window_start"]
        current = full[lo:]
        point_rows.extend(range(row["emit_start"], row["emit_end_exclusive"]))
        energy.extend(current)
        available.extend([row["available_at"]]*len(current))
        rank.append(full[-64:].mean(0)); scores.append(current.mean(1).max())
    keys = ("segment_id", "window_start", "window_end_exclusive", "emit_start", "emit_end_exclusive",
            "complete_report", "partial_kind")
    return dict(**{key:np.array([row[key] for row in schedule]) for key in keys},
                q=np.array([row["available_at"] for row in schedule]), score=np.array(scores),
                rank_energy=np.array(rank), row_index=np.array(point_rows), energy=np.array(energy),
                available_at=np.array(available))


class EvaluationChecks(unittest.TestCase):
    def test_report_clock_has_no_extra_wait(self):
        rows = report_schedule([(0, 20)], 8, 4)
        self.assertEqual([row["available_at"] for row in rows], [7, 11, 15, 19])
        self.assertEqual([row["n_emitted"] for row in rows], [1, 4, 4, 4])

    def test_tail_not_duplicated(self):
        rows = report_schedule([(0, 19)], 8, 4)
        self.assertEqual([row["available_at"] for row in rows], [7, 11, 15, 18])
        self.assertEqual(rows[-1]["n_emitted"], 3)
        self.assertEqual(rows[-1]["window_start"], 11)

    def test_offline_identity_on_common_support_including_tail(self):
        segments = [(0, 19), (22, 43), (45, 49)]
        offline = fixture(offline_schedule(segments, 8))
        reports = fixture(report_schedule(segments, 8, 8))
        common = np.isin(offline["row_index"], reports["row_index"])
        np.testing.assert_array_equal(offline["energy"][common], reports["energy"])
        np.testing.assert_array_equal(offline["available_at"][common], reports["available_at"])
        self.assertFalse(np.isin(reports["row_index"], [19, 20, 21, 45, 46, 47, 48]).any())

    def test_short_segment_empty_and_first_full_offline(self):
        self.assertEqual(report_schedule([(0, 7)], 8, 4), [])
        self.assertEqual(offline_schedule([(3, 11)], 8)[0]["n_emitted"], 8)

    def test_normal_count_primary_is_shared(self):
        self.assertEqual(choose_primary_quantile([829, 51])["primary_quantile"], .90)
        self.assertEqual(choose_primary_quantile([853, 212])["primary_quantile"], .95)
        self.assertIsNone(choose_primary_quantile([800, 49])["primary_quantile"])

    def test_corrected_calibration_counts_and_partials(self):
        schedules = [report_schedule([(0, n)], 2048, 2048) for n in (54113, 56273)]
        self.assertEqual(sum(sum(row["complete_report"] for row in rows) for rows in schedules), 51)
        partials = [row["n_emitted"] for rows in schedules for row in rows if not row["complete_report"]]
        self.assertEqual(partials, [1, 865, 1, 977])

    def test_quantile_actual_exceedances_and_partial_exclusion(self):
        item = dict(score=np.r_[10000., np.arange(51.)], q=np.arange(52), segment_id=np.zeros(52, int),
                    complete_report=np.r_[False, np.ones(51, bool)], emit_start=np.arange(52),
                    emit_end_exclusive=np.arange(52)+1, partial_kind=np.array(["first"] + ["none"]*51))
        result = calibration_diagnostics({"normal":item}, {"normal":[(0, 52)]}, bootstrap_draws=0)
        self.assertEqual(result["complete_reports"], 51)
        q99 = next(row for row in result["operating_points"] if row["quantile"] == .99)
        self.assertEqual(q99["strict_exceedances"], 1)
        self.assertEqual(q99["partial_exceedances"], 1)
        self.assertEqual(q99["threshold"], 49.5)

    def test_tied_threshold_does_not_alarm(self):
        item = fixture(report_schedule([(0, 16)], 8, 4))
        item["score"][:] = 1
        result = report_burden(item, 1., [(0, 16)])
        self.assertEqual(result["positive_reports"], 0)

    def test_alarm_state_is_never_backdated(self):
        item = fixture(report_schedule([(0, 19)], 8, 4))
        item["score"][:] = 0; item["score"][-1] = 2
        result = report_burden(item, 1., [(0, 19)])
        self.assertEqual(result["held_alarm_normal_points"], 1)
        self.assertEqual(result["normal_points"], 12)

    def test_actual_q_first_alarm_and_full_miss_denominator(self):
        item = fixture(report_schedule([(0, 20)], 8, 4))
        item["score"][:] = 2
        item["rank_energy"][:] = [9, 2, 1]
        item["rank_energy"][2:] = [1, 2, 9]
        events = [dict(record="test1", attack_id="hit", start_index=8, end_exclusive=20,
                       direct_scored_targets="C"),
                  dict(record="test1", attack_id="warmup", start_index=1, end_exclusive=3,
                       direct_scored_targets="A")]
        result = evaluate_reports(item, np.zeros(20, bool), events, ["A", "B", "C"], 1., [(0, 20)])
        self.assertEqual(len(result["events"]), 2)
        self.assertEqual(result["events"][0]["first_report"], 11)
        self.assertFalse(result["readouts"][0]["timely_hit_at_1"])
        self.assertFalse(result["events"][1]["clock_possible"])

    def test_end_exclusive_and_partial_alarm_counts(self):
        item = fixture(report_schedule([(0, 19)], 8, 4)); item["score"][:] = 2
        events = [dict(record="test1", attack_id="a", start_index=16, end_exclusive=18, direct_scored_targets="A"),
                  dict(record="test1", attack_id="b", start_index=18, end_exclusive=19, direct_scored_targets="A")]
        result = evaluate_reports(item, np.zeros(19, bool), events, ["A", "B", "C"], 1., [(0, 19)])
        self.assertFalse(result["events"][0]["timely"])
        self.assertTrue(result["events"][1]["first_report_partial"])

    def test_offline_t_to_q_not_earlier(self):
        item = fixture(offline_schedule([(0, 19)], 8)); item["energy"][:] = 2
        event = dict(record="test1", attack_id="short", start_index=1, end_exclusive=3, direct_scored_targets="A")
        result = evaluate_offline(item, np.zeros(19, bool), [event], ["A", "B", "C"], 1., [(0, 19)])
        self.assertEqual(result["events"][0]["first_positive"], 1)
        self.assertEqual(result["events"][0]["first_report"], 7)
        self.assertFalse(result["events"][0]["timely"])

    def test_ap_ties_and_stable_field_order(self):
        self.assertAlmostEqual(average_precision([1, 0, 1], [2, 2, 1]), (1/2 + 2/3)/2)
        self.assertEqual(stable_order([3, 3, 1]).tolist(), [0, 1, 2])

    def test_frequency_zero_and_geometric_coverage(self):
        self.assertTrue(np.array_equal(frequency_energy(np.zeros((35, 3))), np.zeros((35, 3))))
        score = frequency_energy(np.ones((35, 3)))
        np.testing.assert_allclose(score, 1.)

    def test_paired_interaction_record_equal_weight(self):
        rows = []
        for record, shift in (("test1", 0), ("test2", .1)):
            for mask, values in (("frequency", (.5, .2, .1)), ("shared", (.3, .2, .1))):
                for inp, ap in zip(("controller", "copy", "B"), values):
                    rows.append(dict(family="main", seed=2021, record=record, mask=mask, input=inp, ap=ap+shift))
        contrast, _ = paired_interactions(rows)
        self.assertAlmostEqual(contrast[-1]["interaction"], .2)

    def test_scoring_sensitivity_keeps_time_and_uses_rms_units(self):
        saved = fixture(offline_schedule([(0, 19)], 8))
        original = saved["energy"].copy()
        saved["frequency_energy"] = np.full_like(saved["energy"], 4.)
        saved["rank_frequency_energy"] = np.full_like(saved["rank_energy"], 4.)
        raw = scoring_view(saved, "TIME", "raw", np.array([4., 4., 4.]))
        np.testing.assert_array_equal(raw["energy"], original)
        norm = scoring_view(saved, "FREQ", "calibration_rms", np.array([4., 4., 4.]))
        np.testing.assert_array_equal(norm["energy"], 2.)
        joint = scoring_view(saved, "JOINT", "calibration_rms", np.array([4., 4., 4.]))
        np.testing.assert_allclose(joint["energy"], original/4 + .1)
        np.testing.assert_array_equal(saved["energy"], original)

    def test_alternate_scoring_readouts_do_not_retry_time_alarm(self):
        saved = fixture(offline_schedule([(0, 19)], 8))
        event = dict(record="test1", attack_id="fixed", start_index=0, end_exclusive=19,
                     direct_scored_targets="A", first_positive=1, first_report=7, timely=True)
        saved["rank_energy"][:] = [1, 3, 2]
        saved["rank_energy"][1:] = [9, 1, 2]
        rows = fixed_offline_scoring_readouts(saved, [event], ["A", "B", "C"], [(0, 19)], 19)
        self.assertEqual({row["first_report"] for row in rows}, {7})
        self.assertFalse(next(row for row in rows if row["clock"] == "available_q")["hit_at_1"])

    def test_report_aggregates_preserve_strict_threshold_and_near_tie_rank(self):
        import predict
        model = SimpleNamespace(config=SimpleNamespace(seq_len=32, target_count=15, access="ordinary"))
        array = np.zeros((64, 29), dtype=np.float32)
        timestamps = np.arange(64).astype("datetime64[s]")
        schedules = {"offline":offline_schedule([(0, 64)], 32), "R32":report_schedule([(0, 64)], 32, 32)}
        def sampled(_, windows, *args, **kwargs):
            energy = np.ones((len(windows), 32, 15), dtype=np.float32)
            energy[:, -1, -1] = np.nextafter(np.float32(1), np.float32(np.inf))
            return dict(energy=energy, mean_prediction=np.zeros_like(energy), mean_error_energy=energy.copy(),
                        prediction_variance=np.zeros_like(energy), frequency_energy=energy.copy(),
                        joint_energy=energy*np.float32(1.05))
        with patch.object(predict, "predict_with_diagnostics", sampled):
            outputs, _ = predict.predict_schedules(model, array, timestamps, "fixture", schedules, 2021)
        report = outputs["R32"]
        score = report["energy"][0].mean(dtype=np.float64)
        threshold = (float(np.float32(score)) + score)/2
        self.assertGreater(score, threshold)
        self.assertEqual(report["score"][0], score)
        self.assertTrue(report["score"][0] > threshold)
        self.assertFalse(np.float32(score) > threshold)  # Regression's old behavior.
        self.assertEqual(stable_order(report["rank_energy"][0])[0], 14)
        self.assertEqual(stable_order(report["rank_energy"][0].astype(np.float32))[0], 0)
        for key in ("score", "rank_energy", "frequency_score", "joint_score", "rank_frequency_energy", "rank_joint_energy"):
            self.assertEqual(report[key].dtype, np.dtype(np.float64))


if __name__ == "__main__":
    unittest.main(verbosity=2)
