"""Analytic examples and an independent scalar oracle, with no project data."""
import unittest
import numpy as np
from metrics import event_result, normal_burden, release_time


class ClockTests(unittest.TestCase):
    def test_boundaries(self):
        self.assertEqual(release_time([0, 6, 7, 8], 8).tolist(), [7, 7, 7, 15])

    def test_end_is_exclusive(self):
        x = np.ones(16)
        self.assertFalse(event_result(x, 0, 1, 7, 0, 8)['timely'])
        self.assertTrue(event_result(x, 0, 1, 8, 0, 8)['timely'])

    def test_warmup_miss_stays_in_denominator(self):
        row = event_result(np.ones(16), 0, 1, 3, 4, 8)
        self.assertFalse(row['detected'])
        self.assertFalse(row['clock_possible'])
        self.assertEqual(row['event_coverage'], 0)

    def test_partial_warmup_keeps_full_duration(self):
        row = event_result(np.ones(16), 0, 1, 8, 4, 8)
        self.assertEqual(row['event_coverage'], 4/7)

    def test_strict_threshold_ties(self):
        self.assertFalse(event_result(np.ones(16), 1, 0, 8, 0, 8)['detected'])

    def test_pre_event_alarm_not_credited(self):
        x = np.zeros(16); x[0] = 2
        self.assertFalse(event_result(x, 1, 1, 8, 0, 8)['detected'])

    def test_clock_possible_but_missed(self):
        row = event_result(np.zeros(16), 1, 1, 8, 0, 8)
        self.assertTrue(row['clock_possible'])
        self.assertFalse(row['timely'])

    def test_report_state_is_not_backdated(self):
        x = np.zeros(16); x[0] = 2
        row = normal_burden(x, 1, 0, 8)
        self.assertEqual(row['positive_reports'], 1)
        self.assertEqual(row['held_alarm_points'], 8)
        x[:] = 0; x[15] = 2
        self.assertEqual(normal_burden(x, 1, 0, 8)['held_alarm_points'], 1)

    def test_partial_first_batch(self):
        x = np.ones(16)
        row = normal_burden(x, 0, 6, 8)
        self.assertEqual(row['points'], 10)
        self.assertEqual(row['held_alarm_points'], 9)

    def test_zero_and_all_positive(self):
        x = np.ones(16)
        self.assertEqual(normal_burden(x, 2, 0, 4)['positive_reports'], 0)
        self.assertEqual(normal_burden(x, 0, 0, 4)['report_episodes'], 1)
        self.assertEqual(normal_burden(x, 0, 0, 4)['held_alarm_points'], 13)

    def test_scalar_oracle(self):
        rng = np.random.default_rng(3111)
        for cadence in (1, 2, 8, 16):
            for warmup in (0, 3, 15):
                x = rng.integers(0, 5, 64).astype(float)
                for a, b in ((0, 3), (2, 16), (16, 32), (31, 64)):
                    row = event_result(x, 2, a, b, warmup, cadence)
                    times = [t for t in range(max(a, warmup), b) if x[t] > 2]
                    released = [next(q for q in range(t, 64) if (q+1)%cadence == 0) for t in times]
                    self.assertEqual(row['timely'], any(q < b for q in released))
                    self.assertEqual(row['event_coverage'], len(times)/(b-a))
                    self.assertLessEqual(row['timely'], row['clock_possible'])
                # Explicit clock simulation is independent of vector grouping.
                states = []; flags = []; state = False; backlog = []
                for t in range(warmup, 64):
                    backlog.append(x[t] > 2)
                    if (t+1)%cadence == 0:
                        state = any(backlog); flags.append(state); backlog = []
                    states.append(state)
                burden = normal_burden(x, 2, warmup, cadence)
                self.assertEqual(burden['positive_reports'], sum(flags))
                self.assertEqual(burden['held_alarm_points'], sum(states))


if __name__ == '__main__':
    unittest.main(verbosity=2)
