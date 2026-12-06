"""Small fixtures only; never use development/confirmation seeds here."""
import tempfile
import unittest
from pathlib import Path
import numpy as np
from data import CONFIG, make_normal, alter, known_score, population_covariances, bins
from baselines import Baselines
from metrics import evaluate, wilson


class Checks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.x = make_normal(999, 64, 'opposing')

    def test_disjoint_seed_namespaces(self):
        used = [r+offset for rs in CONFIG['replicates'].values() for r in rs for offset in CONFIG['split_offsets'].values()]
        self.assertEqual(len(used), len(set(used)))
        self.assertNotIn(999, used)

    def test_reproducibility_and_matching(self):
        np.testing.assert_array_equal(self.x, make_normal(999, 64, 'opposing'))
        other = make_normal(999, 64, 'stationary')
        np.testing.assert_allclose(abs(np.fft.rfft(self.x, axis=1)), abs(np.fft.rfft(other, axis=1)), atol=1e-12)
        self.assertFalse(np.array_equal(self.x, make_normal(1000, 64, 'opposing')))

    def test_phase_magnitude_and_power(self):
        anchor = abs(np.fft.rfft(self.x, axis=1))
        for family in CONFIG['families']:
            if family != 'amplitude2':
                np.testing.assert_allclose(abs(np.fft.rfft(alter(self.x, family), axis=1)), anchor, atol=1e-12)
        np.testing.assert_array_equal(np.square(self.x), np.square(alter(self.x, 'relation_flip')))

    def test_hermitian_and_guards(self):
        z = np.fft.fft(self.x, axis=1)
        np.testing.assert_allclose(z[:, 1:64], z[:, -1:64:-1].conj(), atol=1e-12)
        inactive = np.ones(65, dtype=bool)
        for band in CONFIG['bands']: inactive[bins(band)] = False
        self.assertLess(abs(z[:, :65][:, inactive]).max(), 1e-12)

    def test_population_cancellation(self):
        covariance = population_covariances('opposing')
        self.assertTrue((np.linalg.eigvalsh(covariance) > 0).all())
        self.assertEqual(covariance.mean(0)[0, 1], 0)
        self.assertGreater(population_covariances('stationary').mean(0)[0, 1], 1)

    def test_known_benign_invariance_and_anomaly(self):
        anchor = known_score(self.x, 'opposing')
        for family in CONFIG['benign_families']:
            np.testing.assert_allclose(known_score(alter(self.x, family), 'opposing'), anchor, atol=1e-12)
        self.assertTrue((known_score(alter(self.x, 'relation_flip'), 'opposing') > anchor).all())

    def test_save_load_and_invariant_power_baseline(self):
        model = Baselines(self.x, 'opposing')
        scores = model.score(self.x)
        np.testing.assert_array_equal(scores['channel_power'], model.score(alter(self.x, 'relation_flip'))['channel_power'])
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/'weights.npz'; model.save(path)
            for key, value in Baselines.load(path, 'opposing').score(self.x).items():
                np.testing.assert_array_equal(value, scores[key])

    def test_ties_and_wilson(self):
        scores = np.arange(20, dtype=float)
        row = evaluate(scores, scores.copy(), 18, True)
        self.assertAlmostEqual(row['ap'], .5, places=14)
        self.assertEqual(row['newly_alarming_count'], 0)
        self.assertEqual(evaluate(scores, scores+100, 18, True)['ap'], 1)
        self.assertTrue(wilson(0, 100)[0] <= 1e-15)
        self.assertTrue(wilson(100, 100)[1] >= 1-1e-15)


if __name__ == '__main__':
    unittest.main(verbosity=2)
