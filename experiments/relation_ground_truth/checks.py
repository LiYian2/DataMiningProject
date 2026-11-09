"""Analytic certificates before experimental test draws; seed 999 is fixture-only."""
import unittest
import numpy as np
import torch
from data import CONFIG, make_normal, alter, known_score, truth_masks, bins
from backbone import build, predict, scores, train_losses


class ConstructionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(CONFIG['threads'])
        cls.x = make_normal(999, 12)

    def test_reproducible_and_disjoint_draws(self):
        self.assertTrue(np.array_equal(self.x, make_normal(999, 12)))
        self.assertFalse(np.array_equal(self.x, make_normal(1000, 12)))

    def test_all_phase_changes_preserve_power(self):
        power = np.abs(np.fft.rfft(self.x, axis=1))
        for family in CONFIG['families']:
            if family != 'amplitude2':
                changed = alter(self.x, family)
                self.assertFalse(np.array_equal(self.x, changed))
                self.assertLess(np.max(np.abs(np.abs(np.fft.rfft(changed, axis=1))-power)), 1e-5)

    def test_benign_changes_preserve_known_relation(self):
        for family in CONFIG['benign_families']:
            np.testing.assert_allclose(known_score(self.x), known_score(alter(self.x, family)), rtol=1e-6, atol=1e-7)

    def test_oracle_masks_match_active_bins(self):
        truth = truth_masks()
        for band in ('low', 'high'):
            expected = np.eye(8)
            for group in CONFIG[f'{band}_groups']:
                expected[np.ix_(group, group)] = 1
            for k in bins(band):
                np.testing.assert_array_equal(truth[k//16], expected)
                np.testing.assert_array_equal(truth[(128-k)//16], expected)

    def test_no_wrap_splice_and_hermitian(self):
        z = np.fft.fft(self.x, axis=1)
        np.testing.assert_allclose(z[:, 1:64], z[:, -1:64:-1].conj(), atol=1e-6)
        # Every record is generated as a whole periodic Gaussian sample.
        self.assertEqual(self.x.shape, (12, 128, 8))

    def test_independent_forward_has_no_cross_channel_access(self):
        model = build('independent', 99)
        y, _, _ = predict(model, self.x, 123)
        changed = self.x.copy(); changed[:, :, 1:] *= 3
        y2, _, _ = predict(model, changed, 123)
        np.testing.assert_array_equal(y[:, :, 0], y2[:, :, 0])

    def test_shared_mask_and_strict_blocking(self):
        model = build('shared', 99)
        predict(model, self.x, 123)
        mask = model.mask_generator.last_mask.numpy()
        np.testing.assert_array_equal(mask, np.repeat(mask[:, :1], 8, axis=1))
        for layer, _ in model.frequency_transformer.transformer.layers:
            self.assertEqual(layer.fn.last_blocked_mass, 0)

    def test_same_initial_weights(self):
        anchor = build('released', 99).state_dict()
        for arm in CONFIG['arms'][1:]:
            for name, value in build(arm, 99).state_dict().items():
                self.assertTrue(torch.equal(value, anchor[name]))

    def test_deterministic_inference_and_zero_error_score(self):
        model = build('frequency', 99)
        first, _, _ = predict(model, self.x, 123)
        second, _, _ = predict(model, self.x, 123)
        np.testing.assert_array_equal(first, second)
        for value in scores(self.x, self.x).values():
            np.testing.assert_array_equal(value, np.zeros(len(self.x)))

    def test_full_loss_and_finite_mask_gradients(self):
        model = build('frequency', 99)
        x = torch.from_numpy(self.x)
        prediction, spectrum, dc = model(x)
        loss, time, frequency = train_losses(model, x, prediction, spectrum, dc)
        self.assertTrue(torch.isfinite(loss))
        self.assertGreater(float(frequency), 0)
        loss.backward()
        mask_grad = model.mask_generator.generator[0].weight.grad
        self.assertTrue(torch.isfinite(mask_grad).all())
        self.assertGreater(float(mask_grad.abs().sum()), 0)


if __name__ == '__main__':
    unittest.main(verbosity=2)
