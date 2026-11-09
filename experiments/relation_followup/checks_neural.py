"""Four-channel adapter checks on fixture seed999; no formal split access."""
import unittest
import numpy as np
import torch
from support import A2, CONFIG
from neural import build, predict, scores, losses, state_hash


class Checks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(CONFIG['threads'])
        cls.x = A2.make_normal(999, 12, 'opposing').astype(np.float32)

    def test_same_initialization_and_parameter_count(self):
        hashes = {state_hash(build(arm, 99)) for arm in CONFIG['neural']['arms']}
        self.assertEqual(len(hashes), 1)

    def test_independent_information_isolation(self):
        model = build('independent', 99)
        altered = self.x.copy(); altered[:, :, 1:] *= 2
        np.testing.assert_array_equal(predict(model, self.x, 77)[0][:, :, 0], predict(model, altered, 77)[0][:, :, 0])

    def test_shared_mask_and_blocking(self):
        model = build('shared', 99); predict(model, self.x, 77)
        mask = model.mask_generator.last_mask.numpy()
        np.testing.assert_array_equal(mask, np.repeat(mask[:, :1], 8, axis=1))
        for layer, _ in model.frequency_transformer.transformer.layers:
            self.assertEqual(layer.fn.last_blocked_mass, 0)

    def test_oracle_is_same_pair_in_every_band(self):
        model = build('oracle_mask', 99); predict(model, self.x, 77)
        mask = model.mask_generator.last_mask.numpy()
        expected = np.eye(4); expected[0, 1] = expected[1, 0] = 1
        np.testing.assert_array_equal(mask, np.broadcast_to(expected, mask.shape))

    def test_determinism_zero_error_and_power(self):
        model = build('frequency', 99)
        np.testing.assert_array_equal(predict(model, self.x, 77)[0], predict(model, self.x, 77)[0])
        for value in scores(self.x, self.x).values(): np.testing.assert_array_equal(value, np.zeros(len(self.x)))
        np.testing.assert_array_equal(self.x**2, A2.alter(self.x, 'relation_flip')**2)

    def test_full_loss_and_generator_gradient(self):
        model = build('frequency', 99); x = torch.from_numpy(self.x)
        output, spectrum, dc = model(x)
        loss, mse, frequency = losses(model, x, output, spectrum, dc)
        self.assertTrue(torch.isfinite(loss)); self.assertGreater(float(frequency.detach()), 0)
        loss.backward(); grad = model.mask_generator.generator[0].weight.grad
        self.assertTrue(torch.isfinite(grad).all()); self.assertGreater(float(grad.abs().sum()), 0)


if __name__ == '__main__': unittest.main(verbosity=2)
