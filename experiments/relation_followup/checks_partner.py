"""Fixture-only validation of partner switching and connection-budget semantics."""
import tempfile
import unittest
from pathlib import Path
import numpy as np
from partner_data import P, make_normal, alter, bins, known_score, partner
from partner_models import Models


class Checks(unittest.TestCase):
    @classmethod
    def setUpClass(cls): cls.x = make_normal(999, 64, 'switching', 0)

    def test_reproducible_and_nuisance_pairing(self):
        np.testing.assert_array_equal(self.x, make_normal(999, 64, 'switching', 0))
        np.testing.assert_array_equal(self.x, make_normal(999, 64, 'switching', 16)[:, :, :4])
        fixed=make_normal(999,64,'fixed',0)
        np.testing.assert_array_equal(self.x[:,:,0],fixed[:,:,0])
        self.assertFalse(np.array_equal(self.x,make_normal(1000,64,'switching',0)))

    def test_signal_power_and_realness(self):
        magnitude = abs(np.fft.rfft(self.x,axis=1))
        for family in P['families']:
            if family != 'amplitude2':
                np.testing.assert_allclose(abs(np.fft.rfft(alter(self.x,family,'switching'),axis=1)),magnitude,atol=1e-12)
        full = np.fft.fft(self.x,axis=1)
        np.testing.assert_allclose(full[:,1:64],full[:,-1:64:-1].conj(),atol=1e-12)

    def test_benign_and_local_anomaly(self):
        normal=known_score(self.x,'switching')
        for family in P['benign_families']:
            np.testing.assert_allclose(known_score(alter(self.x,family,'switching'),'switching'),normal,atol=1e-12)
        for family in ['flip_A','flip_B']:
            self.assertTrue((known_score(alter(self.x,family,'switching'),'switching') > normal).all())
        z=np.fft.rfft(self.x,axis=1)
        changed=np.fft.rfft(alter(self.x,'flip_A','switching'),axis=1)
        np.testing.assert_allclose(changed[:,np.r_[bins(2),bins(3)]],z[:,np.r_[bins(2),bins(3)]],atol=1e-12)

    def test_selection_is_learned_with_declared_budgets(self):
        model=Models(self.x,'switching')
        for part in range(4):
            self.assertEqual(model.state[f'band_top1_{part}_selected'].tolist(),[partner('switching',part)])
            self.assertEqual(len(model.state[f'shared_top1_{part}_selected']),1)
            self.assertEqual(set(model.state[f'shared_top2_{part}_selected']),{1,2})
        shared=[tuple(model.state[f'shared_top1_{p}_selected']) for p in range(4)]
        self.assertEqual(len(set(shared)),1)

    def test_model_roundtrip(self):
        model=Models(self.x,'switching'); original=model.score(self.x)
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)/'model.npz'; model.save(path)
            for key,value in Models.load(path,'switching',4).score(self.x).items():np.testing.assert_array_equal(value,original[key])

    def test_disjoint_role_seeds(self):
        seeds=[r+offset for rs in P['replicates'].values() for r in rs for offset in P['split_offsets'].values()]
        self.assertEqual(len(seeds),len(set(seeds)));self.assertNotIn(999,seeds)


if __name__ == '__main__':unittest.main(verbosity=2)
