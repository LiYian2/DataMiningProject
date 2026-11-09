"""Normal-only spectral regressors, marginal power, and privileged known relation."""
import numpy as np
from data import bins, known_score, CONFIG


class Baselines:
    def __init__(self, fit):
        z = np.fft.rfft(fit.astype(np.float64), axis=1, norm='ortho')
        log_power = np.log(np.square(fit.astype(np.float64)).mean(1))
        self.power_mean, self.power_sd = log_power.mean(0), log_power.std(0)
        assert (self.power_sd > 0).all()
        self.models = {}
        for kind in ('band_ridge', 'pooled_ridge'):
            parts = [bins('low'), bins('high')] if kind == 'band_ridge' else [np.r_[bins('low'), bins('high')]]
            models = []
            for selected in parts:
                values = z[:, selected].reshape(-1, 8)
                weights, scales = [], []
                for target in range(8):
                    keep = np.arange(8) != target
                    a, y = values[:, keep], values[:, target]
                    gram = a.conj().T@a/len(a) + CONFIG['ridge_penalty']*np.eye(7)
                    beta = np.linalg.solve(gram, a.conj().T@y/len(a))
                    residual = y-a@beta
                    weights.append(beta); scales.append(float(np.square(np.abs(residual)).mean()))
                models.append((selected, np.stack(weights), np.array(scales)))
            self.models[kind] = models

    def score(self, x):
        z = np.fft.rfft(x.astype(np.float64), axis=1, norm='ortho')
        log_power = np.log(np.square(x.astype(np.float64)).mean(1))
        result = {'known_relation': known_score(x),
                  'channel_power': np.square((log_power-self.power_mean)/self.power_sd).mean(1)}
        for kind, models in self.models.items():
            parts = []
            for selected, weights, scales in models:
                values = z[:, selected]
                for target in range(8):
                    residual = values[:, :, target]-values[:, :, np.arange(8) != target]@weights[target]
                    parts.append((np.abs(residual)**2/scales[target]).mean(1))
            result[kind] = np.mean(parts, axis=0)
        return result
