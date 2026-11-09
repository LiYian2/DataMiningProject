"""Fixed normal-only spectral regressors; no neural model or hyperparameter search."""
import numpy as np
from data import CONFIG, bins, known_score, population_covariances


class Baselines:
    def __init__(self, fit, condition):
        self.condition = condition
        z = np.fft.rfft(fit, axis=1, norm='ortho')
        log_power = np.log(np.square(fit).mean(1))
        self.state = {'power_mean': log_power.mean(0), 'power_sd': log_power.std(0)}
        assert (self.state['power_sd'] > 0).all()
        for method, selections in self.selections():
            for part, selected in enumerate(selections):
                values = z[:, selected].reshape(-1, 4)
                weights, scales = [], []
                for target in range(4):
                    a = values[:, np.arange(4) != target]
                    y = values[:, target]
                    gram = a.conj().T@a/len(a) + CONFIG['ridge_penalty']*np.eye(3)
                    beta = np.linalg.solve(gram, a.conj().T@y/len(a))
                    weights.append(beta)
                    scales.append(np.square(np.abs(y-a@beta)).mean())
                self.state[f'{method}_{part}_weights'] = np.stack(weights)
                self.state[f'{method}_{part}_scales'] = np.array(scales)

    @staticmethod
    def selections():
        separate = [bins(band) for band in CONFIG['bands']]
        return [('pooled_ridge', [np.concatenate(separate)]), ('band_ridge', separate)]

    def save(self, path):
        np.savez_compressed(path, **self.state)

    @classmethod
    def load(cls, path, condition):
        model = cls.__new__(cls)
        model.condition = condition
        with np.load(path) as stored:
            model.state = {key: stored[key] for key in stored.files}
        return model

    def score(self, x):
        z = np.fft.rfft(x, axis=1, norm='ortho')
        log_power = np.log(np.square(x).mean(1))
        result = {'channel_power': np.square((log_power-self.state['power_mean'])/self.state['power_sd']).mean(1),
                  'known_relation': known_score(x, self.condition)}
        for method, selections in self.selections():
            parts = []
            for part, selected in enumerate(selections):
                values = z[:, selected]
                weights = self.state[f'{method}_{part}_weights']
                scales = self.state[f'{method}_{part}_scales']
                for target in range(4):
                    residual = values[:, :, target] - values[:, :, np.arange(4) != target]@weights[target]
                    parts.append((np.square(np.abs(residual))/scales[target]).mean(1))
            result[method] = np.mean(parts, axis=0)
        assert all(np.isfinite(values).all() for values in result.values())
        return result

    def coefficient_rows(self):
        rows = []
        covariances = population_covariances(self.condition)
        for method, selections in self.selections():
            for part, _ in enumerate(selections):
                cov = covariances.mean(0) if method == 'pooled_ridge' else covariances[part]
                weights = self.state[f'{method}_{part}_weights']
                for target in range(4):
                    keep = np.arange(4) != target
                    expected = np.linalg.solve(cov[np.ix_(keep, keep)]+CONFIG['ridge_penalty']*np.eye(3), cov[keep, target])
                    for i, predictor in enumerate(np.flatnonzero(keep)):
                        value = weights[target, i]
                        rows.append(dict(method=method, part=part, target=target, predictor=int(predictor),
                            real=float(value.real), imaginary=float(value.imag), absolute=float(abs(value)),
                            population_real=float(expected[i])))
        return rows
