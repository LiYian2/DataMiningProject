"""Target-only spectral prediction, with explicit one/two/all-neighbor controls."""
import numpy as np
from partner_data import P, bins, known_score, partner


class Models:
    def __init__(self, fit, condition):
        self.condition = condition; self.channels = fit.shape[-1]; self.state = {}
        power = np.log(np.square(fit[:, :, 0]).mean(1))
        self.state['power_mean'] = power.mean(); self.state['power_sd'] = power.std()
        z = np.fft.rfft(fit, axis=1, norm='ortho')
        coherences = []
        for part in range(4):
            values = z[:, bins(part)].reshape(-1, self.channels)
            coherence = np.abs((values[:, 1:].conj()*values[:, :1]).mean(0))/np.sqrt((np.abs(values[:, 1:])**2).mean(0)*(np.abs(values[:, 0])**2).mean())
            coherences.append(coherence)
        self.state['coherence'] = np.stack(coherences)
        ranking = np.argsort(-self.state['coherence'].mean(0), kind='stable')+1
        for method in ('band_top1','shared_top1','shared_top2','band_dense','pooled_ridge'):
            for part in ([0] if method == 'pooled_ridge' else range(4)):
                if method == 'band_top1': selected = np.array([np.argmax(coherences[part])+1])
                elif method == 'shared_top1': selected = ranking[:1]
                elif method == 'shared_top2': selected = ranking[:2]
                else: selected = np.arange(1, self.channels)
                k = np.concatenate([bins(i) for i in range(4)]) if method == 'pooled_ridge' else bins(part)
                values = z[:, k].reshape(-1, self.channels); a = values[:, selected]; y = values[:, 0]
                beta = np.linalg.solve(a.conj().T@a/len(a)+P['ridge_penalty']*np.eye(len(selected)), a.conj().T@y/len(a))
                scale = np.square(abs(y-a@beta)).mean()
                self.state[f'{method}_{part}_selected'] = selected.copy()
                self.state[f'{method}_{part}_weights'] = beta
                self.state[f'{method}_{part}_scale'] = np.array(scale)

    def save(self, path): np.savez_compressed(path, **self.state)

    @classmethod
    def load(cls, path, condition, channels):
        model = cls.__new__(cls); model.condition = condition; model.channels = channels
        with np.load(path) as stored: model.state = {key:stored[key] for key in stored.files}
        return model

    def score(self, x):
        z = np.fft.rfft(x, axis=1, norm='ortho')
        power = np.log(np.square(x[:, :, 0]).mean(1))
        result = dict(target_power=np.square((power-self.state['power_mean'])/self.state['power_sd']), known_relation=known_score(x, self.condition))
        for method in ('band_top1','shared_top1','shared_top2','band_dense','pooled_ridge'):
            parts = []
            for part in ([0] if method == 'pooled_ridge' else range(4)):
                k = np.concatenate([bins(i) for i in range(4)]) if method == 'pooled_ridge' else bins(part)
                selected = self.state[f'{method}_{part}_selected']; weights = self.state[f'{method}_{part}_weights']
                residual = z[:, k, 0] - z[:, k][:, :, selected]@weights
                parts.append(np.square(abs(residual)).mean(1)/self.state[f'{method}_{part}_scale'])
            result[method] = np.mean(parts, axis=0)
        assert all(np.isfinite(value).all() for value in result.values())
        return result

    def selection_rows(self):
        rows = []
        for method in ('band_top1','shared_top1','shared_top2','band_dense'):
            for part in range(4):
                selected = self.state[f'{method}_{part}_selected']; truth = partner(self.condition, part)
                rows.append(dict(method=method, part=part, true_partner=truth,
                    selected=' '.join(map(str,selected)), connections=len(selected),
                    contains_true=bool(truth in selected), true_coherence=float(self.state['coherence'][part,truth-1])))
        return rows
