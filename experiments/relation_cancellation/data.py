"""Whole periodic Gaussian records; one pair, two independent nuisance channels."""
import json
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
CONFIG = json.loads((HERE/'config.json').read_text())


def bins(band):
    return np.arange(*CONFIG['bands'][band])


def make_normal(seed, count, condition):
    rng = np.random.default_rng(seed)
    length = CONFIG['length']
    z = np.zeros((count, length//2+1, 4), dtype=np.complex128)
    for band, sign in zip(CONFIG['bands'], CONFIG['conditions'][condition]):
        k = bins(band)
        latent = (rng.normal(size=(count, len(k), 3)) + 1j*rng.normal(size=(count, len(k), 3)))/np.sqrt(2)
        noise = (rng.normal(size=(count, len(k), 4)) + 1j*rng.normal(size=(count, len(k), 4)))/np.sqrt(2)
        for channel, group in enumerate([0, 0, 1, 2]):
            z[:, k, channel] = latent[:, :, group] + CONFIG['noise_sd']*noise[:, :, channel]
        # Sign the entire coefficient, including noise: matched conditions have
        # the same marginal spectrum for every example, before roundoff.
        z[:, k, 1] *= sign
    active = sum(len(bins(band)) for band in CONFIG['bands'])
    z *= np.sqrt(length/(2*active*(1+CONFIG['noise_sd']**2)))
    return np.fft.irfft(z, n=length, axis=1, norm='ortho')


def split(replicate, role, condition):
    return make_normal(replicate+CONFIG['split_offsets'][role], CONFIG['split_sizes'][role], condition)


def alter(clean, family):
    x = clean.copy()
    if family == 'clean':
        return x
    if family == 'relation_flip':
        x[:, :, 1] *= -1
    elif family == 'pair_flip':
        x[:, :, :2] *= -1
    elif family == 'nuisance_flip':
        x[:, :, 2] *= -1
    elif family == 'amplitude2':
        x[:, :, 1] *= 2
    elif family == 'common_phase90':
        z = np.fft.rfft(x, axis=1, norm='ortho')
        z[:, np.concatenate([bins(band) for band in CONFIG['bands']]), :] *= 1j
        x = np.fft.irfft(z, n=CONFIG['length'], axis=1, norm='ortho')
    else:
        raise ValueError(family)
    return x


def population_covariances(condition):
    variance = CONFIG['length']/(2*sum(len(bins(band)) for band in CONFIG['bands']))
    covariance = variance/(1+CONFIG['noise_sd']**2)
    result = []
    for sign in CONFIG['conditions'][condition]:
        matrix = np.eye(4)*variance
        matrix[0, 1] = matrix[1, 0] = sign*covariance
        result.append(matrix)
    return np.stack(result)


def known_score(x, condition):
    z = np.fft.rfft(x, axis=1, norm='ortho')
    values = []
    for band, sign in zip(CONFIG['bands'], CONFIG['conditions'][condition]):
        k = bins(band)
        values.append(np.abs(z[:, k, 1]-sign*z[:, k, 0])**2)
    return np.concatenate(values, axis=1).mean(1)
