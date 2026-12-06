"""One monitored target with fixed/switching partners and matched nuisance counts."""
import numpy as np
from support import CONFIG

P = CONFIG['partner']


def bins(part):
    return np.arange(*P['bands'][part])


def partner(condition, part):
    return 1 if condition == 'fixed' or part < 2 else 2


def make_normal(seed, count, condition, extra):
    channels = 4+extra
    z = np.zeros((count, 65, channels), dtype=np.complex128)
    def gaussian(part, stream):
        rng = np.random.default_rng(np.random.SeedSequence([seed, part, stream]))
        return (rng.normal(size=(count, 8))+1j*rng.normal(size=(count, 8)))/np.sqrt(2)
    for part, sign in enumerate(P['signs']):
        k = bins(part); shared = gaussian(part, 0)
        for channel in range(channels):
            latent = shared if channel in (0, 1) else gaussian(part, 200+channel)
            z[:, k, channel] = latent + P['noise_sd']*gaussian(part, 100+channel)
        z[:, k, 1] *= sign
        if condition == 'switching' and part >= 2:
            first = z[:, k, 1].copy()
            z[:, k, 1] = z[:, k, 2]; z[:, k, 2] = first
    z *= np.sqrt(128/(2*32*(1+P['noise_sd']**2)))
    return np.fft.irfft(z, n=128, axis=1, norm='ortho')


def split(rep, role, condition, extra):
    return make_normal(rep+P['split_offsets'][role], P['split_sizes'][role], condition, extra)


def alter(clean, family, condition):
    if family == 'clean': return clean.copy()
    if family in ('nuisance_flip', 'amplitude2'):
        x = clean.copy(); x[:, :, 3 if family == 'nuisance_flip' else 0] *= -1 if family == 'nuisance_flip' else 2
        return x
    z = np.fft.rfft(clean, axis=1, norm='ortho')
    for part in range(4):
        k = bins(part)
        if family == 'flip_A' and part < 2 or family == 'flip_B' and part >= 2:
            z[:, k, 0] *= -1
        elif family == 'component_flip':
            z[:, k, 0] *= -1; z[:, k, partner(condition, part)] *= -1
        elif family == 'common_phase90':
            z[:, k, :] *= 1j
    if family not in ('flip_A','flip_B','component_flip','common_phase90'): raise ValueError(family)
    return np.fft.irfft(z, n=128, axis=1, norm='ortho')


def known_score(x, condition):
    z = np.fft.rfft(x, axis=1, norm='ortho')
    return np.concatenate([np.abs(z[:, bins(part), 0]-P['signs'][part]*z[:, bins(part), partner(condition, part)])**2 for part in range(4)], axis=1).mean(1)
