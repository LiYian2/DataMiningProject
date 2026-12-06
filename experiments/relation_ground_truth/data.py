"""Known multiband Gaussian process; perturb whole periodic records, no splice seam."""
import json
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
CONFIG = json.loads((HERE/'config.json').read_text())


def bins(band):
    return np.arange(*CONFIG[f'{band}_bins'])


def make_normal(seed, count):
    rng = np.random.default_rng(seed)
    length, channels = CONFIG['length'], CONFIG['channels']
    z = np.zeros((count, length//2+1, channels), dtype=np.complex128)
    for band in ('low', 'high'):
        k = bins(band)
        groups = CONFIG[f'{band}_groups']
        shared = (rng.normal(size=(count, len(k), len(groups))) +
                  1j*rng.normal(size=(count, len(k), len(groups)))) / np.sqrt(2)
        noise = (rng.normal(size=(count, len(k), channels)) +
                 1j*rng.normal(size=(count, len(k), channels))) / np.sqrt(2)
        for group, members in enumerate(groups):
            for channel in members:
                z[:, k, channel] = shared[:, :, group] + CONFIG['noise_sd']*noise[:, :, channel]
    # Expected per-channel variance 1; no fitting to evaluation data.
    active = sum(len(bins(b)) for b in ('low', 'high'))
    z *= np.sqrt(length/(2*active*(1+CONFIG['noise_sd']**2)))
    return np.fft.irfft(z, n=length, axis=1, norm='ortho').astype(np.float32)


def split(replicate, role):
    return make_normal(replicate+CONFIG['split_offsets'][role], CONFIG['split_sizes'][role])


def alter(clean, family):
    """Targets cycle by index, never by scores; benign families retain normal law."""
    z = np.fft.rfft(clean.astype(np.float64), axis=1, norm='ortho')
    target = np.arange(len(clean)) % 6
    if family == 'amplitude2':
        result = clean.copy()
        result[np.arange(len(clean)), :, target] *= 2
        return result
    if family == 'nuisance_phase90':
        target = 6 + np.arange(len(clean)) % 2
        selected = np.r_[bins('low'), bins('high')]
        z[np.arange(len(clean))[:, None], selected[None, :], target[:, None]] *= 1j
    else:
        band = 'low' if 'low' in family else 'high'
        selected = bins(band)
        theta = np.pi/4 if family.endswith('45') else np.pi/2
        factor = np.exp(1j*theta)
        if family.startswith('common_'):
            z[:, selected, :] *= factor
        else:
            z[np.arange(len(clean))[:, None], selected[None, :], target[:, None]] *= factor
    return np.fft.irfft(z, n=CONFIG['length'], axis=1, norm='ortho').astype(np.float32)


def known_score(x):
    """Privileged positive control with true group identities; no attack fit."""
    z = np.fft.rfft(x.astype(np.float64), axis=1, norm='ortho')
    parts = []
    for band in ('low', 'high'):
        k = bins(band)
        for group in CONFIG[f'{band}_groups']:
            if len(group) == 2:
                parts.append(np.abs(z[:, k, group[0]]-z[:, k, group[1]])**2)
    return np.concatenate(parts, axis=1).mean(1)


def truth_masks():
    masks = []
    # Empty guard bins ensure no nonzero bin straddles a group boundary.
    for patch in range(8):
        band = 'low' if patch in (0, 1, 6, 7) else 'high'
        mask = np.eye(CONFIG['channels'], dtype=np.float32)
        for members in CONFIG[f'{band}_groups']:
            mask[np.ix_(members, members)] = 1
        masks.append(mask)
    return np.stack(masks)
