"""Matched marginal Gaussian spectra for the predeclared 30-fit partner study.

The four-band law follows relation_followup/partner_data.py; this implementation
adds the independent condition and explicit data/model seeds without importing
or modifying its frozen historical configuration.
"""
from __future__ import annotations
import hashlib
import json
import numpy as np

CONDITIONS = ("same", "different", "none")
ARMS = ("frequency", "shared")
BANDS = ((4, 12), (20, 28), (36, 44), (52, 60))
SIGNS = (1, -1, 1, -1)
FAMILIES = ("phase90_low", "phase90_high", "phase45_low", "phase45_high", "amplitude2",
            "common_phase90", "component_flip", "nuisance_flip")
PRIMARY = ("phase90_low", "phase90_high")
BENIGN = ("common_phase90", "component_flip", "nuisance_flip")
ROLES = ("fit", "validation", "calibration", "test")
OFFSETS = dict(fit=110000000, validation=120000000, calibration=130000000, test=140000000)
REPLICATES = tuple(dict(replicate=i + 1, data_seed=d, model_seed=m) for i, (d, m) in enumerate(
    zip((811101, 822202, 833303, 844404, 855505), (521, 1521, 2521, 3521, 4521))))
SPEC = dict(format="catch-partner-optional-20261118-v1", conditions=list(CONDITIONS), arms=list(ARMS),
    replicates=list(REPLICATES), length=128, channels=4, target=0, noise_sd=.2,
    bands=[list(x) for x in BANDS], signs=list(SIGNS),
    split_sizes=dict(fit=1024, validation=256, calibration=2048, test=2048), split_offsets=OFFSETS,
    updates=1280, batch_size=64, validation_every=64, draws=8, inference_batch_size=64,
    model=dict(seq_len=128, n_vars=4, target_count=4, access="ordinary", d_model=8, cf_dim=16,
               d_ff=32, e_layers=1, n_heads=2, head_dim=8, dropout=.1),
    objective="mean TIME reconstruction MSE across all four visible channels + 0.005 DCL",
    optimizer=dict(kind="synchronous Adam", backbone_lr=1e-4, mask_lr=1e-5, dcl_weight=.005),
    normal_scaler="per-channel normal-fit mean/population SD; no clipping or padding",
    choices=["best", "terminal"], selection="minimum fixed eight-draw normal validation all-channel TIME MSE; earliest exact tie",
    quantile=.95, quantile_method="linear", alarm_comparison="strict >",
    primary_score="TIME", secondary_scores=["FREQ", "JOINT"], joint_weight=.05,
    primary_families=list(PRIMARY), families=list(FAMILIES), benign_families=list(BENIGN),
    prevalences=[.05, .5], primary_prevalence=.05, prevalence_rounding="floor(prevalence * 2048)",
    evaluation_unit="one independent complete periodic 128-sample record; no timing or localization claim",
    ridge_penalty=.01, baseline_names=["band_dense_ridge", "target_power", "known_relation"],
    threads=2, formal_neural_fits=30, no_performance_gate=True)


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def array_sha(value):
    a = np.ascontiguousarray(value)
    return hashlib.sha256(canonical(dict(shape=list(a.shape), dtype=a.dtype.str)).encode() + a.tobytes()).hexdigest()


def cells():
    return [dict(id=f"partner-r{r['replicate']}-{condition}-{arm}", **r, condition=condition, arm=arm)
            for r in REPLICATES for condition in CONDITIONS for arm in ARMS]


def partner(condition, band):
    if condition not in CONDITIONS or not 0 <= band < 4:
        raise ValueError("unknown condition or band")
    return None if condition == "none" else 1 if condition == "same" or band < 2 else 2


def normal(seed, count, condition, *, dtype=np.float32):
    """The target and channel3 are exactly paired across all three conditions.

    Every channel has the same marginal spectral law and expected variance one.
    Signal+noise coefficient variance is 1+.2² in every condition. None uses
    independent latent draws; it does not remove measurement noise or power.
    """
    if condition not in CONDITIONS or count < 1:
        raise ValueError("invalid normal generator request")
    z = np.zeros((count, 65, 4), np.complex128)
    for b, (left, right) in enumerate(BANDS):
        def gaussian(stream):
            rng = np.random.default_rng(np.random.SeedSequence([int(seed), b, stream]))
            return (rng.normal(size=(count, right-left)) + 1j*rng.normal(size=(count, right-left))) / np.sqrt(2)
        common = gaussian(0)
        for channel in range(4):
            latent = common if channel == 0 or (channel == 1 and condition != "none") else gaussian(200+channel)
            z[:, left:right, channel] = latent + .2*gaussian(100+channel)
        z[:, left:right, 1] *= SIGNS[b]
        if condition == "different" and b >= 2:
            z[:, left:right, [1, 2]] = z[:, left:right, [2, 1]]
    z *= np.sqrt(128 / (2*32*(1+.2**2)))
    return np.fft.irfft(z, n=128, axis=1, norm="ortho").astype(dtype)


def split(cell, role, *, count=None):
    if role not in ROLES:
        raise ValueError("unknown split")
    return normal(cell["data_seed"] + OFFSETS[role], count or SPEC["split_sizes"][role], cell["condition"])


def fit_scaler(x):
    mean = x.astype(np.float64).mean(axis=(0, 1))
    scale = x.astype(np.float64).std(axis=(0, 1), ddof=0)
    if not np.isfinite(x).all() or np.any(scale <= 0):
        raise ValueError("nonfinite or constant fit input")
    return dict(mean=mean.tolist(), scale=scale.tolist(), fit_array_sha256=array_sha(x))


def standardize(x, scaler):
    return ((x.astype(np.float64) - np.asarray(scaler["mean"])) / np.asarray(scaler["scale"])).astype(np.float32)


def alter(clean, family, condition):
    """Whole-record phase transforms preserve magnitude; amplitude2 is explicit.

    Under none, component_flip negates target alone: a valid normal-law transform
    when there is no partner. Its different definition is recorded, not hidden.
    """
    if family not in FAMILIES or condition not in CONDITIONS:
        raise ValueError("unknown frozen transformation")
    if family in ("amplitude2", "nuisance_flip"):
        value = clean.copy(); value[:, :, 0 if family == "amplitude2" else 3] *= 2 if family == "amplitude2" else -1
        return value
    z = np.fft.rfft(clean.astype(np.float64), axis=1, norm="ortho")
    for b, (left, right) in enumerate(BANDS):
        if family.startswith("phase"):
            side = "low" if b < 2 else "high"
            if family.endswith(side):
                z[:, left:right, 0] *= np.exp(1j*np.deg2rad(90 if family.startswith("phase90") else 45))
        elif family == "common_phase90":
            z[:, left:right, :] *= 1j
        elif family == "component_flip":
            z[:, left:right, 0] *= -1
            other = partner(condition, b)
            if other is not None:
                z[:, left:right, other] *= -1
    return np.fft.irfft(z, n=128, axis=1, norm="ortho").astype(clean.dtype)


def positive_order(cell, count=None):
    return np.random.default_rng(np.random.SeedSequence([cell["data_seed"], 150000000])).permutation(
        count or SPEC["split_sizes"]["test"])


def identities(cell, role, indices):
    # No condition, mask, checkpoint choice or transform enters a noise identity.
    return [(f"partner-r{cell['replicate']}-{role}", int(i)) for i in indices]


def construction_audit(clean, condition):
    base = np.abs(np.fft.rfft(clean.astype(np.float64), axis=1))
    rows = []
    for family in FAMILIES:
        value = alter(clean, family, condition)
        error = float(np.max(np.abs(np.abs(np.fft.rfft(value.astype(np.float64), axis=1))-base)))
        rows.append(dict(family=family, finite=bool(np.isfinite(value).all()), array_sha256=array_sha(value),
                         preserves_whole_record_spectral_magnitude=family != "amplitude2", magnitude_max_error=error))
    return rows
