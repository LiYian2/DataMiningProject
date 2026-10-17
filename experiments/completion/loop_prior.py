"""Small, parameter-free soft-loop loss for the existing CATCH mask generator.

The owner trains/evaluates models; this module only defines the prior, observes
the existing linear logits, and supplies the frozen strength/density rules.
"""
import math

import numpy as np
import torch


GROUPS = {
    'PC': ('P1_PCV01D', 'P1_PCV01Z', 'P1_PCV02D', 'P1_PCV02Z', 'P1_PIT01'),
    'LC': ('P1_LCV01D', 'P1_LCV01Z', 'P1_LIT01'),
    'FC': ('P1_FCV03D', 'P1_FCV03Z', 'P1_FT03Z'),
    'TC': ('P1_FCV01D', 'P1_FCV01Z', 'P1_FCV02D', 'P1_FCV02Z', 'P1_TIT01', 'P1_FT02Z'),
    'CC': ('P1_PP04SP', 'P1_TIT03'),
}
SHUFFLE_SEED = 19017
GRADIENT_SEEDS = {1: 81201, 2: 81202}
VARIANTS = ('physical', 'shuffled', 'generic')


def make_design(base_columns, channels=50):
    """Return bool matrices and a JSON-ready manifest; only the original29 enter.

    A permutation indexes which original prior-node role is assigned to each
    observed node. Permuting the whole matrix also moves its FC/LC exemptions.
    """
    columns = list(base_columns)
    assert len(columns) == len(set(columns)) == 29 and channels == 50
    group_by_name = {name: group for group, names in GROUPS.items() for name in names}
    assert len(group_by_name) == 19 and set(group_by_name) <= set(columns)
    known = np.array([i for i, name in enumerate(columns) if name in group_by_name])
    group = np.full(channels, '', dtype=object)
    for i in known:
        group[i] = group_by_name[columns[i]]
    is_known = group != ''
    universe = is_known[:, None] & is_known[None, :] & ~np.eye(channels, dtype=bool)
    exempt = (((group[:, None] == 'FC') & (group[None, :] == 'LC')) |
              ((group[:, None] == 'LC') & (group[None, :] == 'FC')))
    physical = universe & (group[:, None] != group[None, :]) & ~exempt
    permutation = np.arange(channels)
    permutation[known] = np.random.default_rng(SHUFFLE_SEED).permutation(known)
    shuffled = physical[np.ix_(permutation, permutation)]
    assert int(universe.sum()) == 342 and int(physical.sum()) == 260
    assert int(shuffled.sum()) == 260 and not np.array_equal(physical, shuffled)
    assert np.array_equal(np.sort(physical.sum(1)), np.sort(shuffled.sum(1)))
    assert np.array_equal(np.sort(physical.sum(0)), np.sort(shuffled.sum(0)))
    assert not (shuffled & ~universe).any()
    matrices = dict(physical=physical, shuffled=shuffled, generic=universe.copy(),
                    known_offdiag=universe)
    manifest = dict(
        groups={g: list(names) for g, names in GROUPS.items()},
        base_columns=columns, channels=channels, known_indices=known.tolist(),
        known_names=[columns[i] for i in known],
        exempt_known_cross_groups=[['FC', 'LC'], ['LC', 'FC']],
        penalty_edges={name: int(matrices[name].sum()) for name in VARIANTS},
        density_denominator=342, shuffle_seed=SHUFFLE_SEED,
        shuffled_role_source_index=permutation.tolist(),
        shuffled_role_source_name={columns[i]: columns[permutation[i]] for i in known},
        shuffled_changed_penalty_entries=int(np.count_nonzero(shuffled != physical)),
        unknown_and_padding_directly_penalized=False,
        unknown_probabilities_guaranteed_unchanged=False,
        shuffle_includes_exemptions=True,
    )
    return matrices, manifest


class LoopPrior:
    """Observe actual logits without changing model parameters, forward or RNG.

    The live logits keep their autograd graph for penalty(); density() detaches.
    Remove this observer after use. It is deliberately not a model submodule.
    """
    def __init__(self, model, matrices, variant):
        assert variant in VARIANTS
        self.module = model.mask_generator
        self.variant = variant
        device = self.module.generator[0].weight.device
        self.penalized = torch.as_tensor(matrices[variant], dtype=torch.bool, device=device)
        self.physical = torch.as_tensor(matrices['physical'], dtype=torch.bool, device=device)
        self.known = torch.as_tensor(matrices['known_offdiag'], dtype=torch.bool, device=device)
        self.offdiag = ~torch.eye(50, dtype=torch.bool, device=device)
        self.logits = None
        self.handle = self.module.generator[0].register_forward_hook(self._capture)

    def _capture(self, _module, _args, logits):
        assert logits.ndim == 3 and logits.shape[-2:] == (50, 50)
        self.logits = logits

    def probabilities(self):
        if self.logits is None:
            raise RuntimeError('Run the existing CATCH forward before using the prior')
        # controlled_mask samples [a, -a]; sigmoid(a) would be the wrong probability.
        return torch.sigmoid(2 * self.logits)

    def penalty(self):
        return self.probabilities()[..., self.penalized].mean()

    def density(self):
        """Weighted validation aggregation must use known_edge_observations.

        known_by_patch_expected gives one mean per frequency patch, for diagnosis;
        the matching rule uses the pooled known342 expectation, not these entries.
        """
        probability = self.probabilities().detach()
        sampled = self.module.last_mask.detach()
        assert sampled.shape == probability.shape
        patches = self.module.patch_count
        assert probability.shape[0] % patches == 0
        known = probability[..., self.known]
        return dict(
            known_expected=float(known.double().mean()),
            known_sampled=float(sampled[..., self.known].double().mean()),
            known_edge_observations=known.numel(),
            global_expected=float(probability[..., self.offdiag].double().mean()),
            global_sampled=float(sampled[..., self.offdiag].double().mean()),
            penalized_expected=float(probability[..., self.penalized].double().mean()),
            common_physical_expected=float(probability[..., self.physical].double().mean()),
            known_by_patch_expected=known.reshape(-1, patches, 342).double().mean((0, 2)).cpu().tolist(),
            known_by_query_expected=known.reshape(-1, 19, 18).double().mean((0, 2)).cpu().tolist(),
        )

    def remove(self):
        self.handle.remove()
        self.logits = None


def gradient_probe_starts():
    """Same32 legal fit windows for each of records1/2, never validation/test."""
    starts = np.arange(0, 196608 - 2048 + 1, 128)
    return starts[np.linspace(0, len(starts) - 1, 32, dtype=int)]


def mask_gradient_norm(loss, model, retain_graph=True):
    """No .grad accumulation or optimizer update; keep all requires_grad flags."""
    parameters = tuple(model.mask_generator.parameters())
    gradients = torch.autograd.grad(loss, parameters, retain_graph=retain_graph, allow_unused=True)
    squared = [gradient.detach().double().square().sum() for gradient in gradients if gradient is not None]
    value = math.sqrt(float(torch.stack(squared).sum())) if squared else 0.0
    if not math.isfinite(value):
        raise FloatingPointError('Nonfinite mask gradient norm')
    return value


def calibrate_strength(base_norms, physical_norms):
    """Exactly two fixed normal batches; all structural arms share this strength."""
    base, prior = [float(x) for x in base_norms], [float(x) for x in physical_norms]
    if len(base) != 2 or len(prior) != 2 or not all(math.isfinite(x) and x > 0 for x in base + prior):
        raise ValueError('Need two finite, positive base and physical-prior gradient norms')
    base_rms, prior_rms = math.hypot(*base) / math.sqrt(2), math.hypot(*prior) / math.sqrt(2)
    primary = 0.10 * base_rms / prior_rms
    if not math.isfinite(primary) or primary <= 0:
        raise FloatingPointError('Invalid gradient-scaled prior strength')
    return dict(lambda_primary=primary, lambda_weak=primary / 10,
                target_initial_gradient_ratio=0.10, base_mask_gradient_norms=base,
                physical_mask_gradient_norms=prior, base_gradient_rms=base_rms,
                physical_gradient_rms=prior_rms, no_optimizer_updates=True)


def density_matching_step(target, history, lambda_primary):
    """At most3 generic fits, using only pooled normal-validation known342 density.

    history entries contain 'strength' and 'density'. First try the primary
    strength; then move a factor4 in the needed direction. The last try uses log
    interpolation if bracketed, otherwise one more factor4 step. A nonmonotone
    pair aborts matching. Every tried model remains reported.
    """
    target, primary = float(target), float(lambda_primary)
    if not (math.isfinite(target) and 0 < target < 1 and math.isfinite(primary) and primary > 0):
        raise ValueError('Invalid target density or primary strength')
    if len(history) > 3:
        raise ValueError('Generic density fitting is capped at three fits')
    entries = [(float(row['strength']), float(row['density'])) for row in history]
    if not all(math.isfinite(a) and a > 0 and math.isfinite(d) and 0 <= d <= 1 for a, d in entries):
        raise ValueError('Invalid generic matching history')
    if not entries:
        return dict(status='RUN', next_strength=primary, tolerance=0.005)
    # A result cannot legitimize an extra/off-sequence fit after matching stopped.
    for index, (strength, _density) in enumerate(entries):
        prior = density_matching_step(target, history[:index], primary)
        if prior['status'] != 'RUN' or not math.isclose(
                strength, prior['next_strength'], rel_tol=1e-12, abs_tol=0):
            raise ValueError('Generic history does not follow the frozen controller')
    best = min(range(len(entries)), key=lambda i: (abs(entries[i][1] - target), i))
    distance = abs(entries[best][1] - target)
    ordered = sorted(entries)
    if any(low == high or d_low <= d_high
           for (low, d_low), (high, d_high) in zip(ordered, ordered[1:])):
        return dict(status='UNMATCHED', reason='nonmonotone_or_flat_density_response',
                    closest_index=best, absolute_density_error=distance, tolerance=0.005)
    if distance <= 0.005:
        return dict(status='MATCHED', selected_index=best, absolute_density_error=distance, tolerance=0.005)
    if len(entries) == 3:
        return dict(status='UNMATCHED', closest_index=best, absolute_density_error=distance, tolerance=0.005)
    strength, density = entries[-1]
    if len(entries) == 1:
        following = strength * (4 if density > target else 0.25)
    else:
        (low, d_low), (high, d_high) = ordered
        if d_high < target < d_low:
            weight = (d_low - target) / (d_low - d_high)
            following = math.exp(math.log(low) + weight * (math.log(high) - math.log(low)))
        else:
            following = strength * (4 if density > target else 0.25)
    return dict(status='RUN', next_strength=following, tolerance=0.005)
