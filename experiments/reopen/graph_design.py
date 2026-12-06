"""Fixed support graphs and a reversible, parameter-free CATCH restriction."""
import numpy as np


GROUPS = {
    'PC': ('P1_PCV01D', 'P1_PCV01Z', 'P1_PCV02D', 'P1_PCV02Z', 'P1_PIT01'),
    'LC_FC': ('P1_LCV01D', 'P1_LCV01Z', 'P1_LIT01',
              'P1_FCV03D', 'P1_FCV03Z', 'P1_FT03Z'),
    'TC': ('P1_FCV01D', 'P1_FCV01Z', 'P1_FCV02D', 'P1_FCV02Z', 'P1_TIT01', 'P1_FT02Z'),
    'CC': ('P1_PP04SP', 'P1_TIT03'),
}
COMMANDS = ('P1_FCV01D', 'P1_FCV02D', 'P1_FCV03D', 'P1_LCV01D')
SWAPS = {
    'wrong1': (('P1_FCV01D', 'P1_FCV03D'), ('P1_FCV01Z', 'P1_FCV03Z'),
               ('P1_FT02Z', 'P1_FT03Z')),
    'wrong2': (('P1_FCV01D', 'P1_LCV01D'), ('P1_FCV01Z', 'P1_LCV01Z'),
               ('P1_TIT01', 'P1_LIT01')),
}


def design(base):
    """A[i,j] means query i can read key/value j; paths carry information j→i."""
    base = list(base)
    assert len(base) == len(set(base)) == 29
    names = base + [f'padding_{j}' for j in range(29, 50)]
    groups = {g: [base.index(n) for n in values] for g, values in GROUPS.items()}
    known = sorted(j for indices in groups.values() for j in indices)
    assert len(known) == len(set(known)) == 19
    correct = np.eye(50, dtype=bool)
    for indices in groups.values():
        correct[np.ix_(indices, indices)] = True
    universe = np.zeros((50, 50), dtype=bool)
    universe[np.ix_(known, known)] = True
    np.fill_diagonal(universe, False)
    physical = universe & ~correct
    naive = ~physical
    assert universe.sum() == 342 and physical.sum() == 260
    two_hop = naive.astype(np.int16) @ naive.astype(np.int16) > 0
    assert np.count_nonzero(two_hop & physical) == 260
    matrices = dict(physical_forbidden=physical, naive=naive, correct=correct)
    permutations = {}
    for label, swaps in SWAPS.items():
        permutation = np.arange(50)
        for left, right in swaps:
            i, j = base.index(left), base.index(right)
            permutation[i], permutation[j] = j, i
        matrices[label] = correct[np.ix_(permutation, permutation)]
        permutations[label] = permutation.tolist()
    certificates, components = {}, {}
    for label in ('correct', 'wrong1', 'wrong2'):
        a = matrices[label]
        assert a.sum() == 132 and np.array_equal(a, a.T) and np.all(a.diagonal())
        assert np.array_equal(a.sum(1), correct.sum(1))  # Named-query degrees, not their sorted distribution.
        assert np.array_equal(a.astype(np.int16) @ a.astype(np.int16) > 0, a)
        components[label] = sorted({tuple(np.flatnonzero(a[i])) for i in known})
        assert sorted(map(len, components[label])) == [2, 5, 6, 6]
        for block in components[label]:
            if len(block) == 6:
                assert sum(j < 15 for j in block) == 4 and sum(j >= 15 for j in block) == 2
        for valve in ('FCV01', 'FCV02', 'FCV03', 'LCV01', 'PCV01', 'PCV02'):
            assert a[base.index(f'P1_{valve}D'), base.index(f'P1_{valve}Z')]
        assert np.array_equal(a[29:], np.eye(50, dtype=bool)[29:])
        certificates[label] = dict(allowed_entries=int(a.sum()), nonself_known=int((a & universe).sum()),
            named_query_degree=a.sum(1).tolist(), three_layer_reachability_equals_support=True,
            components=[[names[j] for j in block] for block in components[label]],
            all_six_valve_DZ_pairs_preserved=True,
            changed_entries_from_correct=int(np.count_nonzero(a != correct)))
    assert certificates['wrong1']['changed_entries_from_correct'] == 72
    assert certificates['wrong2']['changed_entries_from_correct'] == 72
    assert np.count_nonzero(matrices['wrong1'] != matrices['wrong2']) == 64
    protected = {}
    for command in COMMANDS:
        source_group = next(g for g in ('TC', 'LC_FC') if command in GROUPS[g])
        other = 'LC_FC' if source_group == 'TC' else 'TC'
        targets = [j for j in groups[other] if j < 15]
        assert len(targets) == 4 and base.index(command) >= 15
        protected[command] = dict(source_group=source_group, protected_group=other, targets=targets)
    certificate = dict(names=names, groups=groups, known_indices=known,
        unknown_original_indices=[j for j in range(29) if j not in known], padding_indices=list(range(29, 50)),
        naive_forbidden_edges=260, naive_forbidden_edges_reachable_in_two_hops=260,
        orientation='A[i,j]: query i reads key/value j; input information j to i',
        graph_reachability_is_possible_dependence_not_measured_effect=True,
        permutations=permutations, graphs=certificates, protected=protected,
        wrong_control_scope='Only the two six-node groups are mixed; not full semantic randomization.')
    return matrices, certificate, components


class RestrictedMask:
    """Intersect AFTER the unchanged full50×50 Gumbel draw, before all3 layers.

    strict_attention() must already be installed. Its pre-softmax hook reads the
    updated last_mask, so upstream finite negative logits cannot leak attention.
    """
    def __init__(self, model, support):
        import torch
        self.torch = torch
        self.model = model
        self.support = torch.as_tensor(support, device=next(model.parameters()).device, dtype=torch.bool)
        self.calls, self.masses = [], []
        self.original_sample = None
        self.handles = [model.mask_generator.register_forward_hook(self.restrict)]
        assert len(model.frequency_transformer.transformer.layers) == 3
        for index, (attention, _) in enumerate(model.frequency_transformer.transformer.layers):
            self.handles.append(attention.fn.register_forward_pre_hook(self.layer_input, with_kwargs=True))
            self.handles.append(attention.fn.register_forward_hook(
                lambda module, args, output, index=index: self.observe(index, output)))

    def restrict(self, module, args, output):
        assert output.shape == (module.patch_count, 50, 50), 'Stage A uses B1 only.'
        self.original_sample = output.detach().clone()
        restricted = output * self.support
        module.last_mask = restricted.detach()
        return restricted

    def layer_input(self, module, args, kwargs):
        mask = kwargs['attn_mask']
        assert self.torch.equal(mask, self.model.mask_generator.last_mask)
        assert not self.torch.any(mask[:, ~self.support])

    def observe(self, index, output):
        attention = output[1]
        forbidden = ~self.support[None, None]
        zero_sample = self.model.mask_generator.last_mask[:, None] == 0
        self.calls.append(index)
        self.masses.append((float((attention * forbidden).sum(-1).max()),
                            float((attention * zero_sample).sum(-1).max())))

    def reset(self):
        self.calls.clear(); self.masses.clear()

    def check(self):
        assert self.calls == [0, 1, 2] and len(self.masses) == 3
        assert all(structural == sampled == 0 for structural, sampled in self.masses)
        return dict(layers=list(self.calls), forbidden_mass_by_layer=[list(v) for v in self.masses])

    def remove(self):
        for handle in self.handles:
            handle.remove()
        self.handles.clear()
