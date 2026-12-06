"""Necessary tiny checks for the seed adapter and contrast algebra; no model/data."""
import ast
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

from summaries import aggregate, describe, interaction

HERE = Path(__file__).resolve().parent


def extract(tree, names, namespace):
    nodes = [node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name in names]
    assert {node.name for node in nodes} == set(names)
    exec(compile(ast.Module(body=nodes, type_ignores=[]), '<seed-adapter-contract>', 'exec'), namespace)


def main():
    for path in HERE.glob('*.py'):
        ast.parse(path.read_text(), filename=str(path))
    tree = ast.parse((HERE / 'adapter.py').read_text())
    namespace = {'contextmanager': contextmanager}
    extract(tree, ['bind'], namespace)
    module = SimpleNamespace(seed=2021)
    try:
        with namespace['bind'](module, seed=3021):
            assert module.seed == 3021
            raise RuntimeError('test restoration on failure')
    except RuntimeError:
        pass
    assert module.seed == 2021

    # Execute the real constructor adapter against tiny stand-ins, so a literal
    # seed(2021) regression cannot silently masquerade as a new training seed.
    calls = []
    fake_model = SimpleNamespace(cuda=lambda: 'cuda-model')
    namespace.update(tm=SimpleNamespace(seed=lambda value: calls.append(('seed', value)),
        CATCHModel=lambda config: calls.append(('construct', config)) or fake_model),
        cf=SimpleNamespace(state_digest=lambda model: calls.append(('digest', model)) or 'hash'),
        install_control=lambda model, mode: calls.append(('control', mode)))
    extract(tree, ['seeded_model'], namespace)
    assert namespace['seeded_model']('config', 'shared', 3021) == ('cuda-model', 'hash')
    assert calls[0] == ('seed', 3021) and calls[1] == ('construct', 'config')
    assert calls[-1] == ('control', 'shared')

    # Verify the real nested binding adapter isolates training and evaluation RNG.
    fake_cf = SimpleNamespace(SEED=2021, PREFLIGHT='old', build='old-build',
        normal_residuals=lambda: fake_cf.SEED, evaluate_normal=lambda: fake_cf.SEED,
        seed='old-seed-function', target_loss=lambda: 'loss')
    namespace.update(cf=fake_cf, EVALUATION_SEED=2021, tm=SimpleNamespace(seed=lambda value: None),
        seeded_build=lambda training_seed, expected: 'new-build', rng_digest=lambda: 'rng')
    extract(tree, ['training_bindings'], namespace)
    audit = []
    try:
        with namespace['training_bindings'](4021, 'new', 'digest', audit):
            assert fake_cf.SEED == 4021 and fake_cf.PREFLIGHT == 'new'
            assert fake_cf.normal_residuals() == 2021 and fake_cf.SEED == 4021
            assert fake_cf.evaluate_normal() == 2021 and fake_cf.SEED == 4021
            fake_cf.seed(4021)
            assert fake_cf.target_loss() == 'loss'
            raise RuntimeError('test nested restoration')
    except RuntimeError:
        pass
    assert fake_cf.SEED == 2021 and fake_cf.PREFLIGHT == 'old' and fake_cf.build == 'old-build'
    assert fake_cf.seed == 'old-seed-function'
    assert audit == [{'update': 1, 'seed': 4021, 'before': 'rng', 'after': 'rng'}]

    starts = np.arange(0, 196608 - 2048 + 1, 128)
    assert len(starts) * 2 == 3042
    assert len(range(0, 3042, 32)) == 96
    schedules = []
    for seed in (2021, 3021, 4021):
        schedule = [seed + epoch * 100000 + step for epoch in range(12) for step in range(96)]
        assert len(schedule) == len(set(schedule)) == 1152
        order = [np.random.default_rng(seed + epoch).permutation(3042) for epoch in range(12)]
        for values in order:
            assert np.array_equal(np.sort(values), np.arange(3042))
        schedules.append(order)
    assert not np.array_equal(schedules[0][0], schedules[1][0])
    assert not np.array_equal(schedules[1][0], schedules[2][0])

    assert abs(interaction({'frequency-real': .8, 'frequency-copy': .5,
                            'shared-real': .6, 'shared-copy': .5}) - .2) < 1e-12
    assert describe([-1, 0, 1]) == {'n_seeds': 3, 'mean': 0., 'sample_sd': 1., 'minimum': -1.,
                                  'maximum': 1., 'positive_seeds': 1, 'zero_seeds': 1, 'negative_seeds': 1}
    tiny = pd.DataFrame({'seed': [2021, 3021, 4021], 'record': [1] * 3,
                         'metric': ['ap'] * 3, 'interaction': [-1., 0., 1.]})
    result = aggregate(tiny, ['record', 'metric'], ['interaction'])
    assert result.iloc[0]['metric'] == 'ap' and result.iloc[0]['summarized_field'] == 'interaction'
    assert result.iloc[0]['sample_sd'] == 1.
    try:
        aggregate(tiny.iloc[:2], ['record', 'metric'], ['interaction'])
    except AssertionError:
        pass
    else:
        raise AssertionError('Incomplete seeds must not be summarized.')
    print('PASS: AST, explicit constructor seed, nested binding restoration, fixed evaluation RNG, '
          '1152-update schedule, contrast sign, sample SD, retained metric identity, incomplete-seed rejection.')


if __name__ == '__main__':
    main()
