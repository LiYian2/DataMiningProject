"""One-factor SWaT follow-ups; unchanged full normal data and upstream optimizer.

Window changes also change head capacity. These are configuration sensitivity
experiments, not capacity-matched causal estimates. Test labels never select runs.
"""
import argparse
import importlib
import json
from pathlib import Path
from types import SimpleNamespace

import torch
import run as benchmark


class IdentityRevIN(torch.nn.Module):
    """Disable norm/denorm/transform together; global train StandardScaler stays."""
    def forward(self, value, mode):
        if mode not in ('norm', 'denorm', 'transform'):
            raise ValueError(mode)
        return value


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('variant', choices=['no-revin', 'window-1024', 'window-4096'])
    args = parser.parse_args()
    module = importlib.import_module('ts_benchmark.baselines.catch.CATCH')
    original_model = module.CATCHModel
    details = {'variant': args.variant, 'seed': 2021, 'parameter_count': None,
               'baseline': 'results/swat/full/catch-score-2021',
               'comparison_prefix': 446464, 'purpose': 'Exploratory SWaT hypothesis development'}
    class ControlledModel(original_model):
        def __init__(self, config):
            super().__init__(config)
            if args.variant == 'no-revin':
                assert not config.affine
                self.revin_layer = IdentityRevIN()
                value = torch.tensor([[[1.], [3.]]])
                for mode in ('norm','denorm','transform'):
                    assert torch.equal(self.revin_layer(value,mode),value)
            details['parameter_count'] = sum(p.numel() for p in self.parameters())
            details['train_windows'] = benchmark.PROTOCOL['fit_end']-config.seq_len+1
            details['updates_per_epoch'] = (details['train_windows']+config.batch_size-1)//config.batch_size
    module.CATCHModel = ControlledModel
    original_config = benchmark.upstream_config
    def config(profile):
        path, parameters = original_config(profile)
        if args.variant.startswith('window-'):
            parameters['seq_len'] = int(args.variant.split('-')[1])
        return path, parameters
    benchmark.upstream_config = config
    # Largest shared whole-window prefix for 1024/2048/4096, no synthetic tail zeros.
    benchmark.PROTOCOL['test_evaluation_length'] = 446464
    name = 'catch-score-' + args.variant
    destination = benchmark.ROOT / 'results/swat/full' / f'{name}-2021'
    try:
        benchmark.run(SimpleNamespace(model=name, seed=2021, pilot=False))
    finally:
        if destination.exists():
            benchmark.write_json(destination/'control.json',details)
            (destination/'controls.py').write_text(Path(__file__).read_text())

if __name__ == '__main__': main()
