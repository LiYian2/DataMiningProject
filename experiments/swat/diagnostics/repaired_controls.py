"""Seed-2021 paired full-training controls after successful captured-failure replay.

Same data, optimizer, loss, epochs and initialization as the official score profile.
Both arms use the direct-logit mask repair and identical finite-value instrumentation.
Only RevIN differs. Original published reproduction and failures remain untouched.
"""
import argparse
import json
from pathlib import Path
import sys
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import first_nonfinite as diagnostic
from stable_mask import install_stable_mask
from ts_benchmark.baselines.catch.layers.RevIN import RevIN


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('variant', choices=['revin', 'norevin'])
    args = parser.parse_args()
    benchmark = diagnostic.benchmark
    gate = benchmark.ROOT/'results/swat/captured-mask-replay-full/result.json'
    evidence = json.loads(gate.read_text())
    stable = next(row for row in evidence['full'] if row['variant']=='stable')
    assert stable['loss_finite'] and not stable['nonfinite_gradient_parameters']
    assert not next(row for row in evidence['full'] if row['variant']=='original')['mask']['mask_finite']
    name = 'catch-score-stable-mask' + ('-norevin' if args.variant=='norevin' else '')
    out = benchmark.ROOT/'results/swat/full'/f'{name}-2021'
    diagnostic.OUT = out
    details = {'variant':args.variant, 'seed':2021,
               'repair':'Original two-class log-odds replaced by algebraically equivalent [a, -a].',
               'replay_evidence':str(gate), 'test_prefix':446464,
               'comparison':'Both arms repaired; only RevIN differs. Compare repaired RevIN to original score-2021 separately.',
               'no_optimizer_or_loss_change':True}

    class RepairedModel(diagnostic.InstrumentedModel):
        def __init__(self, config):
            super().__init__(config)
            assert not config.affine
            if args.variant == 'revin':
                # affine=0 adds no trainable parameters and consumes no random draws.
                self.revin_layer = RevIN(config.c_in, affine=config.affine,
                                         subtract_last=config.subtract_last)
            install_stable_mask(self.mask_generator)
            details['parameter_count'] = sum(p.numel() for p in self.parameters())

    diagnostic.module.CATCHModel = RepairedModel
    diagnostic.module.EarlyStopping = diagnostic.FiniteStopping
    benchmark.PROTOCOL['test_evaluation_length'] = 446464
    try:
        benchmark.run(SimpleNamespace(model=name, seed=2021, pilot=False))
    finally:
        if out.exists():
            benchmark.write_json(out/'control.json',details)
            for path in (Path(__file__), Path(diagnostic.__file__),
                         Path(__file__).parents[1]/'stable_mask.py'):
                (out/path.name).write_text(path.read_text())


if __name__ == '__main__':
    main()
