"""Fixture-only checks for matched content visibility, without formal fits."""
import argparse
import hashlib
from pathlib import Path

import numpy as np
import torch

from support import A2, CONFIG, ROOT, write, verify_source
from runtime import setup
from neural import (N, build, fit_statistics_from, losses, predict,
                    per_channel_scores, scores, state_hash)


ATOL = 2e-6
RTOL = 2e-5


def checks(out):
    out = Path(out)
    if out.exists():
        raise FileExistsError('Do not overwrite fixture receipt')
    environment = setup()
    frozen = verify_source('neural')
    passed = []
    detail = []
    import scipy, sklearn, einops
    observed = {'python': environment['python'], 'torch': environment['torch'],
                'numpy': environment['numpy'], 'scipy': scipy.__version__,
                'sklearn': sklearn.__version__, 'einops': einops.__version__}
    expected = {'python': '3.12.3', 'torch': '2.7.1+cu126', 'numpy': '2.2.6',
                'scipy': '1.18.1', 'sklearn': '1.6.1', 'einops': '0.8.1'}
    assert observed == expected, (observed, expected)
    passed.append('declared existing environment matches runtime versions')

    fit = A2.make_normal(999, 48, 'mixed').astype(np.float32)
    fixture = A2.make_normal(1000, 8, 'mixed').astype(np.float32)
    stats = fit_statistics_from(fit)
    assert stats['windows'] == 48 and stats['origin'] == 'normal_fit_only'
    # Recompute from the fit input only; a held-out shift must not mutate buffers.
    np.testing.assert_array_equal(stats['mean'], fit.mean((0, 1), dtype=np.float32))
    np.testing.assert_array_equal(stats['stdev'], np.sqrt(fit.var((0, 1), dtype=np.float32) + np.float32(1e-5)))
    passed.append('statistics derive from declared fixture fit input only')

    visible = build('visible_fixed', 999, stats)
    hidden = build('hidden_fixed', 999, stats)
    assert state_hash(visible) == state_hash(hidden)
    expected_params = 234256
    assert sum(p.numel() for p in visible.parameters()) == expected_params
    assert sum(p.numel() for p in hidden.parameters()) == expected_params
    passed.append('paired arms have identical initial state, fit buffers and parameter counts')

    x = torch.from_numpy(fixture).to(CONFIG['device'])

    def check_cached_statistics(model, values, target):
        layer = model.core.revin_layer
        assert torch.equal(layer.mean[:, 0, target], model.fit_mean[target].expand(len(values)))
        assert torch.equal(layer.stdev[:, 0, target], model.fit_stdev[target].expand(len(values)))
        others = [index for index in range(4) if index != target]
        native_mean = values.mean(dim=1, keepdim=True).detach()
        native_stdev = torch.sqrt(values.var(dim=1, keepdim=True, unbiased=False) + layer.eps).detach()
        torch.testing.assert_close(layer.mean[:, :, others], native_mean[:, :, others], atol=1e-6, rtol=0)
        torch.testing.assert_close(layer.stdev[:, :, others], native_stdev[:, :, others], atol=1e-6, rtol=0)
        detail.append({'check': 'cached_target_and_context_statistics', 'arm': model.arm,
                       'target': target, 'target_exact': True,
                       'context_mean_max_abs': float((layer.mean[:, :, others] - native_mean[:, :, others]).abs().max()),
                       'context_stdev_max_abs': float((layer.stdev[:, :, others] - native_stdev[:, :, others]).abs().max())})
    expected_graph = np.eye(4); expected_graph[0, 1] = expected_graph[1, 0] = 1
    for arm, model in [('visible_fixed', visible), ('hidden_fixed', hidden)]:
        model.eval()
        before = state_hash(model)
        with torch.inference_mode():
            torch.manual_seed(999)
            all_output, all_spectrum, all_dc = model(x)
            individual_outputs = []
            individual_spectra = []
            for target in range(4):
                torch.manual_seed(999)
                output, spectrum, dc = model.forward_view(x, target)
                check_cached_statistics(model, x, target)
                individual_outputs.append(output[:, :, target])
                individual_spectra.append(spectrum[:, :, target])
                assert torch.isfinite(dc)
            separate = torch.stack(individual_outputs, dim=-1)
            separate_spectrum = torch.stack(individual_spectra, dim=-1)
            torch.testing.assert_close(all_output, separate, atol=ATOL, rtol=RTOL)
            torch.testing.assert_close(all_spectrum, separate_spectrum, atol=ATOL, rtol=RTOL)
            detail.append({'check': 'four_view_vs_separate', 'arm': arm,
                           'output_max_abs': float((all_output - separate).abs().max()),
                           'spectrum_max_abs': float((all_spectrum - separate_spectrum).abs().max())})
        masks = model.core.mask_generator.last_mask.cpu().numpy()
        np.testing.assert_array_equal(masks, np.broadcast_to(expected_graph, masks.shape))
        for layer, _ in model.core.frequency_transformer.transformer.layers:
            assert layer.fn.last_blocked_mass == 0
        assert before == state_hash(model)
        passed.append(arm + ': four-view selection agrees with separate views and graph is exact')

    # Replace each target arbitrarily, including its mean, scale and temporal
    # shape. Compare complete per-view computation, not all4 stitched outputs:
    # other selected targets are allowed to use the changed channel as context.
    with torch.inference_mode():
        for target in range(4):
            altered = x.clone()
            replacement = torch.sin(torch.arange(128, device=x.device, dtype=x.dtype) * .371) * 3 + 7
            altered[:, :, target] = replacement
            for arm, model in [('visible_fixed', visible), ('hidden_fixed', hidden)]:
                torch.manual_seed(999)
                original = model.forward_view(x, target)
                check_cached_statistics(model, x, target)
                torch.manual_seed(999)
                changed = model.forward_view(altered, target)
                check_cached_statistics(model, altered, target)
                maximum = float((original[0][:, :, target] - changed[0][:, :, target]).abs().max())
                if arm == 'hidden_fixed':
                    for original_value, changed_value in zip(original, changed):
                        assert torch.equal(original_value, changed_value)
                else:
                    assert maximum > 1e-6
                detail.append({'check': 'own_target_replacement', 'target': target,
                               'arm': arm, 'selected_prediction_max_abs_change': maximum})
    passed.append('hidden selected-view output/spectrum/DC are exactly target-independent; visible predictions respond')
    passed.append('every fixed forward-view caches exact fit target statistics and native non-target window statistics')

    # A genuine native RevIN bridge: temporarily restore the original bound
    # RevIN.forward descriptor, then compare to the four-view visible-own adapter.
    bridge = build('visible_fixed', 999, stats, normalization_mode='own').eval()
    with torch.inference_mode():
        torch.manual_seed(999)
        bridged = bridge(x)
        hooked = bridge.core.revin_layer.forward
        native = type(bridge.core.revin_layer).forward.__get__(bridge.core.revin_layer)
        try:
            bridge.core.revin_layer.forward = native
            torch.manual_seed(999)
            reference = bridge.core(x)
        finally:
            bridge.core.revin_layer.forward = hooked
        for actual, expected_value in zip(bridged, reference):
            torch.testing.assert_close(actual, expected_value, atol=ATOL, rtol=RTOL)
        detail.append({'check': 'visible_own_native_bridge',
                       'output_max_abs': float((bridged[0] - reference[0]).abs().max()),
                       'spectrum_max_abs': float((bridged[1] - reference[1]).abs().max()),
                       'dc_abs': float((bridged[2] - reference[2]).abs())})
    passed.append('visible-own four-view fixture matches native CATCH evaluation within predeclared tolerance')

    training_rng = {}
    for arm, model in [('visible_fixed', visible), ('hidden_fixed', hidden)]:
        original_state = state_hash(model)
        prediction, aggregate = predict(model, fixture, 999)
        np.testing.assert_array_equal(prediction, predict(model, fixture, 999)[0])
        changed = fixture.copy(); changed[:, :, 2:] *= 2
        np.testing.assert_array_equal(prediction[:, :, :2], predict(model, changed, 999)[0][:, :, :2])
        channel = per_channel_scores(fixture, prediction)
        for name in aggregate:
            np.testing.assert_allclose(channel[name].mean(1), aggregate[name], atol=1e-12, rtol=1e-12)
        cpu = build(arm, 999, stats, device='cpu')
        np.testing.assert_allclose(prediction, predict(cpu, fixture, 999)[0], atol=ATOL, rtol=RTOL)
        model.train()
        torch.manual_seed(999)
        output, spectrum, dc = model(x)
        loss, mse, frequency = losses(model, x, output, spectrum, dc)
        reference = torch.fft.fft((x - model.fit_mean[None, None]) / model.fit_stdev[None, None], dim=1)
        torch.testing.assert_close(frequency, (spectrum - reference).abs().mean(), atol=0, rtol=0)
        loss.backward()
        training_rng[arm] = (torch.get_rng_state().clone(),
                             torch.cuda.get_rng_state(x.device).clone())
        assert torch.isfinite(loss)
        assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
        assert state_hash(model) == original_state
        passed.append(arm + ': deterministic inference, graph isolation, channel score decomposition, CPU tolerance and finite full-loss backward')

    for device_index, label in [(0, 'cpu'), (1, 'cuda')]:
        visible_rng = training_rng['visible_fixed'][device_index]
        hidden_rng = training_rng['hidden_fixed'][device_index]
        assert torch.equal(visible_rng, hidden_rng)
        detail.append({'check': 'paired_training_rng_consumption', 'device': label,
                       'exact': True, 'seed': 999,
                       'state_sha256': hashlib.sha256(visible_rng.cpu().numpy().tobytes()).hexdigest()})
    passed.append('paired training forward/backward consumes identical CPU and CUDA RNG states without optimizer steps')

    assert frozen == verify_source('neural')
    out.parent.mkdir(parents=True, exist_ok=True)
    write(out, {'status': 'PASSED', 'fixture_seeds': [999, 1000], 'formal_data_used': False,
                'source_freeze_sha256': frozen, 'checks': passed, 'detail': detail,
                'cross_batch_device_tolerance': {'atol': ATOL, 'rtol': RTOL},
                'exact_invariance_required': True, 'environment': {**environment, **observed}})
    print('WITNESS target visibility fixtures PASSED', len(passed), 'groups on', environment['gpu_name'], flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', type=Path, required=True)
    checks(parser.parse_args().out)
