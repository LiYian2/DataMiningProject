"""Conservative known-loop penalties, kept separate from the primary model."""
from __future__ import annotations
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from .data import BASE_COLUMNS

GROUPS = {
    "PC": ("P1_PCV01D", "P1_PCV01Z", "P1_PCV02D", "P1_PCV02Z", "P1_PIT01"),
    "LC": ("P1_LCV01D", "P1_LCV01Z", "P1_LIT01"),
    "FC": ("P1_FCV03D", "P1_FCV03Z", "P1_FT03Z"),
    "TC": ("P1_FCV01D", "P1_FCV01Z", "P1_FCV02D", "P1_FCV02Z", "P1_TIT01", "P1_FT02Z"),
    "CC": ("P1_PP04SP", "P1_TIT03"),
}
SHUFFLE_SEED = 19017
STRENGTHS = (0.00125, 0.005, 0.02)
GENERIC_FACTORS = (1 / 16, 1 / 4, 1, 4, 16)
PILOT_UPDATES = 2000


def design():
    """Unknown nodes and documented FC/LC cross-loop links are exempt."""
    by_name = {name: group for group, names in GROUPS.items() for name in names}
    assert len(by_name) == 19 and set(by_name) <= set(BASE_COLUMNS)
    groups = np.asarray([by_name.get(name, "") for name in BASE_COLUMNS])
    known = groups != ""
    offdiag = ~np.eye(29, dtype=bool)
    universe = known[:, None] & known[None, :] & offdiag
    exempt = ((groups[:, None] == "FC") & (groups[None, :] == "LC")) | (
        (groups[:, None] == "LC") & (groups[None, :] == "FC"))
    physical = universe & (groups[:, None] != groups[None, :]) & ~exempt
    permutation = np.arange(29)
    indices = np.flatnonzero(known)
    permutation[indices] = np.random.default_rng(SHUFFLE_SEED).permutation(indices)
    shuffled = physical[np.ix_(permutation, permutation)]
    assert int(physical.sum()) == int(shuffled.sum()) == 260
    assert np.array_equal(np.sort(physical.sum(0)), np.sort(shuffled.sum(0)))
    assert np.array_equal(np.sort(physical.sum(1)), np.sort(shuffled.sum(1)))
    matrices = dict(physical=physical, shuffled=shuffled, generic=offdiag)
    metadata = dict(columns=list(BASE_COLUMNS), groups={k: list(v) for k, v in GROUPS.items()},
                    unknown_nodes=[name for name in BASE_COLUMNS if name not in by_name],
                    exempt_cross_groups=[["FC", "LC"], ["LC", "FC"]],
                    permutation=permutation.tolist(), shuffle_seed=SHUFFLE_SEED,
                    penalty_edges={k: int(v.sum()) for k, v in matrices.items()},
                    edges={k: [[BASE_COLUMNS[i], BASE_COLUMNS[j]] for i, j in zip(*np.where(v))]
                           for k, v in matrices.items()},
                    density_match="all 812 observed off-diagonal expected keep probabilities",
                    strength_candidates=list(STRENGTHS), generic_factors=list(GENERIC_FACTORS),
                    pilot_updates=PILOT_UPDATES,
                    source="official manual pp7-8,12-13; existing reviewed loop_prior.py mapping")
    return matrices, metadata


def penalty(output, variant):
    matrices, _ = design()
    selected = torch.as_tensor(matrices[variant], device=output.logits.device)
    return (2 * output.logits).sigmoid()[..., selected].mean()


@torch.inference_mode()
def validation_density(model, data_dir):
    """Exact generator probabilities on the fixed normal validation list, no MC."""
    from .train import normal_data, validation_windows, batch_windows
    manifest, arrays, timestamps, _ = normal_data(data_dir, "B")
    cfg = model.config
    device = next(model.parameters()).device
    windows = validation_windows(manifest, cfg.seq_len)
    offdiag = ~torch.eye(29, dtype=torch.bool, device=device)
    sums = {record: [0., 0] for record in ("train1", "train2")}
    for start in range(0, len(windows), 32):
        subset = windows[start:start+32]
        values, _ = batch_windows(arrays, timestamps, subset, cfg.seq_len)
        x = torch.from_numpy(values).to(device)
        normalized, _, _ = model.normalize(x, None)
        z = torch.fft.fft(normalized.transpose(1, 2))
        real = z.real.unfold(-1, cfg.patch_size, cfg.patch_stride).transpose(1, 2)
        imag = z.imag.unfold(-1, cfg.patch_size, cfg.patch_stride).transpose(1, 2)
        logits = model.mask_generator.generator(torch.cat((real, imag), -1))
        probabilities = (2 * logits).sigmoid()[..., offdiag].double().mean((1, 2)).cpu().numpy()
        for (record, _), value in zip(subset, probabilities):
            sums[record][0] += float(value)
            sums[record][1] += 1
    per_record = {r: total / count for r, (total, count) in sums.items()}
    return dict(expected_offdiagonal_density=float(np.mean(list(per_record.values()))), by_record=per_record)


def self_test():
    matrices, metadata = design()
    assert metadata["penalty_edges"] == dict(physical=260, shuffled=260, generic=812)
    assert not np.array_equal(matrices["physical"], matrices["shuffled"])
    logits = torch.zeros((2, 31, 29, 29), requires_grad=True)
    from types import SimpleNamespace
    loss = penalty(SimpleNamespace(logits=logits), "physical")
    assert float(loss.detach()) == 0.5
    loss.backward()
    assert torch.all(logits.grad[..., ~torch.from_numpy(matrices["physical"])] == 0)
    assert torch.all(logits.grad[..., torch.from_numpy(matrices["physical"])] > 0)
    return metadata


if __name__ == "__main__":
    print(json.dumps(self_test(), indent=2))
