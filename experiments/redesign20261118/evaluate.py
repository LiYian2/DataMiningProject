"""Frozen score, report-clock, calibration, and baseline evaluation contracts.

Time indices are zero-based; all intervals are half open. Model inference lives
in predict.py. This module never chooses a setting using attack performance.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import itertools
import json
import time
from pathlib import Path

import numpy as np


QUANTILES = (0.90, 0.95, 0.975, 0.99, 0.995)
TOP_K = (1, 3, 5)


def _segments(segments):
    """Validate ordered, nonoverlapping half-open continuous segments."""
    result = [(int(a), int(b)) for a, b in segments]
    if any(a < 0 or b <= a for a, b in result):
        raise ValueError("segments must be nonempty and nonnegative")
    if any(result[i][1] > result[i + 1][0] for i in range(len(result) - 1)):
        raise ValueError("segments overlap or are unordered")
    return result


def _schedule_row(segment_id, window_start, q, emit_start, complete, partial):
    return dict(segment_id=segment_id, window_start=window_start,
                window_end_exclusive=q + 1, emit_start=emit_start,
                emit_end_exclusive=q + 1, available_at=q,
                n_emitted=q + 1 - emit_start, complete_report=complete,
                partial_kind=partial)


def offline_schedule(segments, length):
    """Full offline support: nonoverlap windows, then one end-aligned tail."""
    if length < 1:
        raise ValueError("length must be positive")
    rows = []
    for sid, (a, b) in enumerate(_segments(segments)):
        if b - a < length:
            continue
        covered = a
        for start in range(a, b - length + 1, length):
            q = start + length - 1
            rows.append(_schedule_row(sid, start, q, covered, True, "none"))
            covered = q + 1
        if covered < b:
            rows.append(_schedule_row(sid, b - length, b - 1, covered, False, "tail"))
    return rows


def report_schedule(segments, length, cadence):
    """Publish at a+L-1+kR; retain first singleton and a final partial release."""
    if length < 1 or not 1 <= cadence <= length:
        raise ValueError("require 1 <= cadence <= length")
    rows = []
    for sid, (a, b) in enumerate(_segments(segments)):
        if b - a < length:
            continue
        first = a + length - 1
        ends = list(range(first, b, cadence))
        if ends[-1] != b - 1:
            ends.append(b - 1)
        emit_start = first
        for i, q in enumerate(ends):
            size = q + 1 - emit_start
            partial = "none" if size == cadence else ("first" if i == 0 else "tail")
            rows.append(_schedule_row(sid, q - length + 1, q, emit_start,
                                      size == cadence, partial))
            emit_start = q + 1
    return rows


def sha256(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_json(path, value):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def write_csv(path, rows):
    rows = list(rows)
    keys = list(dict.fromkeys(key for row in rows for key in row))
    with Path(path).open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


def load_npz(path):
    with np.load(path, allow_pickle=False) as archive:
        return {key: archive[key] for key in archive.files}


def quantile(values, probability):
    values = np.asarray(values, dtype=np.float64)
    if values.ndim != 1 or not len(values) or not np.isfinite(values).all():
        raise ValueError("quantiles require nonempty finite one-dimensional scores")
    return float(np.quantile(values, probability, method="linear"))


def choose_primary_quantile(complete_counts):
    """Choose ONE cadence-shared operating point from normal counts only."""
    counts = [int(value) for value in complete_counts]
    if not counts or min(counts) < 0:
        raise ValueError("complete report counts must be supplied")
    smallest = min(counts)
    primary = 0.95 if smallest >= 100 else (0.90 if smallest >= 50 else None)
    return dict(primary_quantile=primary, minimum_complete_reports=smallest,
                minimum_nominal_tail_observations=5,
                rule="shared q95 if all cadences n>=100; else q90 if n>=50; else exploratory only",
                independence_claim=False)


def calibration_diagnostics(reports, segments_by_record, bootstrap_draws=1000, seed=20261118):
    """Complete releases fit thresholds; partials retain their own diagnostic rows.

    reports is a mapping record -> report artifact. Bootstrap resamples entire
    one-hour normal blocks, retaining all overlapping-window scores inside each
    block. It describes block sensitivity, not independent-report precision.
    """
    values, partials, blocks = [], [], {}
    for record, item in sorted(reports.items()):
        score = np.asarray(item["score"], dtype=np.float64)
        q = np.asarray(item["q"], dtype=np.int64)
        sid = np.asarray(item["segment_id"], dtype=np.int64)
        complete = np.asarray(item["complete_report"], dtype=bool)
        if not (len(score) == len(q) == len(sid) == len(complete)) or not np.isfinite(score).all():
            raise ValueError("invalid calibration reports")
        values.extend(score[complete].tolist())
        for i in np.flatnonzero(complete):
            start = int(segments_by_record[record][int(sid[i])][0])
            key = (record, int(sid[i]), int((q[i] - start) // 3600))
            blocks.setdefault(key, []).append(float(score[i]))
        for i in np.flatnonzero(~complete):
            partials.append(dict(record=record, q=int(q[i]), score=float(score[i]),
                                n_emitted=int(item["emit_end_exclusive"][i] - item["emit_start"][i]),
                                partial_kind=str(item["partial_kind"][i])))
    ordered = np.sort(np.asarray(values, dtype=np.float64))
    result = dict(complete_reports=len(ordered), partial_reports=len(partials),
                  quantile_method="numpy linear (Hyndman-Fan type 7)", comparison="strict >",
                  partial_policy="excluded from fit; same complete-report threshold; nominally unmatched",
                  largest_scores=ordered[-5:][::-1].tolist(), partials=partials,
                  bootstrap_unit="whole one-hour blocks within record and continuous segment",
                  bootstrap_draws=bootstrap_draws, bootstrap_seed=seed,
                  blocks=len(blocks), operating_points=[])
    if not len(ordered):
        return result
    block_arrays = [np.asarray(value) for value in blocks.values()]
    rng = np.random.default_rng(seed)
    bootstrap = []
    if len(block_arrays) > 1 and bootstrap_draws:
        for _ in range(bootstrap_draws):
            indices = rng.integers(0, len(block_arrays), len(block_arrays))
            sample = np.concatenate([block_arrays[i] for i in indices])
            bootstrap.append(np.quantile(sample, QUANTILES, method="linear"))
    for j, p in enumerate(QUANTILES):
        threshold = quantile(ordered, p)
        position = (len(ordered) - 1) * p
        row = dict(quantile=p, threshold=threshold, n=len(ordered),
                   lower_order_rank_1based=int(np.floor(position)) + 1,
                   upper_order_rank_1based=int(np.ceil(position)) + 1,
                   interpolation_weight=position - np.floor(position),
                   strict_exceedances=int(np.count_nonzero(ordered > threshold)),
                   threshold_ties=int(np.count_nonzero(ordered == threshold)),
                   realized_exceedance_fraction=float(np.mean(ordered > threshold)),
                   nominal_tail_observations=len(ordered) * (1 - p),
                   at_least_five_nominal_tail_observations=bool(len(ordered) * (1 - p) >= 5 - 1e-10),
                   partial_exceedances=sum(item["score"] > threshold for item in partials),
                   delete_largest_thresholds=[quantile(ordered[:-k], p) for k in (1, 2, 3) if len(ordered) > k],
                   block_exceedance_fractions=[dict(record=key[0], segment_id=key[1], hour=key[2],
                       n=len(value), exceedances=int(np.count_nonzero(np.asarray(value) > threshold)),
                       fraction=float(np.mean(np.asarray(value) > threshold))) for key, value in blocks.items()])
        if bootstrap:
            interval = np.quantile(np.asarray(bootstrap)[:, j], [0.025, 0.975], method="linear")
            row["block_bootstrap_threshold_interval"] = interval.tolist()
        result["operating_points"].append(row)
    return result


def average_precision(labels, scores):
    """Tie-grouped AP, independently auditable against sklearn."""
    labels = np.asarray(labels, dtype=bool)
    scores = np.asarray(scores, dtype=np.float64)
    if len(labels) != len(scores) or not np.isfinite(scores).all():
        raise ValueError("labels and finite scores must align")
    if not labels.any():
        return None
    order = np.argsort(-scores, kind="stable")
    ends = np.r_[np.flatnonzero(np.diff(scores[order])), len(scores) - 1]
    tp = np.cumsum(labels[order], dtype=np.int64)[ends]
    return float(np.sum(np.diff(np.r_[0, tp]) * tp / (ends + 1)) / tp[-1])


def point_metrics(labels, scores, threshold):
    labels = np.asarray(labels, dtype=bool)
    scores = np.asarray(scores, dtype=np.float64)
    alarm = scores > threshold
    tp = int(np.sum(alarm & labels)); fp = int(np.sum(alarm & ~labels))
    fn = int(np.sum(~alarm & labels))
    return dict(points=len(labels), positive_points=int(labels.sum()),
                prevalence=float(labels.mean()) if len(labels) else None,
                ap=average_precision(labels, scores), threshold=float(threshold),
                precision=tp / (tp + fp) if tp + fp else 0.,
                recall=tp / (tp + fn) if tp + fn else 0.,
                f1=2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.,
                normal_fpr=fp / int((~labels).sum()) if (~labels).any() else None)


def stable_order(energy):
    energy = np.asarray(energy, dtype=np.float64)
    if energy.ndim != 1 or not np.isfinite(energy).all():
        raise ValueError("ranking requires finite per-target energies")
    return np.argsort(-energy, kind="stable")


def target_support(event, targets):
    names = set(filter(None, str(event.get("direct_scored_targets", "")).split(";")))
    if not names <= set(targets):
        raise ValueError("event contains an unrecognized direct target")
    return {targets.index(name) for name in names}


def retrieval(order, support, timely):
    result = {}
    for k in TOP_K:
        found = len(set(order[:k]) & support) if order is not None else 0
        result.update({f"hit_at_{k}":bool(found), f"recall_at_{k}":found / len(support),
                       f"timely_hit_at_{k}":bool(timely and found),
                       f"timely_recall_at_{k}":found / len(support) if timely else 0.})
    return result


def trailing_energy(energy, q, segments, width=64):
    """Mean on actual timestamps, never through a gap or another run."""
    for a, b in segments:
        if a <= q < b:
            selected = np.asarray(energy[max(a, q - width + 1):q + 1], dtype=np.float64)
            if not len(selected) or not np.isfinite(selected).all():
                return None
            return selected.mean(0)
    return None


def expanded_points(prediction, n):
    indices = np.asarray(prediction["row_index"], dtype=np.int64)
    energy = np.asarray(prediction["energy"], dtype=np.float64)
    if len(indices) != len(energy) or np.any(np.diff(indices) <= 0):
        raise ValueError("point rows must be unique and ordered")
    if len(indices) and (indices[0] < 0 or indices[-1] >= n):
        raise ValueError("point row outside record")
    if energy.ndim != 2 or not np.isfinite(energy).all():
        raise ValueError("invalid point energy")
    full = np.full((n, energy.shape[1]), np.nan)
    full[indices] = energy
    available = np.full(n, -1, dtype=np.int64)
    available[indices] = prediction["available_at"]
    if np.any(available[indices] < indices) or np.any(available[indices] >= n):
        raise ValueError("invalid score availability")
    return indices, full, available


def evaluate_offline(prediction, labels, events, targets, threshold, segments,
                     loo_energy=None, loo_fit_rms2=None):
    """Full event denominators; separate retrospective t and actual available q."""
    labels = np.asarray(labels, dtype=bool)
    indices, energy, available = expanded_points(prediction, len(labels))
    score = energy.mean(1)
    alarm = np.zeros(len(labels), dtype=bool); alarm[indices] = score[indices] > threshold
    q_to_rank = {int(q): value for q, value in zip(prediction["q"], prediction["rank_energy"])}
    rows, readouts = [], []
    for event in events:
        a, b = int(event["start_index"]), int(event["end_exclusive"])
        duration = int(event.get("label_duration_points", b-a))
        hits = np.flatnonzero(alarm[a:b])
        t = a + int(hits[0]) if len(hits) else None
        q = int(available[t]) if t is not None else None
        support = target_support(event, targets)
        timely = q is not None and a <= q < b
        valid = int(np.count_nonzero(np.isfinite(score[a:b])))
        row = dict(attack_id=event["attack_id"], record=event["record"], start_index=a,
                   end_exclusive=b, eligible=bool(support), direct_scored_targets=event["direct_scored_targets"],
                   P1_scope=event.get("P1_scope", "unknown"), detected=t is not None,
                   first_positive=t, first_report=q, timely=timely, valid_points=valid,
                   duration=duration, event_coverage=float(alarm[a:b].sum()/duration),
                   unavailable_points=duration-valid)
        rows.append(row)
        if not support:
            continue
        for clock, when in (("sample_t", t), ("available_q", q)):
            catch = (trailing_energy(energy, when, segments) if clock == "sample_t" else q_to_rank.get(when)) if when is not None else None
            values = {"catch":catch}
            if loo_energy is not None:
                loo = trailing_energy(loo_energy, when, segments) if when is not None else None
                values["loo"] = loo
                values["loo_fit_rms"] = None if loo is None else loo / np.maximum(loo_fit_rms2, 1e-12)
            for readout, value in values.items():
                order = stable_order(value) if value is not None else None
                readouts.append(dict(**row, clock=clock, readout=readout,
                    ranked_targets=";".join(targets[j] for j in order) if order is not None else "",
                    **retrieval(order, support, timely)))
    return dict(point=point_metrics(labels[indices], score[indices], threshold), events=rows, readouts=readouts)


def report_episodes(prediction, threshold, segments):
    """Alarm state starts at q; contiguous positive releases form an episode."""
    q = np.asarray(prediction["q"], dtype=np.int64)
    sid = np.asarray(prediction["segment_id"], dtype=np.int64)
    alarm = np.asarray(prediction["score"]) > threshold
    episodes = []
    for segment_id, (a, b) in enumerate(segments):
        indices = np.flatnonzero(sid == segment_id)
        active = None
        for i in indices:
            if alarm[i] and active is None:
                active = int(q[i])
            if not alarm[i] and active is not None:
                episodes.append((active, int(q[i]))); active = None
        if active is not None:
            episodes.append((active, int(b)))
    return episodes


def report_burden(prediction, threshold, segments, labels=None):
    n = max((b for _, b in segments), default=0)
    labels = np.zeros(n, dtype=bool) if labels is None else np.asarray(labels, dtype=bool)
    support = np.zeros(len(labels), dtype=bool)
    q = np.asarray(prediction["q"], dtype=np.int64)
    sid = np.asarray(prediction["segment_id"], dtype=np.int64)
    alarm = np.asarray(prediction["score"]) > threshold
    complete = np.asarray(prediction["complete_report"], dtype=bool)
    normal_report = np.zeros(len(q), dtype=bool)
    for i, (a, b) in enumerate(zip(prediction["emit_start"], prediction["emit_end_exclusive"])):
        normal_report[i] = not labels[int(a):int(b)].any()
    held = np.zeros(len(labels), dtype=bool)
    for segment_id, (_, b) in enumerate(segments):
        indices = np.flatnonzero(sid == segment_id)
        if not len(indices):
            continue
        support[int(q[indices[0]]):b] = True
        stops = np.r_[q[indices[1:]], b]
        for i, stop in zip(indices, stops):
            if alarm[i]:
                held[q[i]:stop] = True
    normal = support & ~labels
    hours = int(normal.sum()) / 3600
    episodes = report_episodes(prediction, threshold, segments)
    starts_normal = sum(not labels[a] for a, _ in episodes)
    wholly_false = sum(not labels[a:b].any() for a, b in episodes)
    def rate(count):
        return count / hours if hours else None
    valid = normal_report
    full = valid & complete; partial = valid & ~complete
    return dict(normal_points=int(normal.sum()), normal_hours=hours, reports=int(valid.sum()),
                positive_reports=int(np.sum(alarm & valid)),
                positive_report_fraction=float(alarm[valid].mean()) if valid.any() else None,
                complete_reports=int(full.sum()), complete_positive_reports=int(np.sum(alarm & full)),
                complete_positive_fraction=float(alarm[full].mean()) if full.any() else None,
                partial_reports=int(partial.sum()), partial_positive_reports=int(np.sum(alarm & partial)),
                partial_nominal_calibration_matched=False,
                new_episodes_during_normal=starts_normal, new_episodes_per_normal_hour=rate(starts_normal),
                wholly_false_episodes=wholly_false, wholly_false_episodes_per_normal_hour=rate(wholly_false),
                held_alarm_normal_points=int(np.sum(held & normal)),
                held_alarm_normal_fraction=float(held[normal].mean()) if normal.any() else None)


def evaluate_reports(prediction, labels, events, targets, threshold, segments,
                     loo_energy=None, loo_fit_rms2=None):
    """One first real positive release q inside each event; never retry ranks."""
    q = np.asarray(prediction["q"], dtype=np.int64)
    alarm = np.asarray(prediction["score"]) > threshold
    episodes = report_episodes(prediction, threshold, segments)
    rows, readouts = [], []
    for event in events:
        a, b = int(event["start_index"]), int(event["end_exclusive"])
        duration = int(event.get("label_duration_points", b-a))
        opportunities = (q >= a) & (q < b)
        hits = np.flatnonzero(opportunities & alarm)
        first = int(hits[0]) if len(hits) else None
        when = int(q[first]) if first is not None else None
        support = target_support(event, targets)
        state_points = sum(max(0, min(b, y) - max(a, x)) for x, y in episodes)
        row = dict(attack_id=event["attack_id"], record=event["record"], start_index=a,
                   end_exclusive=b, eligible=bool(support), direct_scored_targets=event["direct_scored_targets"],
                   P1_scope=event.get("P1_scope", "unknown"), clock_possible=bool(opportunities.any()),
                   reports_in_event=int(opportunities.sum()), timely=first is not None,
                   first_report=when, first_report_partial=bool(not prediction["complete_report"][first]) if first is not None else False,
                   new_episode_in_event=any(a <= x < b for x, _ in episodes),
                   held_alarm_event_fraction=state_points/duration)
        rows.append(row)
        if not support:
            continue
        values = {"catch":prediction["rank_energy"][first] if first is not None else None}
        if loo_energy is not None:
            loo = trailing_energy(loo_energy, when, segments) if when is not None else None
            values["loo"] = loo
            values["loo_fit_rms"] = None if loo is None else loo / np.maximum(loo_fit_rms2, 1e-12)
        for readout, value in values.items():
            order = stable_order(value) if value is not None else None
            readouts.append(dict(**row, readout=readout,
                ranked_targets=";".join(targets[j] for j in order) if order is not None else "",
                **retrieval(order, support, first is not None)))
    return dict(burden=report_burden(prediction, threshold, segments, labels), events=rows, readouts=readouts)


def paired_interactions(rows):
    """Pair seeds and records first; both record APs receive equal weight."""
    outputs = []
    for family in ("main", "access"):
        selected = [row for row in rows if row.get("family") == family]
        for seed in sorted({row["seed"] for row in selected}):
            for record in sorted({row["record"] for row in selected}):
                group = [row for row in selected if row["seed"] == seed and row["record"] == record]
                axes = ("frequency", "shared") if family == "main" else ("visible", "hidden")
                key = "mask" if family == "main" else "access"
                values = {(row[key], row["input"]): row["ap"] for row in group}
                if not all((axis, inp) in values for axis in axes for inp in ("controller", "copy")):
                    raise ValueError(f"incomplete factorial {family}/{seed}/{record}")
                delta = {axis: values[(axis, "controller")] - values[(axis, "copy")] for axis in axes}
                interaction = delta[axes[0]] - delta[axes[1]] if family == "main" else delta[axes[1]] - delta[axes[0]]
                row = dict(family=family, seed=seed, record=record, interaction=interaction,
                           **{f"controller_minus_copy_{axis}":delta[axis] for axis in axes})
                for axis in axes:
                    if (axis, "B") in values:
                        row[f"controller_minus_B_{axis}"] = values[(axis, "controller")] - values[(axis, "B")]
                        row[f"copy_minus_B_{axis}"] = values[(axis, "copy")] - values[(axis, "B")]
                outputs.append(row)
    means = []
    for family in ("main", "access"):
        for seed in sorted({row["seed"] for row in outputs if row["family"] == family}):
            group = [row for row in outputs if row["family"] == family and row["seed"] == seed]
            if len(group) != 2:
                raise ValueError("both attack records must enter equal-record contrasts")
            means.append(dict(family=family, seed=seed, record="equal_record_mean",
                **{key:float(np.mean([row[key] for row in group])) for key in group[0]
                   if key not in ("family", "seed", "record")}))
    summaries = []
    for family in ("main", "access"):
        for record in sorted({str(row["record"]) for row in outputs + means if row["family"] == family}):
            group = [row for row in outputs + means if row["family"] == family and str(row["record"]) == record]
            if not group:
                continue
            for metric in group[0]:
                if metric in ("family", "seed", "record"):
                    continue
                values = np.asarray([row[metric] for row in group])
                summaries.append(dict(family=family, record=record, metric=metric, seeds=len(values),
                    mean=float(values.mean()), sample_sd=float(values.std(ddof=1)) if len(values) > 1 else None,
                    positive=int((values > 0).sum()), negative=int((values < 0).sum())))
    return outputs + means, summaries


def frequency_energy(residual, patch=32, stride=1):
    """Published complex-modulus score with geometric, zero-safe coverage.

    Input has shape (..., time, target); call on each draw before averaging.
    """
    residual = np.asarray(residual, dtype=np.float64)
    length = residual.shape[-2]
    if not 1 <= patch <= length or stride < 1:
        raise ValueError("invalid frequency patch geometry")
    starts = list(range(0, length - patch + 1, stride))
    if starts[-1] != length - patch:
        starts.append(length - patch)
    result = np.zeros_like(residual)
    count = np.zeros(length, dtype=np.int64)
    for start in starts:
        value = np.abs(np.fft.fft(residual[..., start:start + patch, :], axis=-2)).mean(axis=-2)
        result[..., start:start + patch, :] += value[..., None, :]
        count[start:start + patch] += 1
    if np.any(count == 0):
        raise ValueError("frequency patches leave uncovered timestamps")
    return result / count[:, None]


def _manifest(data_dir):
    return json.loads((Path(data_dir) / "manifest.json").read_text())


def _split_segments(manifest, record, split):
    return _segments(manifest["records"][record]["splits"][split]["segments"])


def _load_view(data_dir, record, view):
    return np.load(Path(data_dir) / record / f"{view}.npy", mmap_mode="r")


def _chunks(array, segments, batch=16384):
    for a, b in segments:
        for start in range(a, b, batch):
            yield start, np.asarray(array[start:min(start + batch, b)])


def _baseline_scores(kind, model, values):
    values = np.asarray(values, dtype=np.float64)
    if kind == "pca":
        error = values[:, :15] - model.inverse_transform(model.transform(values))[:, :15]
    elif kind == "loo":
        error = values[:, :15] - (values @ model["coefficient"] + model["intercept"])
    elif kind == "iforest":
        return -model.score_samples(values), None
    else:
        raise ValueError(kind)
    energy = np.square(error)
    return energy.mean(1), energy


def _score_baseline_record(data_dir, manifest, kind, model, view, record, split, length):
    array = _load_view(data_dir, record, view)
    segments = [segment for segment in _split_segments(manifest, record, split) if segment[1]-segment[0] >= length]
    indices, scores, energies = [], [], []
    for start, values in _chunks(array, segments):
        score, energy = _baseline_scores(kind, model, values)
        indices.append(np.arange(start, start + len(values)))
        scores.append(score)
        if energy is not None:
            energies.append(energy)
    result = dict(row_index=np.concatenate(indices) if indices else np.array([], dtype=np.int64),
                  score=np.concatenate(scores) if scores else np.array([], dtype=np.float64))
    result["available_at"] = result["row_index"].copy()
    if energies:
        result["energy"] = np.concatenate(energies)
    return result


def fit_baselines(data_dir, output, length, threads=1):
    """Normal-only PCA/IF/LOO fit, validation choice, and q99 calibration."""
    import joblib
    from sklearn.decomposition import PCA
    from sklearn.ensemble import IsolationForest

    data_dir, output = Path(data_dir), Path(output)
    output.mkdir(parents=True, exist_ok=False)
    manifest = _manifest(data_dir)
    entries = []
    for view in ("B", "controller", "copy"):
        fit = np.concatenate([np.asarray(_load_view(data_dir, record, view)[a:b])
            for record in ("train1", "train2") for a, b in _split_segments(manifest, record, "fit")])
        specifications = [("pca", 0)] + [("iforest", seed) for seed in (2021, 3021, 4021)]
        for kind, seed in specifications:
            started = time.perf_counter()
            model = (PCA(n_components=.95, svd_solver="full").fit(fit) if kind == "pca" else
                     IsolationForest(n_estimators=300, max_samples=256, random_state=seed,
                                     n_jobs=threads).fit(fit))
            entries.append(_save_baseline(data_dir, output, manifest, kind, model, view, seed,
                length, dict(fit_rows=len(fit), fit_seconds=time.perf_counter()-started,
                             retained_rank=int(model.n_components_) if kind == "pca" else None,
                             score_semantics="T reconstruction MSE" if kind == "pca" else "negative whole-input score_samples")))
        del fit
    # Mean-loss Ridge: covariance + alpha I, not unnormalized X'X + alpha I.
    sx = np.zeros(29); sxx = np.zeros((29, 29)); n = 0
    for record in ("train1", "train2"):
        for _, block in _chunks(_load_view(data_dir, record, "B"), _split_segments(manifest, record, "fit")):
            x = np.asarray(block, dtype=np.float64)
            sx += x.sum(0); sxx += x.T @ x; n += len(x)
    mean = sx/n; covariance = sxx/n - np.outer(mean, mean)
    targets = manifest["targets"]
    names = manifest["columns_by_view"]["B"]
    aliases = manifest.get("target_aliases", {})
    choices = []
    models = []
    for alpha in (.001, .01, .1, 1., 10., 100.):
        coefficient = np.zeros((29, 15))
        for j, name in enumerate(targets):
            excluded = {name, *aliases.get(name, [])}
            other = np.array([column not in excluded for column in names])
            coefficient[other, j] = np.linalg.solve(covariance[np.ix_(other, other)] + alpha*np.eye(int(other.sum())),
                                                   covariance[other, j])
        model = dict(coefficient=coefficient, intercept=mean[:15]-mean@coefficient)
        validation = []
        for record in ("train1", "train2"):
            scored = _score_baseline_record(data_dir, manifest, "loo", model, "B", record, "validation", length)
            validation.append(float(scored["score"].mean()))
        choices.append(dict(alpha=alpha, validation_record_mse=validation, validation_mse=float(np.mean(validation))))
        models.append(model)
    selected = min(range(len(choices)), key=lambda i: (choices[i]["validation_mse"], choices[i]["alpha"]))
    model = models[selected]
    squared = np.zeros(15)
    for record in ("train1", "train2"):
        for _, block in _chunks(_load_view(data_dir, record, "B"), _split_segments(manifest, record, "fit")):
            _, energy = _baseline_scores("loo", model, block)
            squared += energy.sum(0)
    model["fit_rms2"] = np.maximum(squared/n, 1e-12)
    entries.append(_save_baseline(data_dir, output, manifest, "loo", model, "B", 0, length,
        dict(fit_rows=n, ridge_convention="mean squared loss + alpha * squared coefficients",
             alpha=choices[selected]["alpha"], alpha_selection=choices, aliases_excluded=aliases,
             fit_rms2=model["fit_rms2"].tolist(), alpha_tie_break="smaller alpha")))
    write_json(output / "baseline_fit_manifest.json", dict(schema_version=1, length=length,
        data_manifest_sha256=sha256(data_dir / "manifest.json"), attack_performance_read=False,
        candidates=entries))


def _save_baseline(data_dir, output, manifest, kind, model, view, seed, length, metadata):
    import joblib
    identifier = f"{kind}-{view}-{seed}"
    folder = output / identifier; folder.mkdir()
    joblib.dump(model, folder / "model.joblib")
    normal = []
    calibration = []
    for record, split in (("train1", "calibration"), ("train2", "calibration"),
                          ("train3", "evaluation"), ("train4", "evaluation")):
        values = _score_baseline_record(data_dir, manifest, kind, model, view, record, split, length)
        path = folder / f"{record}_{split}_offline.npz"
        np.savez(path, **values)
        normal.append(dict(record=record, split=split, path=path.name, sha256=sha256(path)))
        if split == "calibration":
            calibration.extend(values["score"].tolist())
    metadata = dict(id=identifier, family="baseline", kind=kind, input=view, seed=seed,
                    length=length, threshold=quantile(calibration, .99), threshold_quantile=.99,
                    threshold_comparison="strict >", calibration_points=len(calibration),
                    normal_artifacts=normal, model_sha256=sha256(folder / "model.joblib"), **metadata)
    write_json(folder / "fit.json", metadata)
    return dict(id=identifier, kind=kind, input=view, seed=seed,
                model_sha256=metadata["model_sha256"], fit_sha256=sha256(folder / "fit.json"))


def predict_baselines(data_dir, output, freeze_path):
    """Attack prediction is a separate, explicitly frozen stage."""
    import joblib
    data_dir, output = Path(data_dir), Path(output)
    frozen = json.loads(Path(freeze_path).read_text())
    fit_manifest = json.loads((output / "baseline_fit_manifest.json").read_text())
    if not (frozen.get("allow_attack_evaluation") is True and
            frozen.get("data_manifest_sha256") == sha256(data_dir / "manifest.json") and
            frozen.get("baseline_fit_manifest_sha256") == sha256(output / "baseline_fit_manifest.json")):
        raise ValueError("baseline attack barrier does not match frozen normal fit")
    manifest = _manifest(data_dir)
    products = []
    for entry in fit_manifest["candidates"]:
        folder = output / entry["id"]
        for filename, key in (("model.joblib", "model_sha256"), ("fit.json", "fit_sha256")):
            if sha256(folder / filename) != entry[key]:
                raise ValueError("baseline changed after freeze")
        model = joblib.load(folder / "model.joblib")
        for record in ("test1", "test2"):
            path = folder / f"{record}_evaluation_offline.npz"
            if path.exists():
                raise FileExistsError(path)
            values = _score_baseline_record(data_dir, manifest, entry["kind"], model, entry["input"],
                                           record, "evaluation", fit_manifest["length"])
            np.savez(path, **values)
            products.append(dict(id=entry["id"], record=record, path=str(path.relative_to(output)), sha256=sha256(path)))
    write_json(output / "baseline_prediction_manifest.json", dict(freeze_sha256=sha256(freeze_path), products=products,
                                                                  label_values_read=False))


def _prediction_path(candidate, record, split, mode):
    return Path(candidate["prediction_dir"]) / f"{record}_{split}_{mode}.npz"


def calibrate_catalog(data_dir, catalog_path, output):
    """Freeze all normal-only thresholds before attack evaluation."""
    manifest = _manifest(data_dir)
    catalog = json.loads(Path(catalog_path).read_text())
    length = int(catalog["length"])
    cadences = sorted({128, length})
    entries, counts = {}, []
    for candidate in catalog["candidates"]:
        points, hashes, normal_components = [], {}, []
        for record in ("train1", "train2"):
            path = _prediction_path(candidate, record, "calibration", "offline")
            values = load_npz(path)
            points.extend(np.asarray(values["energy"], dtype=np.float64).mean(1).tolist())
            normal_components.append(values)
            hashes[str(path)] = sha256(path)
        reports = {}
        for cadence in cadences:
            normal = {}
            for record in ("train1", "train2"):
                path = _prediction_path(candidate, record, "calibration", f"R{cadence}")
                normal[record] = load_npz(path); hashes[str(path)] = sha256(path)
            diagnostic = calibration_diagnostics(normal, {record:_split_segments(manifest, record, "calibration")
                                                         for record in normal})
            counts.append(diagnostic["complete_reports"])
            reports[str(cadence)] = diagnostic
        sensitivity = {}
        if all("frequency_energy" in value for value in normal_components):
            time_energy = np.concatenate([value["energy"] for value in normal_components]).astype(np.float64)
            freq_energy = np.concatenate([value["frequency_energy"] for value in normal_components]).astype(np.float64)
            scale2 = np.maximum(time_energy.mean(0), 1e-12)
            sensitivity["calibration_rms2"] = scale2.tolist()
            sensitivity["thresholds"] = {}
            for coordinate in ("raw", "calibration_rms"):
                time_value = time_energy if coordinate == "raw" else time_energy / scale2
                freq_value = freq_energy if coordinate == "raw" else freq_energy / np.sqrt(scale2)
                for form, energy in (("TIME", time_value), ("FREQ", freq_value), ("JOINT", time_value+.05*freq_value)):
                    sensitivity["thresholds"][f"{coordinate}/{form}"] = quantile(energy.mean(1), .99)
        entries[candidate["id"]] = dict(point_threshold=quantile(points, .99), calibration_points=len(points),
                                         reports=reports, input_sha256=hashes, score_sensitivity=sensitivity)
    write_json(output, dict(schema_version=1, data_manifest_sha256=sha256(Path(data_dir)/"manifest.json"),
        catalog_sha256=sha256(catalog_path), length=length, primary=choose_primary_quantile(counts),
        candidates=entries, attack_performance_read=False))


def _baseline_loo(data_dir, baseline_dir, record, n):
    if baseline_dir is None:
        return None, None
    folder = Path(baseline_dir) / "loo-B-0"
    path = folder / f"{record}_evaluation_offline.npz"
    saved = load_npz(path)
    energy = np.full((n, 15), np.nan)
    energy[saved["row_index"]] = saved["energy"]
    fit = json.loads((folder/"fit.json").read_text())
    return energy, np.asarray(fit["fit_rms2"])


def scoring_view(prediction, form, coordinate, scale2):
    """Readout-only variants; changing this view never changes a TIME alarm."""
    output = dict(prediction)
    time_value = np.asarray(prediction["energy"], dtype=np.float64)
    time_rank = np.asarray(prediction["rank_energy"], dtype=np.float64)
    freq_value = np.asarray(prediction["frequency_energy"], dtype=np.float64)
    freq_rank = np.asarray(prediction["rank_frequency_energy"], dtype=np.float64)
    if coordinate == "calibration_rms":
        time_value = time_value / scale2; time_rank = time_rank / scale2
        freq_value = freq_value / np.sqrt(scale2); freq_rank = freq_rank / np.sqrt(scale2)
    elif coordinate != "raw":
        raise ValueError("unknown scoring coordinate")
    if form == "TIME":
        output["energy"], output["rank_energy"] = time_value, time_rank
    elif form == "FREQ":
        output["energy"], output["rank_energy"] = freq_value, freq_rank
    elif form == "JOINT":
        output["energy"], output["rank_energy"] = time_value + .05*freq_value, time_rank + .05*freq_rank
    else:
        raise ValueError("unknown score form")
    return output


def fixed_offline_scoring_readouts(prediction, detector_events, targets, segments, n):
    """Evaluate alternate rankings at unchanged first TIME t/q triggers."""
    _, energy, _ = expanded_points(prediction, n)
    rank_at_q = {int(q): value for q, value in zip(prediction["q"], prediction["rank_energy"])}
    rows = []
    for event in detector_events:
        support = target_support(event, targets)
        if not support:
            continue
        for clock, when in (("sample_t", event["first_positive"]), ("available_q", event["first_report"])):
            value = None if when is None else (trailing_energy(energy, when, segments) if clock == "sample_t" else rank_at_q.get(when))
            order = stable_order(value) if value is not None else None
            rows.append(dict(**event, clock=clock,
                ranked_targets=";".join(targets[j] for j in order) if order is not None else "",
                **retrieval(order, support, event["timely"])))
    return rows


def localization_summary(rows):
    groups = {}
    keys = ("id", "family", "input", "mask", "access", "seed", "record", "cadence",
            "threshold_kind", "quantile", "primary", "clock", "readout")
    for row in rows:
        groups.setdefault(tuple(row.get(name) for name in keys), []).append(row)
    result = []
    for key, group in groups.items():
        row = dict(zip(keys, key), eligible_events=len(group), timely_events=sum(x["timely"] for x in group))
        for k in TOP_K:
            row.update({f"joint_hit_at_{k}":sum(x[f"hit_at_{k}"] for x in group),
                        f"joint_recall_at_{k}":float(np.mean([x[f"recall_at_{k}"] for x in group])),
                        f"joint_timely_hit_at_{k}":sum(x[f"timely_hit_at_{k}"] for x in group),
                        f"joint_timely_recall_at_{k}":float(np.mean([x[f"timely_recall_at_{k}"] for x in group]))})
        result.append(row)
    return result


def ranking_jaccard(rows):
    keys = ("family", "input", "mask", "access", "record", "cadence", "threshold_kind", "quantile", "clock", "readout")
    groups = {}
    for row in rows:
        groups.setdefault(tuple(row.get(name) for name in keys), {}).setdefault(row["seed"], {})[row["attack_id"]] = row
    result = []
    for key, group in groups.items():
        for left, right in itertools.combinations(sorted(group), 2):
            if set(group[left]) != set(group[right]):
                raise ValueError("seed rankings have different event populations")
            for k in TOP_K:
                values, both_missing, one_missing = [], 0, 0
                for event in group[left]:
                    a = set(filter(None, group[left][event]["ranked_targets"].split(";")[:k]))
                    b = set(filter(None, group[right][event]["ranked_targets"].split(";")[:k]))
                    if not (a or b):
                        both_missing += 1
                    else:
                        one_missing += int(not a or not b)
                        values.append(len(a & b)/len(a | b))
                result.append(dict(zip(keys, key), seed_a=left, seed_b=right, k=k,
                    eligible_events=len(group[left]), both_missing=both_missing, one_missing=one_missing,
                    mean_jaccard=float(np.mean(values)) if values else None,
                    convention="one missing=0; both missing excluded and counted"))
    return result


def evaluate_catalog(data_dir, catalog_path, calibration_path, freeze_path, output, baseline_dir=None):
    data_dir, output = Path(data_dir), Path(output)
    catalog = json.loads(Path(catalog_path).read_text())
    calibrated = json.loads(Path(calibration_path).read_text())
    frozen = json.loads(Path(freeze_path).read_text())
    expected = dict(data_manifest_sha256=sha256(data_dir/"manifest.json"),
                    catalog_sha256=sha256(catalog_path), calibration_sha256=sha256(calibration_path))
    if frozen.get("allow_attack_evaluation") is not True or any(frozen.get(k) != v for k, v in expected.items()):
        raise ValueError("evaluation barrier does not match data/catalog/normal calibration")
    if any(calibrated.get(k) != v for k, v in expected.items() if k != "calibration_sha256"):
        raise ValueError("normal calibration belongs to another catalog or data manifest")
    # All attack predictions must exist before loading any label value here.
    modes = ["offline"] + [f"R{x}" for x in sorted({128, int(catalog["length"])})]
    prediction_hashes = {}
    for candidate in catalog["candidates"]:
        for record in ("test1", "test2"):
            for mode in modes:
                path = _prediction_path(candidate, record, "evaluation", mode)
                prediction_hashes[str(path)] = sha256(path)
        for path, digest in calibrated["candidates"][candidate["id"]]["input_sha256"].items():
            if sha256(path) != digest:
                raise ValueError("normal predictions changed after calibration")
    output.mkdir(parents=True, exist_ok=False)
    manifest = _manifest(data_dir)
    with (data_dir/"events.csv").open() as stream:
        events = list(csv.DictReader(stream))
    labels = {record:np.load(data_dir/record/"labels.npy").astype(bool) for record in ("test1", "test2")}
    targets = manifest["targets"]
    point_rows, offline_events, offline_readouts = [], [], []
    report_rows, report_events, report_readouts = [], [], []
    sensitivity_metrics, sensitivity_fixed = [], []
    for candidate in catalog["candidates"]:
        metadata = {key:candidate.get(key) for key in ("id", "family", "input", "mask", "access", "seed")}
        thresholds = calibrated["candidates"][candidate["id"]]
        for record in ("train3", "train4", "test1", "test2"):
            n = len(np.load(data_dir/record/"timestamps.npy", mmap_mode="r"))
            truth = labels.get(record, np.zeros(n, dtype=bool))
            selected = [event for event in events if event["record"] == record]
            segments = _split_segments(manifest, record, "evaluation")
            reference = candidate.get("family") == "main" and candidate.get("input") == "B" and candidate.get("mask") == "frequency"
            loo, scale = _baseline_loo(data_dir, baseline_dir, record, n) if reference and baseline_dir is not None else (None, None)
            saved = load_npz(_prediction_path(candidate, record, "evaluation", "offline"))
            result = evaluate_offline(saved, truth, selected, targets, thresholds["point_threshold"], segments, loo, scale)
            point_rows.append(dict(**metadata, record=record, **result["point"],
                events=len(selected), eligible_events=sum(bool(target_support(e, targets)) for e in selected),
                detected=sum(row["detected"] for row in result["events"]), timely=sum(row["timely"] for row in result["events"])))
            offline_events.extend(dict(**metadata, **row) for row in result["events"])
            offline_readouts.extend(dict(**metadata, **row) for row in result["readouts"])
            sensitivity = thresholds.get("score_sensitivity", {})
            for label, limit in sensitivity.get("thresholds", {}).items():
                coordinate, form = label.split("/")
                variant = scoring_view(saved, form, coordinate, np.asarray(sensitivity["calibration_rms2"]))
                identity = dict(**metadata, coordinate=coordinate, score_form=form)
                own = evaluate_offline(variant, truth, selected, targets, limit, segments)
                sensitivity_metrics.append(dict(**identity, record=record, **own["point"],
                    events=len(selected), detected=sum(row["detected"] for row in own["events"]),
                    timely=sum(row["timely"] for row in own["events"])))
                sensitivity_fixed.extend(dict(**identity, **row) for row in
                    fixed_offline_scoring_readouts(variant, result["events"], targets, segments, n))
            for cadence, diagnostic in thresholds["reports"].items():
                saved = load_npz(_prediction_path(candidate, record, "evaluation", f"R{cadence}"))
                operating_points = [("point_q99", None, thresholds["point_threshold"])] + [
                    ("report", row["quantile"], row["threshold"]) for row in diagnostic["operating_points"]]
                for kind, probability, threshold in operating_points:
                    identity = dict(**metadata, cadence=int(cadence), threshold_kind=kind, quantile=probability,
                                    primary=kind=="report" and probability==calibrated["primary"]["primary_quantile"])
                    result = evaluate_reports(saved, truth, selected, targets, threshold, segments, loo, scale)
                    report_rows.append(dict(**identity, record=record, threshold=threshold, **result["burden"],
                        events=len(selected), timely_events=sum(row["timely"] for row in result["events"]),
                        clock_possible_events=sum(row["clock_possible"] for row in result["events"])))
                    report_events.extend(dict(**identity, **row) for row in result["events"])
                    report_readouts.extend(dict(**identity, **row) for row in result["readouts"])
    contrasts, summary = paired_interactions([row for row in point_rows if row["record"].startswith("test")])
    tables = dict(point_metrics=point_rows, offline_events=offline_events, offline_localization=offline_readouts,
                  report_metrics=report_rows, report_events=report_events, report_localization=report_readouts,
                  paired_contrasts=contrasts, contrast_summary=summary,
                  offline_localization_summary=localization_summary(offline_readouts),
                  report_localization_summary=localization_summary(report_readouts),
                  offline_ranking_jaccard=ranking_jaccard(offline_readouts),
                  report_ranking_jaccard=ranking_jaccard(report_readouts))
    tables.update(score_sensitivity_metrics=sensitivity_metrics,
                  score_sensitivity_fixed_time_localization=sensitivity_fixed)
    for name, rows in tables.items():
        write_csv(output/f"{name}.csv", rows)
    write_json(output/"evaluation_receipt.json", dict(**expected, freeze_sha256=sha256(freeze_path),
        prediction_sha256=prediction_hashes, all_predictions_precede_label_load=True,
        table_sha256={name:sha256(output/f"{name}.csv") for name in tables},
        expected_events=len(events), expected_eligible_events=sum(bool(target_support(e, targets)) for e in events)))


def evaluate_baselines(data_dir, baseline_dir, output):
    """Metrics only after the prediction manifest certifies both attack records."""
    data_dir, baseline_dir, output = Path(data_dir), Path(baseline_dir), Path(output)
    receipt = json.loads((baseline_dir/"baseline_prediction_manifest.json").read_text())
    fit_manifest = json.loads((baseline_dir/"baseline_fit_manifest.json").read_text())
    expected = {(entry["id"], record) for entry in fit_manifest["candidates"] for record in ("test1", "test2")}
    if {(row["id"], row["record"]) for row in receipt["products"]} != expected:
        raise ValueError("incomplete baseline attack predictions")
    for product in receipt["products"]:
        if sha256(baseline_dir/product["path"]) != product["sha256"]:
            raise ValueError("changed baseline prediction")
    manifest = _manifest(data_dir)
    with (data_dir/"events.csv").open() as stream:
        events = list(csv.DictReader(stream))
    output.mkdir(parents=True, exist_ok=False)
    cells, event_rows, readouts = [], [], []
    for entry in fit_manifest["candidates"]:
        folder = baseline_dir/entry["id"]
        fit = json.loads((folder/"fit.json").read_text())
        for record in ("train3", "train4", "test1", "test2"):
            saved = load_npz(folder/f"{record}_evaluation_offline.npz")
            n = len(np.load(data_dir/record/"timestamps.npy", mmap_mode="r"))
            labels = np.load(data_dir/record/"labels.npy").astype(bool) if record.startswith("test") else np.zeros(n, bool)
            index, score = saved["row_index"], saved["score"]
            alarm = np.zeros(n, dtype=bool); alarm[index] = score > fit["threshold"]
            valid = np.zeros(n, dtype=bool); valid[index] = True
            normal = valid & ~labels
            false = alarm & normal
            starts = false & ~np.r_[False, false[:-1]]
            for a, _ in _split_segments(manifest, record, "evaluation"):
                starts[a] = false[a]
            normal_hours = int(normal.sum())/3600
            metadata = dict(id=entry["id"], family="baseline", input=entry["input"], seed=entry["seed"], kind=entry["kind"], record=record)
            selected = [event for event in events if event["record"] == record]
            current_events = []
            segments = _split_segments(manifest, record, "evaluation")
            full_energy = np.full((n, 15), np.nan)
            if "energy" in saved:
                full_energy[index] = saved["energy"]
            for event in selected:
                a, b = int(event["start_index"]), int(event["end_exclusive"])
                duration = int(event["label_duration_points"])
                hits = np.flatnonzero(alarm[a:b]); first = a+int(hits[0]) if len(hits) else None
                support = target_support(event, manifest["targets"])
                row = dict(**metadata, attack_id=event["attack_id"], eligible=bool(support), detected=first is not None,
                           timely=first is not None, first_positive=first, first_report=first,
                           event_coverage=float(alarm[a:b].sum()/duration), valid_points=int(valid[a:b].sum()),
                           duration=duration, score_access="contemporary point observations")
                current_events.append(row)
                if support and "energy" in saved:
                    value = trailing_energy(full_energy, first, segments) if first is not None else None
                    order = stable_order(value) if value is not None else None
                    readouts.append(dict(**row, readout=entry["kind"], clock="point", ranked_targets=";".join(manifest["targets"][j] for j in order) if order is not None else "",
                                         **retrieval(order, support, first is not None)))
            event_rows.extend(current_events)
            cells.append(dict(**metadata, **point_metrics(labels[index], score, fit["threshold"]),
                normal_hours=normal_hours, false_episodes=int(starts.sum()),
                episodes_per_normal_hour=float(starts.sum()/normal_hours) if normal_hours else None,
                events=len(selected), detected=sum(row["detected"] for row in current_events)))
    for name, rows in dict(baseline_metrics=cells, baseline_events=event_rows, baseline_localization=readouts).items():
        write_csv(output/f"{name}.csv", rows)
    write_json(output/"receipt.json", dict(prediction_manifest_sha256=sha256(baseline_dir/"baseline_prediction_manifest.json"),
                                           complete_before_label_load=True, expected_events=len(events)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("baselines-fit", "baselines-predict", "baselines-evaluate", "calibrate", "evaluate"):
        sub = commands.add_parser(name)
        sub.add_argument("--data-dir", type=Path, required=True)
        sub.add_argument("--out", type=Path, required=True)
        if name == "baselines-fit":
            sub.add_argument("--length", type=int, required=True)
            sub.add_argument("--threads", type=int, default=1)
        if name in ("baselines-predict", "evaluate"):
            sub.add_argument("--freeze", type=Path, required=True)
        if name in ("calibrate", "evaluate"):
            sub.add_argument("--catalog", type=Path, required=True)
        if name == "evaluate":
            sub.add_argument("--calibration", type=Path, required=True)
            sub.add_argument("--baseline-dir", type=Path)
        if name == "baselines-evaluate":
            sub.add_argument("--baseline-dir", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "baselines-fit":
        fit_baselines(args.data_dir, args.out, args.length, args.threads)
    elif args.command == "baselines-predict":
        predict_baselines(args.data_dir, args.out, args.freeze)
    elif args.command == "calibrate":
        calibrate_catalog(args.data_dir, args.catalog, args.out)
    elif args.command == "baselines-evaluate":
        evaluate_baselines(args.data_dir, args.baseline_dir, args.out)
    else:
        evaluate_catalog(args.data_dir, args.catalog, args.calibration, args.freeze, args.out, args.baseline_dir)


if __name__ == "__main__":
    main()
