"""Frozen R50 point/event scoring; no model, fitting, selection or old results."""
import json

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, precision_recall_fscore_support, roc_auc_score

from common import sha, write_json


def read_labels(root, timestamps, out, contract):
    """Parse original labels only after every new prediction has been persisted."""
    labels, audits = {}, []
    for record, stamps in timestamps.items():
        path = root / f'dataset/hai-23.05/label-test{record}.csv'
        frame = pd.read_csv(path)
        assert list(frame.columns) == ['timestamp', 'label'] and len(frame) == len(stamps)
        label_time = pd.to_datetime(frame.timestamp)
        expected_time = stamps if record == 1 else stamps.floor('min')
        assert label_time.is_monotonic_increasing
        assert np.array_equal(label_time.to_numpy(), expected_time.to_numpy())
        assert set(frame.label.unique()) == {0, 1}
        n = contract['records'][str(record)]['prefix_rows']
        values = frame.label.to_numpy()[:n]
        target = out / f'labels_test{record}.npy'
        np.save(target, values)
        exact = sha(target) == contract['labels_prefix_sha256'][str(record)]
        audits.append(dict(record=record, raw_sha256=sha(path), prefix_rows=n,
            excluded_tail_rows=len(frame) - n, label_alignment=contract['records'][str(record)]['label_alignment'],
            saved_prefix_sha256=sha(target), historical_prefix_digest_exact=exact))
        write_json(out / 'label_audit.json', dict(records=audits,
            labels_parsed_after_all_predictions=True,
            test2_subminute_order_independently_certified=False))
        assert exact, 'Raw label reconstruction differs; do not shift or tune alignment.'
        labels[record] = values.astype(bool)
    return labels


def describe_event(event, alarm, contribution, targets, form):
    a, b = int(event.start_index), int(event.end_exclusive)
    hits = np.flatnonzero(alarm[a:b])
    ranking = [targets[j] for j in np.argsort(-contribution[a:b].mean(0), kind='stable')]
    row = dict(model=f'reference-2021-{form}', seed=2021, scoring=form,
        record=int(event.record), attack_id=event.attack_id, start=a, end_exclusive=b,
        duration=b - a, hit=bool(len(hits)), coverage=float(alarm[a:b].mean()),
        first_hit_delay_rows=int(hits[0]) if len(hits) else None,
        direct_eligible=bool(event.direct_eligible), truth=event.direct_scored_targets,
        ranked_channels=';'.join(ranking))
    if event.direct_eligible:
        truth = set(event.direct_scored_targets.split(';'))
        assert truth and truth <= set(targets)
        for k in (1, 3, 5):
            found = len(set(ranking[:k]) & truth)
            row.update({f'hit{k}': found > 0, f'recall{k}': found / len(truth),
                f'joint{k}': bool(len(hits)) and found > 0,
                f'joint_recall{k}': found / len(truth) if len(hits) else 0.0})
    return row


def score_predictions(out, labels, eligibility, thresholds, targets, energies):
    assert len(eligibility) == 52 and eligibility.direct_eligible.dtype == bool
    assert int(eligibility.direct_eligible.sum()) == 13 and not eligibility.all_named_targets_scored.any()
    assert not eligibility.duplicated(['record', 'attack_id']).any()
    metrics, rows = [], []
    for record, truth in labels.items():
        selected = eligibility[eligibility.record.eq(record)]
        assert len(selected) == {1: 14, 2: 38}[record]
        assert int(selected.direct_eligible.sum()) == {1: 4, 2: 9}[record]
        reconstructed = np.zeros(len(truth), dtype=bool)
        for event in selected.itertuples(index=False):
            a, b = int(event.start_index), int(event.end_exclusive)
            assert 8 <= a < b <= len(truth) and not reconstructed[a:b].any()
            named = set(event.manual_targets.split(';'))
            assert set(filter(None, event.direct_scored_targets.split(';'))) == named & set(targets)
            assert bool(named & set(targets)) == event.direct_eligible
            reconstructed[a:b] = True
        assert np.array_equal(reconstructed, truth), 'Versioned events do not reconstruct original labels.'
        error = np.load(out / f'reference-2021_test{record}_residuals.npy')
        for form, contribution in energies(error).items():
            score = np.load(out / f'reference-2021-{form}_test{record}_scores.npy')
            assert np.array_equal(contribution.mean(1), score) and np.isfinite(score).all()
            alarm = score > thresholds[form]
            precision, recall, f1, _ = precision_recall_fscore_support(
                truth[8:], alarm[8:], average='binary', zero_division=0)
            events = [describe_event(event, alarm, contribution, targets, form)
                      for event in selected.itertuples(index=False)]
            rows.extend(events)
            negative = ~truth[8:]
            false_alarm = alarm[8:] & negative
            episodes = int(np.diff(np.r_[False, false_alarm].astype(int)).clip(0).sum())
            metrics.append(dict(model=f'reference-2021-{form}', seed=2021, scoring=form, record=record,
                points=len(truth) - 8, warmup_excluded=8, positives=int(truth[8:].sum()),
                ap=float(average_precision_score(truth[8:], score[8:])),
                roc_auc=float(roc_auc_score(truth[8:], score[8:])), precision=float(precision),
                recall=float(recall), f1=float(f1), normal_fpr=float(alarm[8:][negative].mean()),
                false_alarm_episodes=episodes, normal_hours=int(negative.sum()) / 3600,
                false_alarm_episodes_per_normal_hour=episodes / (int(negative.sum()) / 3600),
                threshold_unchanged=thresholds[form], events=len(events),
                events_hit=sum(event['hit'] for event in events),
                event_macro_coverage=float(np.mean([event['coverage'] for event in events])),
                event_median_coverage=float(np.median([event['coverage'] for event in events]))))
    events = pd.DataFrame(rows)
    assert len(events) == 156 and len(metrics) == 6
    direct = events[events.direct_eligible]
    aggregate = dict(eligible_events=('attack_id', 'size'), events_hit=('hit', 'sum'))
    for k in (1, 3, 5):
        for field in (f'hit{k}', f'recall{k}', f'joint{k}', f'joint_recall{k}'):
            aggregate[field] = (field, 'mean')
    groups = ['model', 'seed', 'scoring']
    all13 = direct.groupby(groups, as_index=False).agg(**aggregate)
    by_record = direct.groupby(groups + ['record'], as_index=False).agg(**aggregate)
    assert len(all13) == 3 and all13.eligible_events.eq(13).all()
    assert len(by_record) == 6 and by_record.eligible_events.eq(by_record.record.map({1: 4, 2: 9})).all()
    tables = {'metrics.csv': pd.DataFrame(metrics), 'events_and_localization.csv': events,
              'localization_all13.csv': all13, 'localization_by_record.csv': by_record}
    for name, table in tables.items():
        table.to_csv(out / name, index=False)
    return {name: len(table) for name, table in tables.items()}


def compare_reference(out, assets, thresholds, state, row_counts):
    """The old reference is consulted only after fresh predictions and metrics exist."""
    reference = json.loads((assets / 'reference.json').read_text())
    checks = [dict(name='selected_state', exact=state == reference['selected_state_sha256'])]
    checks.extend(dict(name=f'threshold/{form}', exact=value == reference['thresholds'][form])
                  for form, value in thresholds.items())
    for name, expected in reference['prediction_sha256'].items():
        actual = sha(out / name)
        checks.append(dict(name=name, expected_sha256=expected, actual_sha256=actual, exact=actual == expected))
    for name, count in row_counts.items():
        first, second = [pd.read_csv(folder / name, float_precision='round_trip') for folder in (out, assets)]
        error = None
        try:
            pd.testing.assert_frame_equal(first, second, check_exact=True)
        except AssertionError as exception:
            error = str(exception)
        checks.append(dict(name=name, rows=count, exact=error is None, difference=error,
            byte_equal=sha(out / name) == sha(assets / name),
            actual_sha256=sha(out / name), expected_sha256=sha(assets / name)))
    result = dict(all_exact=all(row['exact'] for row in checks), checks=checks,
        expected_reference='Published project R50 seed2021 tables, saved before this check; no new candidate selection.')
    write_json(out / 'comparison.json', result)
    assert result['all_exact'], 'Fresh raw attack evaluation differs; preserve outputs and stop.'
    return result
