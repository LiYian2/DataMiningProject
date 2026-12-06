"""One frozen LOO29 Ridge evaluation on already-observed HAI attacks."""
from datetime import datetime, timezone
import json
import os
import shutil
import sys
import time
import traceback

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, precision_recall_fscore_support, roc_auc_score

from path_ridge import DATA, HERE, MODEL, PERIODS, ROOT, residuals, sha, write_json

BASE = ROOT / 'results/evidence_paths/path-ridge-v1'
OUT = ROOT / 'results/evidence_paths/ridge-attacks-v1'
ATTACK = ROOT / 'results/relations/attack-data-2021'
ELIGIBILITY = ROOT / 'results/context/attack-eligibility/event_eligibility.csv'
N, WARMUP, TOP_K = {1: 53248, 2: 229376}, 8, (1, 3, 5)
LABELS = {1: ROOT / 'results/hai/expanded-2021/labels.npy',
          2: ROOT / 'results/hai/test2-confirmation-v2-2021/labels.npy'}


def now():
    return datetime.now(timezone.utc).isoformat()


def unchanged(frozen):
    for relative, expected in frozen.items():
        assert sha(ROOT / relative) == expected, f'Changed frozen input: {relative}'


def freeze():
    for folder in (BASE, DATA, ATTACK):
        assert json.loads((folder / 'status.json').read_text())['status'] == 'COMPLETED'
    manifest = json.loads((BASE / 'manifest.json').read_text())
    assert manifest['fit_examples'] == 393216 and manifest['nominal_parameters'] == 435
    assert manifest['model'] == MODEL and manifest['normal_only'] and not manifest['scaler_refit']
    assert not manifest['attack_data_used'] and not manifest['train4_used']
    assert manifest['numpy'] == np.__version__, 'Preserve the fit runtime for exact replay.'
    values = json.loads((BASE / 'thresholds.json').read_text())
    assert values['score'] == 'mean15_squared_residual' and np.isfinite(values['time']) and values['time'] >= 0
    # Verify the saved fit provenance; no fit, normal-development scoring or train4 load.
    frozen = {**manifest['source_hashes'], **manifest['data_hashes']}
    unchanged(frozen)
    paths = [BASE / name for name in ('model.npz', 'thresholds.json', 'manifest.json', 'status.json',
                                     'validation1_residuals.npy', 'validation1_scores.npy')]
    paths += [ATTACK / 'data_manifest.json', ELIGIBILITY, *LABELS.values()]
    paths += [ATTACK / f'test{record}_real.npy' for record in N]
    paths += [HERE / name for name in ('evaluate_ridge.py', 'RIDGE_ATTACK_PROTOCOL.md', 'path_ridge.py')]
    frozen.update({str(path.relative_to(ROOT)): sha(path) for path in paths})
    attack_manifest = json.loads((ATTACK / 'data_manifest.json').read_text())
    assert attack_manifest['normal_scaler_sha256'] == sha(DATA / 'scaler.pkl')
    for record in N:
        metadata = next(row for row in attack_manifest['records'] if row['record'] == record)
        assert metadata['evaluated_rows'] == N[record]
        assert metadata['array_sha256'] == frozen[str((ATTACK / f'test{record}_real.npy').relative_to(ROOT))]
    for relative in frozen:
        path = ROOT / relative
        if path.suffix in ('.py', '.md') or path.parent == BASE and path.suffix in ('.json', '.npz'):
            destination = OUT / 'source' / relative
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(path, destination)
            assert sha(destination) == frozen[relative]
    write_json(OUT / 'source_freeze.json', dict(created_utc=now(), input_and_source_sha256=frozen,
        model=MODEL, threshold=values['time'], score=values['score'], prediction_chunk_rows=8192,
        labels_parsed=False, label_files_hashed_as_bytes_only=True, train4_used=False))
    return float(values['time']), frozen


def errors(values, model, start=0, end=None):
    end = len(values) if end is None else end
    assert values.dtype == np.float32 and values.shape[1] == 50
    # Identical helper, slicing and block size to the original normal evaluation.
    return np.concatenate([residuals(values[a:min(a + 8192, end)], model)
                           for a in range(start, end, 8192)])


def predict(frozen):
    with np.load(BASE / 'model.npz') as saved:
        model = {name: saved[name] for name in saved.files}
    coefficient, intercept = model['coefficient'], model['intercept']
    assert coefficient.shape == (29, 15) and intercept.shape == (15,)
    assert coefficient.dtype == intercept.dtype == np.float64 and coefficient.flags.c_contiguous
    assert np.isfinite(coefficient).all() and np.isfinite(intercept).all()
    assert int(model['fit_examples']) == 393216 and np.array_equal(np.diag(coefficient[:15]), np.zeros(15))
    _, a, b = PERIODS['validation1']
    actual = errors(np.load(DATA / 'train1_real.npy', mmap_mode='r'), model, a, b)
    scores = np.square(actual).mean(1)
    expected = np.load(BASE / 'validation1_residuals.npy')
    old_scores = np.load(BASE / 'validation1_scores.npy')
    np.save(OUT / 'validation1_actual_residuals.npy', actual)
    np.save(OUT / 'validation1_actual_scores.npy', scores)
    replay = dict(residuals_exact=bool(np.array_equal(actual, expected)),
        scores_exact=bool(np.array_equal(scores, old_scores)),
        residual_max_abs_difference=float(np.max(np.abs(actual - expected))),
        score_max_abs_difference=float(np.max(np.abs(scores - old_scores))))
    write_json(OUT / 'replay.json', replay)
    assert replay['residuals_exact'] and replay['scores_exact'], 'Exact replay failed; actual arrays retained, no tolerance relaxation.'
    predictions = {}
    for record in N:
        values = np.load(ATTACK / f'test{record}_real.npy', mmap_mode='r')
        assert values.shape == (N[record], 50)
        error = errors(values, model); score = np.square(error).mean(1)
        assert error.shape == (N[record], 15) and np.isfinite(score).all()
        for kind, array in (('residuals', error), ('scores', score)):
            path = OUT / f'{MODEL}_test{record}_{kind}.npy'
            np.save(path, array); predictions[path.name] = sha(path)
    unchanged(frozen)
    write_json(OUT / 'prediction_status.json', dict(status='BOTH_RECORDS_SAVED_BEFORE_LABEL_PARSE',
        completed_utc=now(), prediction_sha256=predictions, labels_parsed=False))
    return predictions


def evaluate(threshold, predictions):
    assert json.loads((OUT / 'prediction_status.json').read_text())['status'] == 'BOTH_RECORDS_SAVED_BEFORE_LABEL_PARSE'
    for name, digest in predictions.items():
        assert sha(OUT / name) == digest
    eligibility = pd.read_csv(ELIGIBILITY, keep_default_na=False)
    assert eligibility.direct_eligible.dtype == bool and len(eligibility) == 52 and eligibility.direct_eligible.sum() == 13
    assert not eligibility.duplicated(['record', 'attack_id']).any()
    columns = json.loads((DATA / 'columns.json').read_text()); targets = columns['targets']
    assert len(targets) == len(set(targets)) == 15 and columns['base'][:15] == targets
    metrics, events, ranks, label_audit = [], [], [], []
    for record in N:
        raw = np.load(LABELS[record]); assert raw.shape == (N[record],) and np.isin(raw, (0, 1)).all()
        labels = raw.astype(bool); event_info = eligibility[eligibility.record == record]
        assert len(event_info) == {1: 14, 2: 38}[record] and event_info.direct_eligible.sum() == {1: 4, 2: 9}[record]
        rebuilt = np.zeros(N[record], dtype=bool)
        for event in event_info.itertuples(index=False):
            a, b = int(event.start_index), int(event.end_exclusive)
            assert WARMUP <= a < b <= N[record] and not rebuilt[a:b].any()
            rebuilt[a:b] = True
        assert np.array_equal(rebuilt, labels)
        np.save(OUT / f'test{record}_labels.npy', labels)
        label_audit.append(dict(record=record, sha256=sha(LABELS[record]), event_intervals_exact=True))
        energy = np.square(np.load(OUT / f'{MODEL}_test{record}_residuals.npy'))
        score = np.load(OUT / f'{MODEL}_test{record}_scores.npy')
        assert np.array_equal(energy.mean(1), score)
        alarm = score > threshold; candidate = []
        for event in event_info.itertuples(index=False):
            a, b = int(event.start_index), int(event.end_exclusive)
            detected = np.flatnonzero(alarm[a:b]); contribution = energy[a:b].mean(0)
            order = np.argsort(-contribution, kind='stable'); ranking = [targets[j] for j in order]
            row = dict(model=MODEL, scoring='time', record=record, attack_id=event.attack_id,
                start=a, end_exclusive=b, duration=b-a, hit=bool(len(detected)), coverage=float(alarm[a:b].mean()),
                first_hit_delay_rows=int(detected[0]) if len(detected) else None,
                direct_eligible=bool(event.direct_eligible), truth=event.direct_scored_targets,
                ranked_channels=';'.join(ranking))
            if event.direct_eligible:
                truth = set(event.direct_scored_targets.split(';')); assert truth and truth <= set(targets)
                for k in TOP_K:
                    found = len(set(ranking[:k]) & truth)
                    row.update({f'hit{k}': found > 0, f'recall{k}': found / len(truth),
                                f'joint{k}': row['hit'] and found > 0,
                                f'joint_recall{k}': found / len(truth) if row['hit'] else 0.0})
            events.append(row); candidate.append(row)
            ranks.extend(dict(record=record, attack_id=event.attack_id, rank=k+1, target=targets[j],
                              mean_squared_residual=float(contribution[j])) for k, j in enumerate(order))
        y, decisions = labels[WARMUP:], alarm[WARMUP:]
        precision, recall, f1, _ = precision_recall_fscore_support(y, decisions, average='binary', zero_division=0)
        episodes = int(np.diff(np.r_[False, decisions & ~y].astype(int)).clip(0).sum()); hours = int((~y).sum()) / 3600
        metrics.append(dict(model=MODEL, scoring='time', record=record, points=len(y), positives=int(y.sum()),
            warmup_excluded=WARMUP, ap=float(average_precision_score(y, score[WARMUP:])),
            roc_auc=float(roc_auc_score(y, score[WARMUP:])), precision=float(precision), recall=float(recall), f1=float(f1),
            normal_fpr=float(decisions[~y].mean()), false_alarm_episodes=episodes, normal_hours=hours,
            false_alarm_episodes_per_normal_hour=episodes/hours, threshold_unchanged=threshold,
            events=len(candidate), events_hit=sum(row['hit'] for row in candidate),
            event_macro_coverage=float(np.mean([row['coverage'] for row in candidate])),
            event_median_coverage=float(np.median([row['coverage'] for row in candidate]))))
    pd.DataFrame(metrics).to_csv(OUT / 'metrics.csv', index=False)
    table = pd.DataFrame(events); table.to_csv(OUT / 'events_and_localization.csv', index=False)
    pd.DataFrame(ranks).to_csv(OUT / 'event_channel_ranks.csv', index=False)
    direct = table[table.direct_eligible]; assert len(direct) == 13
    aggregate = dict(eligible_events=('attack_id', 'size'), events_hit=('hit', 'sum'))
    for k in TOP_K:
        for field in (f'hit{k}', f'recall{k}', f'joint{k}', f'joint_recall{k}'):
            aggregate[field] = (field, 'mean')
    direct.groupby('model', as_index=False).agg(**aggregate).to_csv(OUT / 'localization_all13.csv', index=False)
    direct.groupby(['model', 'record'], as_index=False).agg(**aggregate).to_csv(OUT / 'localization_by_record.csv', index=False)
    write_json(OUT / 'label_audit.json', dict(labels_parsed_after_all_predictions=True, records=label_audit,
        events=52, partial_direct_eligible_events=13, fully_covered_root_cause_events=0))


def main():
    OUT.mkdir(parents=True, exist_ok=False)
    wall, cpu, phase = time.perf_counter(), time.process_time(), 'freeze'
    write_json(OUT / 'status.json', dict(status='RUNNING', started_utc=now(), host=os.uname().nodename))
    try:
        threshold, frozen = freeze(); phase = 'normal_replay_and_prediction'
        predictions = predict(frozen); phase = 'label_evaluation'
        evaluate(threshold, predictions); unchanged(frozen)
        write_json(OUT / 'manifest.json', dict(completed_utc=now(), elapsed_seconds=time.perf_counter()-wall,
            cpu_seconds=time.process_time()-cpu, python=sys.version, numpy=np.__version__,
            models_fitted=0, threshold_updates=0, score_forms=['mean15_squared_residual'], train4_used=False,
            evaluation='Exploratory repeated evaluation of already-observed attacks; no fresh holdout.',
            normal_replay='Exact original8192-block residual and score equality.',
            predictions_saved_before_label_parse=True, common_warmup_excluded=WARMUP,
            localization_scope='All13 partial direct-target events, misses retained; not causal root truth.',
            source_freeze_sha256=sha(OUT / 'source_freeze.json')))
        write_json(OUT / 'status.json', dict(status='COMPLETED', completed_utc=now()))
    except Exception:
        write_json(OUT / 'status.json', dict(status='FAILED', phase=phase, traceback=traceback.format_exc()))
        raise


if __name__ == '__main__':
    main()
