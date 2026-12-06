"""Small experiment helpers; no changes to earlier frozen experiments."""
import csv
import hashlib
import importlib.util
import json
import subprocess
from pathlib import Path
import numpy as np
from sklearn.metrics import average_precision_score

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
CONFIG = json.loads((HERE/'config.json').read_text())


def load_file(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


A2 = load_file('frozen_a2_generator', ROOT/'experiments/relation_cancellation/data.py')


def sha(path):
    with Path(path).open('rb') as handle:
        return hashlib.file_digest(handle, 'sha256').hexdigest()


def array_sha(value):
    h = hashlib.sha256()
    h.update(str(value.dtype).encode()); h.update(str(value.shape).encode())
    h.update(np.ascontiguousarray(value).tobytes())
    return h.hexdigest()


def write(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False)+'\n')


def table(path, rows):
    with Path(path).open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(dict.fromkeys(k for r in rows for k in r)), lineterminator='\n')
        writer.writeheader(); writer.writerows(rows)


def read_table(path):
    with Path(path).open(newline='') as handle:
        return list(csv.DictReader(handle))


def verify_source(task):
    path = HERE/f'FREEZE_{task}.json'
    for name, digest in json.loads(path.read_text())['sha256'].items():
        assert sha(ROOT/name) == digest, name
    return sha(path)


def a2_baselines():
    # The frozen module imports its own sibling named data. Resolve that name
    # for import only; its imported symbols remain bound to the A2 generator.
    import sys
    previous = sys.modules.get('data')
    sys.modules['data'] = A2
    try:
        module = load_file('frozen_a2_baselines', ROOT/'experiments/relation_cancellation/baselines.py')
    finally:
        if previous is None: sys.modules.pop('data', None)
        else: sys.modules['data'] = previous
    return module.Baselines


def commit():
    return subprocess.check_output(['git', '-C', str(ROOT), 'rev-parse', 'HEAD'], text=True).strip()


def metrics(clean, candidate, threshold, anomalous):
    before, after = clean > threshold, candidate > threshold
    n = len(after); count = int(after.sum()); p = count/n; z = 1.959963984540054
    center = (p+z*z/(2*n))/(1+z*z/n)
    half = z*np.sqrt(p*(1-p)/n+z*z/(4*n*n))/(1+z*z/n)
    return dict(examples=n, anomalous=anomalous, threshold=float(threshold),
        ap=float(average_precision_score(np.r_[np.zeros(n), np.ones(n)], np.r_[clean, candidate])) if anomalous else None,
        alarm_count=count, alarm_fraction=float(after.mean()),
        alarm_wilson95_lower=float(max(0, center-half)), alarm_wilson95_upper=float(min(1, center+half)),
        clean_false_positives=int(before.sum()), clean_fpr=float(before.mean()),
        newly_alarming_count=int((after & ~before).sum()), newly_alarming_fraction=float((after & ~before).mean()),
        paired_score_change=float(np.mean(candidate-clean)))


def summary(rows, keys):
    grouped = {}
    for row in rows:
        grouped.setdefault(tuple(row[k] for k in keys), []).append(row)
    result = []
    for key, matched in grouped.items():
        row = dict(zip(keys, key)); row['replicates'] = len(matched)
        for metric in ('ap', 'alarm_fraction', 'clean_fpr', 'newly_alarming_fraction'):
            values = [r[metric] for r in matched if r[metric] is not None]
            row[metric+'_mean'] = float(np.mean(values)) if values else None
            row[metric+'_sd'] = float(np.std(values, ddof=1)) if len(values) > 1 else None
        result.append(row)
    return result
