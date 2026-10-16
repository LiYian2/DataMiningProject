"""Small shared data/scoring contract for the normal-only observability study."""
import hashlib
import json
from pathlib import Path
import pickle

import numpy as np
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
WIDTH, HISTORY, HORIZONS = 2048, 132, (1, 32, 128)
SHAPES = {'step8': 8, 'step128': 128, 'step512': 512,
          'ramp512': 512, 'sine128': 128}
COMPOSITES = {'pca-qt': ('pca-q', 'pca-t2'),
              'temporal-multi': ('ar1', 'ar128'),
              'q-ar128': ('pca-q', 'ar128'),
              'evidence-max': ('pca-q', 'pca-t2', 'ar1', 'ar128')}


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')


def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def dataset(name):
    if name == 'hai':
        source = ROOT / 'results/relations/normal-data-2021'
        arrays = {r: np.ascontiguousarray(np.load(source / f'train{r}_real.npy',
                                                mmap_mode='r')[:, :15]) for r in (1, 2, 3)}
        with (source / 'scaler.pkl').open('rb') as f:
            scaler = pickle.load(f)
        columns = json.loads((source / 'columns.json').read_text())['targets']
        fit = [(1, 0, 196608), (2, 0, 196608)]
        periods = {f'{role}{r}': (r, a, b) for role, a, b in
                   [('validation', 198656, 231424), ('calibration', 233472, 266240)]
                   for r in (1, 2)}
        periods['development'] = (3, HISTORY, 124928)
        development = (3, 0, 124928)
        sources = {str(source.relative_to(ROOT) / 'manifest.json'): sha(source / 'manifest.json'),
                   str(source.relative_to(ROOT) / 'scaler.pkl'): sha(source / 'scaler.pkl')}
    elif name == 'swat':
        source = ROOT / '.cache/swat'
        raw = np.load(source / 'features.npy', mmap_mode='r')
        # Explicit normal prefix only: neither labels nor attack features accessed.
        scaler = StandardScaler().fit(raw[:262144])
        arrays = {1: np.ascontiguousarray(scaler.transform(raw[:493568]), dtype=np.float32)}
        columns = json.loads((source / 'manifest.json').read_text())['columns']
        fit = [(1, 0, 262144)]
        periods = {'validation1': (1, 264192, 313344),
                   'calibration1': (1, 315392, 364544),
                   'development': (1, 366592, 493568)}
        development = periods['development']
        sources = {str(source.relative_to(ROOT) / 'manifest.json'): sha(source / 'manifest.json')}
    else:
        raise ValueError(name)
    assert all(np.isfinite(x).all() for x in arrays.values())
    return dict(name=name, arrays=arrays, columns=columns, fit=fit, periods=periods,
                development=development, scaler=scaler, sources=sources)


def lagged(x, indices, horizon):
    return np.stack([x[indices - horizon - k] for k in range(4, -1, -1)], axis=-1)


def predict_ar(x, a, b, model):
    result = []
    for start in range(a, b, 8192):
        design = lagged(x, np.arange(start, min(start + 8192, b)), model['horizon'])
        result.append(np.einsum('ndk,dk->nd', design, model['coefficient']) + model['intercept'])
    return np.concatenate(result)


def primitives(x, a, b, models):
    target = np.ascontiguousarray(x[a:b], dtype=np.float32)
    pca = models['pca']
    residual = np.ascontiguousarray(target - pca.inverse_transform(pca.transform(target)), dtype=np.float32)
    energy = {'pca-q': np.square(residual.astype(np.float64))}
    z = (target.astype(np.float64) - pca.mean_) @ pca.components_.T.astype(np.float64)
    white = z / np.sqrt(pca.explained_variance_.astype(np.float64))
    back = white @ pca.components_.astype(np.float64)
    energy['pca-t2'] = np.square(back)
    assert np.allclose(energy['pca-t2'].sum(1), np.square(white).sum(1), rtol=2e-6, atol=1e-10)
    for h in HORIZONS:
        error = target - predict_ar(x, a, b, models[f'ar{h}'])
        energy[f'ar{h}'] = np.square(error)
    energy['persistence'] = np.square(target.astype(np.float64) - x[a-1:b-1])
    error = target.astype(np.float64) - (target.astype(np.float64) @ models['loo']['coefficient']
                                        + models['loo']['intercept'])
    energy['loo'] = np.square(error)
    scores = {k: e.mean(1) for k, e in energy.items()}
    scores['iforest'] = -models['if'].score_samples(target)
    assert all(np.isfinite(s).all() for s in scores.values())
    return scores, energy, residual


def combine(scores, energy, references):
    scores, energy = dict(scores), dict(energy)
    for name, members in COMPOSITES.items():
        scaled = np.stack([scores[m] / references[m] for m in members])
        winner = scaled.argmax(0)
        scores[name] = scaled.max(0)
        energy[name] = np.stack([energy[m] / references[m] for m in members])[winner, np.arange(len(winner))]
        assert np.allclose(scores[name], energy[name].mean(1), rtol=1e-13, atol=1e-13)
    return scores, energy


def directions(pca, fit, columns):
    eligible = np.flatnonzero(np.var(fit.astype(np.float64), axis=0) > 1e-12)
    entries = [(f'coordinate-{int(j)}', np.eye(fit.shape[1])[j], int(j), columns[j]) for j in eligible]
    # Float64 orthogonalization is used only to construct diagnostic inputs;
    # the historical float32 PCA model/scoring is never replaced.
    basis, _ = np.linalg.qr(pca.components_.astype(np.float64).T)
    residual = np.eye(fit.shape[1]) - basis @ basis.T
    j = int(eligible[np.argmax(np.square(residual[:, eligible]).sum(0))])
    v = residual[:, j] / np.linalg.norm(residual[:, j])
    assert np.max(np.abs(basis.T @ v)) < 1e-10
    pc = pca.components_[0].astype(np.float64)
    pc /= np.linalg.norm(pc)
    entries.extend([('retained-pc1', pc, None, 'coordinated'),
                    ('discarded-projection', v, None, 'coordinated')])
    return entries


def shape(name):
    n = SHAPES[name]
    if name.startswith('step'):
        v = np.ones(n)
    elif name.startswith('ramp'):
        v = np.linspace(0, 1, n)
    elif name.startswith('sine'):
        v = np.sin(2 * np.pi * np.arange(n) / 32)
    else:
        raise ValueError(name)
    return v / np.sqrt(np.mean(v**2))


def specifications(data, entries):
    record, begin, end = data['development']
    first = 1 if begin == 0 else 0
    windows = np.linspace(first, (end-begin)//WIDTH - 1, 4, dtype=int)
    rows = []
    for w in windows:
        for name, _, channel, target in entries:
            for pattern, duration in SHAPES.items():
                for sign in (-1, 1):
                    rows.append(dict(case_id=len(rows), record=record, window=int(w),
                                     absolute_start=int(begin+w*WIDTH), direction=name,
                                     channel=channel, target=target, pattern=pattern,
                                     duration=duration, sign=sign))
    return rows


def changed_window(data, spec, vectors):
    start, r = spec['absolute_start'], spec['record']
    clean = np.ascontiguousarray(data['arrays'][r][start-HISTORY:start+WIDTH], dtype=np.float32)
    assert len(clean) == WIDTH+HISTORY
    a = HISTORY + (WIDTH-spec['duration'])//2
    b = a+spec['duration']
    changed = clean.copy()
    changed[a:b] += (spec['sign'] * 3 * shape(spec['pattern'])[:, None] * vectors[spec['direction']]).astype(np.float32)
    return clean, changed, a, b


def linear_response(delta, a, b, models):
    """Exact-real-arithmetic linear response; excludes intercepts/mean cancellation.

    PCA's actual float32 residual can differ by arithmetic rounding; historical
    inference replay is checked independently without relaxing its equality.
    """
    d = delta[a:b]
    comp = models['pca'].components_.astype(np.float64)
    responses = {'pca-q': d-(d@comp.T)@comp,
                 'pca-t2': ((d@comp.T)/np.sqrt(models['pca'].explained_variance_))@comp,
                 'persistence': d-delta[a-1:b-1],
                 'loo': d-d@models['loo']['coefficient']}
    for h in HORIZONS:
        centered_model = dict(models[f'ar{h}'], intercept=np.zeros(d.shape[1]))
        responses[f'ar{h}'] = d-predict_ar(delta, a, b, centered_model)
    return responses


def case_metrics(scores, energy, baseline, limits, spec, duration):
    rows = []
    for name, values in scores.items():
        alarm = values[:duration] > limits[name]
        old = baseline[name][:duration] > limits[name]
        new = alarm & ~old
        tail = (values[duration:] > limits[name]) & ~(baseline[name][duration:] > limits[name])
        ch = spec['channel']
        rank = np.argsort(-energy[name][:duration].mean(0), kind='stable') if name in energy else []
        localizable = ch is not None and name in energy
        rows.append(dict(spec, model=name, coverage=float(alarm.mean()),
                         preexisting_coverage=float(old.mean()), new_coverage=float(new.mean()),
                         onset5_new_coverage=float(new[:5].mean()),
                         interior132_new_coverage=float(new[HISTORY:].mean()) if duration > HISTORY else None,
                         post132_new_coverage=float(tail.mean()) if len(tail) else None,
                         hit=bool(alarm.any()), target_hit1=bool(rank[0] == ch) if localizable else None,
                         target_hit3=bool(ch in rank[:3]) if localizable else None,
                         joint_hit1=bool(alarm.any() and rank[0] == ch) if localizable else None))
    return rows


def preflight():
    x = np.arange(300*3).reshape(300, 3).astype(float)
    for h in HORIZONS:
        actual = lagged(x, np.array([200]), h)[0]
        assert np.array_equal(actual, x[200-h-4:201-h].T)
        changed = x.copy(); changed[201-h:] += 10000
        assert np.array_equal(actual, lagged(changed, np.array([200]), h)[0])
    # Persistence has exactly one onset and one trailing response to a step.
    signal = np.zeros(500); signal[200:328] = 3
    assert np.array_equal(np.flatnonzero(np.diff(signal)), [199, 327])
    for name in SHAPES:
        assert abs(np.mean(shape(name)**2)-1) < 1e-12
    return {'causal_indexing': True, 'persistence_step_identity': True, 'equal_shape_rms': True}
