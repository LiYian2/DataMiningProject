"""Small-table descriptive summaries; three training seeds are not three datasets."""
import statistics

CELLS = ('frequency-real', 'frequency-copy', 'shared-real', 'shared-copy')


def interaction(values):
    assert set(values) == set(CELLS)
    fr, fc, sr, sc = [float(values[cell]) for cell in CELLS]
    return (fr - fc) - (sr - sc)


def describe(values):
    values = list(map(float, values))
    assert len(values) == 3, 'Do not report a three-seed summary from incomplete cells.'
    return {'n_seeds': 3, 'mean': statistics.mean(values), 'sample_sd': statistics.stdev(values),
            'minimum': min(values), 'maximum': max(values),
            'positive_seeds': sum(value > 0 for value in values),
            'zero_seeds': sum(value == 0 for value in values),
            'negative_seeds': sum(value < 0 for value in values)}


def aggregate(table, groups, fields):
    """Every group is complete, and all metrics retain their original direction."""
    import pandas as pd
    rows = []
    for key, group in table.groupby(groups, sort=True, dropna=False):
        key = key if isinstance(key, tuple) else (key,)
        assert len(group) == 3 and set(group.seed) == {2021, 3021, 4021}
        for field in fields:
            field_column = 'summarized_field' if 'metric' in groups else 'metric'
            rows.append({**dict(zip(groups, key)), field_column: field, **describe(group[field])})
    return pd.DataFrame(rows)
