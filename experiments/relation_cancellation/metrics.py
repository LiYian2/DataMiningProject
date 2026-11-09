"""Window metrics, Wilson intervals and prespecified gates; no outcome tuning."""
import numpy as np
from sklearn.metrics import average_precision_score
from data import CONFIG


def wilson(count, total, z=1.959963984540054):
    proportion = count/total
    denominator = 1+z*z/total
    center = (proportion+z*z/(2*total))/denominator
    half = z*np.sqrt(proportion*(1-proportion)/total+z*z/(4*total*total))/denominator
    return float(center-half), float(center+half)


def evaluate(clean, candidate, threshold, anomalous):
    before, after = clean > threshold, candidate > threshold
    n = len(clean)
    lower, upper = wilson(int(after.sum()), n)
    return dict(examples=n, threshold=float(threshold), anomalous=anomalous,
                ap=float(average_precision_score(np.r_[np.zeros(n), np.ones(n)], np.r_[clean, candidate])) if anomalous else None,
                alarm_count=int(after.sum()), alarm_fraction=float(after.mean()),
                alarm_wilson95_lower=lower, alarm_wilson95_upper=upper,
                clean_false_positives=int(before.sum()), clean_fpr=float(before.mean()),
                newly_alarming_count=int((after & ~before).sum()),
                newly_alarming_fraction=float((after & ~before).mean()),
                paired_score_change=float(np.mean(candidate-clean)))


def summarize(rows):
    groups = {}
    for row in rows:
        groups.setdefault((row['condition'], row['method'], row['family']), []).append(row)
    result = []
    for (condition, method, family), matched in groups.items():
        row = dict(condition=condition, method=method, family=family, replicates=len(matched))
        for metric in ('ap', 'alarm_fraction', 'clean_fpr', 'newly_alarming_fraction'):
            values = [r[metric] for r in matched if r[metric] is not None]
            row[metric+'_mean'] = float(np.mean(values)) if values else None
            row[metric+'_sd'] = float(np.std(values, ddof=1)) if values else None
        result.append(row)
    return result


def gates_and_contrasts(rows, replicates):
    index = {(r['replicate'], r['condition'], r['method'], r['family']): r for r in rows}
    gates, contrasts = {}, []
    g = CONFIG['gates']
    for rep in replicates:
        for condition in CONFIG['conditions']:
            def get(method, family='relation_flip'):
                return index[(rep, condition, method, family)]
            prefix = f'{rep}/{condition}'
            for method in CONFIG['methods']:
                for family in ('clean', *CONFIG['benign_families']):
                    row = get(method, family)
                    gates[f'{prefix}/{method}/{family}/fpr'] = row['alarm_fraction'] <= g['normal_and_benign_fpr_max']
                    if family != 'clean':
                        gates[f'{prefix}/{method}/{family}/new_alarms'] = row['newly_alarming_fraction'] <= g['new_benign_alarms_max']
            for method in ('band_ridge', 'known_relation'):
                key = 'band' if method == 'band_ridge' else 'known'
                gates[f'{prefix}/{method}/ap'] = get(method)['ap'] >= g[key+'_ap_min']
                gates[f'{prefix}/{method}/recall'] = get(method)['alarm_fraction'] >= g[key+'_recall_min']
            gates[f'{prefix}/power/chance'] = g['power_ap_range'][0] <= get('channel_power')['ap'] <= g['power_ap_range'][1]
            if condition == 'opposing':
                gates[f'{prefix}/pooled/chance'] = g['pooled_opposing_ap_range'][0] <= get('pooled_ridge')['ap'] <= g['pooled_opposing_ap_range'][1]
                gates[f'{prefix}/band_minus_pooled/ap'] = get('band_ridge')['ap']-get('pooled_ridge')['ap'] >= g['opposing_ap_gap_min']
            else:
                gates[f'{prefix}/pooled/ap'] = get('pooled_ridge')['ap'] >= g['stationary_pooled_ap_min']
                gates[f'{prefix}/pooled/recall'] = get('pooled_ridge')['alarm_fraction'] >= g['stationary_pooled_recall_min']
        row = dict(replicate=rep)
        for metric in ('ap', 'alarm_fraction'):
            for condition in CONFIG['conditions']:
                row[f'{condition}_{metric}_gap'] = index[(rep, condition, 'band_ridge', 'relation_flip')][metric]-index[(rep, condition, 'pooled_ridge', 'relation_flip')][metric]
            row[f'{metric}_interaction'] = row[f'opposing_{metric}_gap']-row[f'stationary_{metric}_gap']
        contrasts.append(row)
    return dict(all_pass=bool(all(gates.values())), passed=int(sum(gates.values())), total=len(gates),
                conditions=gates, interpretation='Task validation only; no claim about CATCH or frequency-varying masks.'), contrasts
