"""Match manual event metadata to saved label runs; no candidate scores are read."""
import json
import os
from pathlib import Path
import traceback

import numpy as np
import pandas as pd

from audit_normal import write_json
from tracking_common import ROOT, sha

HERE = Path(__file__).parent
OUT = ROOT / 'results/context/attack-eligibility'


def main():
    OUT.mkdir(parents=True, exist_ok=False)
    for name in ['attack_eligibility.py', 'attack_catalog.csv', 'ATTACK_ELIGIBILITY_PROTOCOL.md']:
        (OUT / name).write_bytes((HERE / name).read_bytes())
    write_json(OUT / 'status.json', {'status': 'RUNNING', 'job_id': os.environ.get('SLURM_JOB_ID')})
    try:
        catalog = pd.read_csv(HERE / 'attack_catalog.csv', keep_default_na=False)
        assert len(catalog) == 52 and catalog.attack_id.is_unique
        targets = set(json.loads((HERE / 'pilot_config.json').read_text())['targets'])
        records = {1: ROOT / 'results/hai/expanded-2021', 2: ROOT / 'results/hai/test2-confirmation-v2-2021'}
        rows, source = [], {}
        for record, folder in records.items():
            meta = json.loads((folder / 'data_manifest.json').read_text())
            start = pd.Timestamp(meta['test_time' if record == 1 else 'time_range'][0])
            labels = np.load(folder / 'labels.npy')
            assert set(np.unique(labels)) == {0, 1}
            edges = np.diff(np.r_[0, labels, 0].astype(int))
            begins, ends = np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)
            subset = catalog[catalog.record == record]
            assert len(begins) == len(subset)
            matched = set()
            for number, (a, b) in enumerate(zip(begins, ends), 1):
                stamp = start+pd.Timedelta(seconds=int(a))
                match = subset[pd.to_datetime(subset.start_minute) == stamp.floor('min')]
                assert len(match) == 1, f'Ambiguous or unmatched run {record}/{number}'
                row = match.iloc[0]
                assert row.attack_id not in matched
                matched.add(row.attack_id)
                named = set(row.manual_targets.split(';'))
                scored = named & targets
                rows.append({'record': record, 'attack_id': row.attack_id, 'label_run_id': number,
                    'start_index': int(a), 'end_exclusive': int(b), 'feature_start_time': str(stamp),
                    'manual_start_minute': row.start_minute, 'label_duration_points': int(b-a),
                    'manual_duration_seconds': int(row.manual_duration_seconds),
                    'duration_difference': int(b-a-row.manual_duration_seconds),
                    'manual_targets': row.manual_targets, 'direct_scored_targets': ';'.join(sorted(scored)),
                    'unscored_named_targets': ';'.join(sorted(named-targets)),
                    'direct_eligible': bool(scored), 'all_named_targets_scored': named <= targets,
                    'notes': row.notes})
            source[str(record)] = {'labels_sha256': sha(folder / 'labels.npy'),
                                  'data_manifest_sha256': sha(folder / 'data_manifest.json')}
        table = pd.DataFrame(rows)
        table.to_csv(OUT / 'event_eligibility.csv', index=False)
        summary = {'events': len(table), 'direct_eligible': int(table.direct_eligible.sum()),
            'all_named_targets_scored': int(table.all_named_targets_scored.sum()),
            'by_record': table.groupby('record').direct_eligible.agg(['size','sum']).to_dict('index'),
            'duration_difference_counts': table.duration_difference.value_counts().to_dict(),
            'candidate_scores_read': False, 'label_source': source,
            'protocol_sha256': sha(HERE / 'ATTACK_ELIGIBILITY_PROTOCOL.md'),
            'catalog_sha256': sha(HERE / 'attack_catalog.csv'),
            'caveat': 'Exact named-target intersection only. Unresolved aliases and effects are not direct attack targets.'}
        write_json(OUT / 'summary.json', summary)
        write_json(OUT / 'status.json', {'status': 'COMPLETED', 'job_id': os.environ.get('SLURM_JOB_ID')})
        print(json.dumps(summary, indent=2), flush=True)
    except Exception:
        write_json(OUT / 'status.json', {'status': 'FAILED', 'traceback': traceback.format_exc()})
        raise


if __name__ == '__main__':
    main()
