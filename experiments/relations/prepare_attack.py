"""Verify and pair fixed HAIEnd attack views after normal-model freezing."""
import base64
import hashlib
import json
import os
from pathlib import Path
import pickle
import traceback
import urllib.request

import numpy as np
import pandas as pd

from common import ROOT, DATA, sha, write_json
from audit_normal import read_features

HERE = Path(__file__).parent
OUT = ROOT / 'results/relations/attack-data-2021'
COMMIT = '2a814cebc9a66b06c9e5cd545e2d72e65d383737'
POINTERS = {1: 'ef5ffd4f57a368baeb305eed29ed0b1bee300945',
            2: 'b527429b2ebf915827a27ab2ccf61c3e254608d5'}
N = {1: 53248, 2: 229376}
OLD = {1: ROOT / 'results/hai/expanded-2021', 2: ROOT / 'results/hai/test2-confirmation-v2-2021'}


def acquire(record):
    relative = f'haiend-23.05/end-test{record}.csv'
    api = f'https://api.github.com/repos/icsdataset/hai/git/blobs/{POINTERS[record]}'
    request = urllib.request.Request(api, headers={'User-Agent': 'CATCH-paired-context'})
    with urllib.request.urlopen(request, timeout=30) as response:
        metadata = json.load(response)
    pointer = base64.b64decode(metadata['content'])
    assert hashlib.sha1(b'blob '+str(len(pointer)).encode()+b'\0'+pointer).hexdigest() == POINTERS[record]
    fields = dict(line.split(' ', 1) for line in pointer.decode().strip().splitlines())
    assert fields['version'] == 'https://git-lfs.github.com/spec/v1'
    digest, size = fields['oid'].split(':')[1], int(fields['size'])
    destination = ROOT / 'dataset' / relative
    url = f'https://media.githubusercontent.com/media/icsdataset/hai/{COMMIT}/{relative}'
    if not destination.exists():
        temporary = destination.with_suffix('.csv.partial')
        with urllib.request.urlopen(url, timeout=120) as response, temporary.open('xb') as stream:
            while chunk := response.read(1024*1024):
                stream.write(chunk)
        assert temporary.stat().st_size == size and sha(temporary) == digest
        temporary.rename(destination)
    assert destination.stat().st_size == size and sha(destination) == digest
    return {'file': relative, 'sha256': digest, 'bytes': size, 'url': url,
            'pointer_git_sha1': POINTERS[record]}


def main():
    OUT.mkdir(parents=True, exist_ok=False)
    for name in ('prepare_attack.py', 'ATTACK_PROTOCOL.md'):
        (OUT / name).write_bytes((HERE / name).read_bytes())
    write_json(OUT / 'status.json', {'status': 'RUNNING', 'job_id': os.environ.get('SLURM_JOB_ID')})
    try:
        for name in ('catch-context-2021', 'gdn-2021', 'baselines-2021'):
            assert json.loads((ROOT / f'results/relations/{name}/status.json').read_text())['status'] == 'COMPLETED'
        with (DATA / 'scaler.pkl').open('rb') as stream:
            scaler = pickle.load(stream)
        columns = json.loads((DATA / 'columns.json').read_text())
        details = []
        for record in (1, 2):
            download = acquire(record)
            meta = json.loads((OLD[record] / 'data_manifest.json').read_text())
            path = ROOT / f'dataset/hai-23.05/hai-test{record}.csv'
            expected = next(x['sha256'] for x in meta['download']['files'] if x['file'] == path.name)
            assert sha(path) == expected
            hai = read_features(path, 86)
            end = read_features(ROOT / 'dataset' / download['file'], 225)
            prefix = hai.iloc[:N[record]]
            assert len(prefix) == N[record] and prefix.index.isin(end.index).all()
            paired = pd.concat([prefix[columns['base']], end.loc[prefix.index, columns['extra']]], axis=1)
            assert paired.index.equals(prefix.index) and list(paired.columns) == columns['all']
            values = np.ascontiguousarray(scaler.transform(paired), dtype=np.float32)
            assert np.isfinite(values).all()
            np.save(OUT / f'test{record}_real.npy', values)
            noise = np.random.default_rng(2021 + record*1000000).normal(size=(len(values), 21)).astype(np.float32)
            np.save(OUT / f'test{record}_noise.npy', noise)
            details.append({'record': record, 'evaluated_rows': len(prefix), 'hai_rows': len(hai), 'end_rows': len(end),
                            'hai_sha256': expected, 'end_download': download,
                            'prefix_start': str(prefix.index[0]), 'prefix_end': str(prefix.index[-1]),
                            'alignment': 'exact timestamp identity, all prefix rows preserved',
                            'hai_unmatched_in_entire_file': len(hai.index.difference(end.index)),
                            'end_unmatched_in_entire_file': len(end.index.difference(hai.index)),
                            'array_sha256': sha(OUT / f'test{record}_real.npy')})
            write_json(OUT / 'data_manifest.json', {'commit': COMMIT, 'records': details, 'labels_read': False,
                                                    'normal_scaler_sha256': sha(DATA / 'scaler.pkl')})
            print(details[-1], flush=True)
        write_json(OUT / 'status.json', {'status': 'COMPLETED', 'job_id': os.environ.get('SLURM_JOB_ID')})
    except Exception:
        write_json(OUT / 'status.json', {'status': 'FAILED', 'traceback': traceback.format_exc()})
        raise


if __name__ == '__main__':
    main()
