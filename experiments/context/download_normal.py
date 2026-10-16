"""Acquire only paired normal records for the proposal's context feasibility audit."""
import base64
import hashlib
import json
from pathlib import Path
import urllib.request
import urllib.error

ROOT = Path(__file__).resolve().parents[2]
COMMIT = '2a814cebc9a66b06c9e5cd545e2d72e65d383737'
FILES = ['haiend-23.05/end-train1.csv', 'hai-23.05/hai-train2.csv',
         'haiend-23.05/end-train2.csv']


def main(files=FILES, manifest_name='context_normal_download.json'):
    records = []
    for relative in files:
        api = f'https://api.github.com/repos/icsdataset/hai/contents/{relative}?ref={COMMIT}'
        request = urllib.request.Request(api, headers={'User-Agent': 'CATCH-context-audit'})
        for attempt in range(3):
            try:
                with urllib.request.urlopen(request, timeout=20) as response:
                    metadata = json.load(response)
                break
            except urllib.error.URLError:
                if attempt == 2:
                    raise
                print(f'Retrying official pointer for {relative}', flush=True)
        pointer = base64.b64decode(metadata['content']).decode()
        assert pointer.startswith('version https://git-lfs.github.com/spec/v1\n')
        fields = dict(line.split(' ', 1) for line in pointer.strip().splitlines())
        digest = fields['oid'].split(':')[1]
        size = int(fields['size'])
        url = f'https://media.githubusercontent.com/media/icsdataset/hai/{COMMIT}/{relative}'
        dest = ROOT / 'dataset' / relative
        dest.parent.mkdir(parents=True, exist_ok=True)
        print(f'Downloading {relative}: {size} bytes', flush=True)
        if not dest.exists():
            temporary = dest.with_suffix('.csv.partial')
            with urllib.request.urlopen(url, timeout=120) as response, temporary.open('xb') as stream:
                while chunk := response.read(1024 * 1024):
                    stream.write(chunk)
            assert temporary.stat().st_size == size
            with temporary.open('rb') as stream:
                assert hashlib.file_digest(stream, 'sha256').hexdigest() == digest
            temporary.rename(dest)
        assert dest.stat().st_size == size
        with dest.open('rb') as stream:
            assert hashlib.file_digest(stream, 'sha256').hexdigest() == digest
        records.append({'file': relative, 'sha256': digest, 'bytes': size, 'url': url})
        print(f'Verified {relative}', flush=True)
    manifest = ROOT / 'dataset' / manifest_name
    with manifest.open('x') as stream:
        json.dump({'commit': COMMIT, 'files': records, 'attack_files_accessed': False}, stream, indent=2)


if __name__ == '__main__':
    main()
