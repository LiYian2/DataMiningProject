"""Fetch only pilot files from a pinned official revision; validate Git LFS hashes."""
import hashlib
import json
from pathlib import Path
import urllib.request

COMMIT = '2a814cebc9a66b06c9e5cd545e2d72e65d383737'
ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT/'dataset/hai-23.05'
OUT.mkdir(parents=True,exist_ok=True)
records = []
for name in ('hai-train1.csv','hai-test1.csv','label-test1.csv','summary_label1.txt'):
    raw = f'https://raw.githubusercontent.com/icsdataset/hai/{COMMIT}/hai-23.05/{name}'
    pointer = urllib.request.urlopen(raw,timeout=60).read().decode()
    fields = dict(line.split(' ',1) for line in pointer.strip().splitlines())
    digest = fields['oid'].split(':')[1]
    size = int(fields['size'])
    url = f'https://media.githubusercontent.com/media/icsdataset/hai/{COMMIT}/hai-23.05/{name}'
    dest = OUT/name
    if not dest.exists():
        temporary = dest.with_suffix(dest.suffix+'.partial')
        with urllib.request.urlopen(url,timeout=120) as response, temporary.open('wb') as stream:
            while chunk := response.read(1024*1024): stream.write(chunk)
        assert temporary.stat().st_size == size
        with temporary.open('rb') as stream: assert hashlib.file_digest(stream,'sha256').hexdigest() == digest
        temporary.rename(dest)
    with dest.open('rb') as stream: assert hashlib.file_digest(stream,'sha256').hexdigest() == digest
    records.append({'file':name,'sha256':digest,'bytes':size,'url':url})
    print(records[-1],flush=True)
(OUT/'download_manifest.json').write_text(json.dumps({'commit':COMMIT,'source':'https://github.com/icsdataset/hai','files':records},indent=2)+'\n')
