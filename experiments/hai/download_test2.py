"""Fetch the two frozen confirmation files, preserving the pilot data manifest."""
import base64
import hashlib
import json
from pathlib import Path
import urllib.request

ROOT=Path(__file__).resolve().parents[2]
PROTOCOL=Path(__file__).with_name('TEST2_FREEZE.md')
assert PROTOCOL.is_file(), 'Confirmation protocol must be saved before access'
COMMIT='2a814cebc9a66b06c9e5cd545e2d72e65d383737'
OUT=ROOT/'dataset/hai-23.05'
OUT.mkdir(parents=True,exist_ok=True)
records=[]
for name in ('hai-test2.csv','label-test2.csv'):
    pointer_url=f'https://raw.githubusercontent.com/icsdataset/hai/{COMMIT}/hai-23.05/{name}'
    # The raw hostname is not always resolvable on HPC/local networks. The official
    # contents API returns the same pinned LFS pointer, without third-party mirrors.
    api=f'https://api.github.com/repos/icsdataset/hai/contents/hai-23.05/{name}?ref={COMMIT}'
    request=urllib.request.Request(api,headers={'User-Agent':'CATCH-reproduction'})
    response=json.loads(urllib.request.urlopen(request,timeout=60).read())
    assert response['encoding']=='base64'
    pointer=base64.b64decode(response['content']).decode()
    assert pointer.startswith('version https://git-lfs.github.com/spec/v1\n')
    fields=dict(line.split(' ',1) for line in pointer.strip().splitlines())
    digest=fields['oid'].split(':')[1];size=int(fields['size'])
    url=f'https://media.githubusercontent.com/media/icsdataset/hai/{COMMIT}/hai-23.05/{name}'
    dest=OUT/name
    if not dest.exists():
        temporary=dest.with_suffix(dest.suffix+'.partial')
        with urllib.request.urlopen(url,timeout=120) as response, temporary.open('xb') as stream:
            while chunk:=response.read(1024*1024):stream.write(chunk)
        assert temporary.stat().st_size==size
        with temporary.open('rb') as stream:assert hashlib.file_digest(stream,'sha256').hexdigest()==digest
        temporary.rename(dest)
    with dest.open('rb') as stream:assert hashlib.file_digest(stream,'sha256').hexdigest()==digest
    assert dest.stat().st_size==size
    records.append({'file':name,'sha256':digest,'bytes':size,'url':url})
    print(records[-1],flush=True)
record={'commit':COMMIT,'files':records,'frozen_protocol_sha256':hashlib.sha256(PROTOCOL.read_bytes()).hexdigest()}
with (OUT/'test2_download_manifest.json').open('x') as stream:json.dump(record,stream,indent=2)
