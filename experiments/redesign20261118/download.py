"""Acquire the pinned official HAI/HAIEnd inputs, verifying each LFS object."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import subprocess
import time
import urllib.request

COMMIT = "2a814cebc9a66b06c9e5cd545e2d72e65d383737"
RECORDS = ("train1", "train2", "train3", "train4", "test1", "test2")
FILES = [f"{folder}/{prefix}-{record}.csv"
         for folder, prefix in (("hai-23.05", "hai"), ("haiend-23.05", "end"))
         for record in RECORDS]
FILES += [f"hai-23.05/{prefix}{i}.{suffix}"
          for prefix, suffix in (("label-test", "csv"), ("summary_label", "txt"))
          for i in (1, 2)]


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def acquire(root, relative):
    url = f"https://raw.githubusercontent.com/icsdataset/hai/{COMMIT}/{relative}"
    for attempt in range(5):
        try:
            payload = urllib.request.urlopen(url, timeout=60).read()
            break
        except Exception:
            if attempt == 4:
                raise
            time.sleep(2 ** attempt)
    if payload.startswith(b"version https://git-lfs.github.com/spec/v1"):
        fields = dict(line.split(" ", 1) for line in payload.decode().strip().splitlines())
        expected, size = fields["oid"].split(":")[1], int(fields["size"])
        source = f"https://media.githubusercontent.com/media/icsdataset/hai/{COMMIT}/{relative}"
    else:
        expected, size, source = hashlib.sha256(payload).hexdigest(), len(payload), url
    target = root / relative
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        if target.stat().st_size != size or digest(target) != expected:
            raise ValueError(f"Existing input differs from pinned object: {target}")
    else:
        partial = target.with_suffix(target.suffix + ".partial")
        subprocess.run(["curl", "--fail", "--location", "--retry", "8",
                        "--retry-all-errors", "--connect-timeout", "30",
                        "--speed-limit", "1024", "--speed-time", "120",
                        "--continue-at", "-", "--output", str(partial), source], check=True)
        assert partial.stat().st_size == size, (relative, partial.stat().st_size, size)
        assert digest(partial) == expected, relative
        partial.rename(target)
    result = dict(file=relative, sha256=expected, bytes=size, url=source)
    print(json.dumps(result), flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        files = list(pool.map(lambda relative: acquire(args.out, relative), FILES))
    manifest = dict(commit=COMMIT, source="https://github.com/icsdataset/hai", files=files)
    (args.out / "redesign_download_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    main()
