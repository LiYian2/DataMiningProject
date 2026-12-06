"""Capture Git provenance on the login node; verify source hashes on compute nodes."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[2]
SUFFIXES = {'.py', '.sh', '.json', '.toml', '.yaml', '.yml'}


def source_hashes():
    root = ROOT/'CATCH'
    return {str(p.relative_to(root)):hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(root.rglob('*')) if p.is_file() and p.suffix in SUFFIXES
            and '.git' not in p.parts and '__pycache__' not in p.parts}


def capture():
    root = ROOT/'CATCH'
    return {'commit':subprocess.check_output(['git','-C',str(root),'rev-parse','HEAD'],text=True).strip(),
            'patch':subprocess.check_output(['git','-C',str(root),'diff'],text=True),
            'source_sha256':source_hashes()}


def read_provenance():
    snapshot = os.environ.get('CATCH_PROVENANCE_FILE')
    if not snapshot:
        return capture()
    record = json.loads(Path(snapshot).read_text())
    current = source_hashes()
    if current != record['source_sha256']:
        raise RuntimeError('CATCH source differs from submission snapshot; capture provenance again before submitting.')
    return record


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('output',type=Path)
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True,exist_ok=True)
    with args.output.open('x') as stream:
        json.dump(capture(),stream,indent=2)
        stream.write('\n')
    print(args.output,flush=True)
