"""Restore only hash-pinned saved outputs; no remote computation or credentials copied.

Example: python restore_inputs.py --ssh dm --remote-root /hpc2hdd/home/aiaa3111_l02_011/dm
Alternatively use --archive results/operating_envelope/inputs.tar for offline restore.
"""
import argparse
import hashlib
import json
import shlex
import subprocess
import tarfile
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent


def restore(archive_path, destination):
    expected = json.loads((HERE/'INPUTS.json').read_text())
    with tarfile.open(archive_path) as archive:
        if sorted(archive.getnames()) != sorted(expected):
            raise ValueError('Archive must contain exactly the 29 pinned regular files')
        # Validate all data before writing; never trust member paths or link types.
        blobs = {}
        for member in archive.getmembers():
            if not member.isfile():
                raise ValueError(f'Not a regular file: {member.name}')
            blob = archive.extractfile(member).read()
            if hashlib.sha256(blob).hexdigest() != expected[member.name]:
                raise ValueError(f'Checksum mismatch: {member.name}')
            target = destination/member.name
            if not target.resolve().is_relative_to(destination.resolve()):
                raise ValueError('Unsafe destination path')
            if target.exists() and hashlib.sha256(target.read_bytes()).hexdigest() != expected[member.name]:
                raise FileExistsError(f'Refuse to replace different data: {target}')
            blobs[target] = blob
        for target, blob in blobs.items():
            if not target.exists():
                target.parent.mkdir(parents=True, exist_ok=True)
                # Exclusive creation avoids silently replacing a concurrent file.
                with target.open('xb') as handle:
                    handle.write(blob)
    print(f'Verified/restored {len(expected)} files under {destination}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    sources = parser.add_mutually_exclusive_group(required=True)
    sources.add_argument('--archive', type=Path)
    sources.add_argument('--ssh', help='Your authorized SSH host alias')
    parser.add_argument('--remote-root', help='Absolute project path on that host')
    parser.add_argument('--dest', type=Path, default=HERE.parents[1])
    args = parser.parse_args()
    if args.archive:
        restore(args.archive, args.dest.resolve())
    else:
        if not args.remote_root or not args.remote_root.startswith('/') or args.ssh.startswith('-'):
            parser.error('--ssh requires a host alias and absolute --remote-root')
        names = '\n'.join(json.loads((HERE/'INPUTS.json').read_text()))+'\n'
        command = shlex.join(['tar', '-C', args.remote_root, '-cf', '-', '-T', '-'])
        with tempfile.TemporaryDirectory(prefix='dm-envelope-') as temporary:
            archive_path = Path(temporary)/'inputs.tar'
            with archive_path.open('wb') as handle:
                subprocess.run(['ssh', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=10', args.ssh, command],
                               input=names.encode(), stdout=handle, check=True, timeout=180)
            restore(archive_path, args.dest.resolve())
