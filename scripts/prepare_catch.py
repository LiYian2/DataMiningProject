#!/usr/bin/env python3
"""Apply the versioned compatibility patch and connect the downloaded dataset."""
from pathlib import Path
import subprocess
import zipfile

ROOT = Path(__file__).resolve().parents[1]
catch = ROOT / "CATCH"
for patch in sorted((ROOT / "patches").glob("*.patch")):
    if subprocess.run(["git", "-C", str(catch), "apply", "--check", str(patch)], capture_output=True).returncode == 0:
        subprocess.run(["git", "-C", str(catch), "apply", str(patch)], check=True)
    elif subprocess.run(["git", "-C", str(catch), "apply", "--reverse", "--check", str(patch)], capture_output=True).returncode != 0:
        raise RuntimeError(f"Compatibility patch does not apply: {patch.name}; inspect CATCH's local changes.")

archive = ROOT / "dataset" / "CATCH_dataset.zip"
with zipfile.ZipFile(archive) as z:
    for entry in z.infolist():
        relative = Path(entry.filename)
        if relative.parts[:1] != ("dataset",) or ".." in relative.parts:
            raise ValueError(f"Unexpected archive path: {entry.filename}")
        dest = ROOT / relative
        if entry.is_dir():
            dest.mkdir(parents=True, exist_ok=True)
        elif not dest.exists():
            z.extract(entry, ROOT)
        elif dest.stat().st_size != entry.file_size:
            raise RuntimeError(f"Existing dataset file has unexpected size: {dest}")

link = catch / "dataset"
if not link.exists() and not link.is_symlink():
    link.symlink_to("../dataset", target_is_directory=True)
if link.resolve() != (ROOT / "dataset").resolve():
    raise RuntimeError(f"CATCH/dataset points to an unexpected location: {link}")
print("CATCH compatibility patch and dataset link ready")
