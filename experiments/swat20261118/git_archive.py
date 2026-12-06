"""Verify that every local SWaT evidence file and advertised archive member is in Git."""
import argparse
import hashlib
import json
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
EVIDENCE = Path("experiments/swat20261118/evidence")
BULK = {".pt", ".pth", ".ckpt", ".npy", ".npz", ".pkl", ".pickle", ".safetensors"}


def manifest_rows(document):
    if isinstance(document, list):
        return document
    for key in ("originals", "files", "archived_files"):
        if isinstance(document.get(key), list):
            return document[key]
    if document and all(isinstance(v, dict) and "sha256" in v for v in document.values()):
        return [dict(path=k, **v) for k, v in document.items()]
    raise ValueError("Unrecognized archive manifest")


def check(revision):
    commit = subprocess.check_output(["git", "rev-parse", "--verify", revision + "^{commit}"],
                                     text=True, cwd=ROOT).strip()
    index = subprocess.check_output(["git", "ls-tree", "-rz", commit, "--", str(EVIDENCE)], cwd=ROOT)
    blobs = {}
    for record in index.split(b"\0"):
        if not record:
            continue
        header, filename = record.split(b"\t", 1)
        mode, kind, oid = header.decode().split()
        name = Path(filename.decode())
        if mode not in ("100644", "100755") or kind != "blob" or name.suffix.lower() in BULK:
            raise ValueError(f"Unexpected evidence member {name} ({mode} {kind})")
        blobs[name] = oid
    local = {p.relative_to(ROOT) for p in (ROOT / EVIDENCE).rglob("*") if p.is_file()}
    if not blobs or set(blobs) != local:
        raise ValueError(f"Git/checkout evidence inventory differs: {sorted(set(blobs) ^ local)[:15]}")

    sizes = {}
    digests = {}
    tree = hashlib.sha256()
    with subprocess.Popen(["git", "cat-file", "--batch"], cwd=ROOT,
                          stdin=subprocess.PIPE, stdout=subprocess.PIPE) as reader:
        for name, oid in sorted(blobs.items()):
            reader.stdin.write(oid.encode() + b"\n")
            reader.stdin.flush()
            object_id, kind, size = reader.stdout.readline().decode().split()
            if object_id != oid or kind != "blob":
                raise ValueError(f"Object type or identity changed for {name}")
            size = int(size)
            raw = reader.stdout.read(size)
            if len(raw) != size or reader.stdout.read(1) != b"\n" or raw != (ROOT / name).read_bytes():
                raise ValueError(f"Git object bytes differ from checkout: {name}")
            sizes[name] = size
            digests[name] = hashlib.sha256(raw).hexdigest()
            tree.update(str(name).encode() + b"\0" + digests[name].encode() + b"\n")
        reader.stdin.close()
        if reader.wait() != 0:
            raise RuntimeError("git cat-file failed")

    manifests = {}
    for name in sorted(blobs):
        if (name.name not in ("MANIFEST.json", "evidence_manifest.json", "archive_manifest.json")
                and not name.name.endswith("_ARCHIVE_MANIFEST.json")):
            continue
        rows = manifest_rows(json.loads((ROOT / name).read_bytes()))
        seen = set()
        for row in rows:
            rel = next(row[k] for k in ("archive_path", "relative", "path", "name") if k in row)
            rel = Path(rel)
            if rel.is_absolute() or ".." in rel.parts or rel in seen:
                raise ValueError(f"Invalid or duplicate archive member {rel} in {name}")
            member = name.parent / rel
            if digests.get(member) != row["sha256"] or sizes[member] != row["bytes"]:
                raise ValueError(f"Missing or changed archived member {member} in {name}")
            seen.add(rel)
        manifests[str(name.relative_to(EVIDENCE))] = len(rows)
    return dict(status="VERIFIED", revision=commit, archive=str(EVIDENCE), files=len(blobs),
                bytes=sum(sizes.values()), tree_sha256=tree.hexdigest(), checked_manifests=manifests,
                manifest_entries=sum(manifests.values()), all_checkout_evidence_present_in_git=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("revision", nargs="?", default="HEAD")
    print(json.dumps(check(parser.parse_args().revision), indent=2))
