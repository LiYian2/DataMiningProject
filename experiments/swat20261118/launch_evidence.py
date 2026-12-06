"""Package the immutable 15-fit launch manifests and submissions for archival."""
import hashlib
import io
import json
import sys
import tarfile
from pathlib import Path

from .training_queue import BINDINGS, OLD, SWAT


def main(path):
    files = {}
    for name in ("bridge-v2/plan.json", "bridge-v2/fit_commands.json", "bridge-gpu-smoke-v2.json",
                 "calibration-v1/freeze.json", "calibration-v1/commands.json"):
        files[name] = SWAT / name
    for name in ("swat-bridge-gpu-smoke-v2", "swat-calibration-freeze-v1", "swat-bridge-freeze-v2"):
        files[f"receipts/{name}.json"] = OLD / "jobs" / name / "receipt.json"
        if json.loads(files[f"receipts/{name}.json"].read_text())["status"] != "COMPLETED":
            raise ValueError(f"Preflight did not finish: {name}")
    for cell, device in BINDINGS.items():
        job = f"swat-{cell}-fit-v1" if cell.startswith("calibration-") else f"swat-bridge-{cell}-v2"
        native = OLD / "submissions" / f"{job}.json"
        data = json.loads(native.read_text())
        if data["name"] != job or str(data["gpu"]) != str(device) or cell not in data["command"]:
            raise ValueError(f"Unmatched fit submission for {cell}")
        files[f"submissions/{job}.json"] = native
    manifest = {}
    with tarfile.open(path, "x:gz") as archive:
        for rel, source in files.items():
            content = source.read_bytes()
            manifest[rel] = dict(source=str(source), bytes=len(content), sha256=hashlib.sha256(content).hexdigest())
            archive.add(source, arcname=rel, recursive=False)
        payload = (json.dumps(manifest, indent=2) + "\n").encode()
        entry = tarfile.TarInfo("MANIFEST.json")
        entry.size = len(payload)
        archive.addfile(entry, io.BytesIO(payload))
    print(json.dumps(dict(formal_fits=len(BINDINGS), files=len(manifest), sha256=hashlib.sha256(path.read_bytes()).hexdigest())))


if __name__ == "__main__":
    main(Path(sys.argv[1]))
