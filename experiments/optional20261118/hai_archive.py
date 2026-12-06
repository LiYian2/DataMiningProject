"""Pack the HAI optional run's receipts and tables. Bulk weights and arrays remain remote."""
import argparse
import io
import json
import tarfile
from pathlib import Path
from .hai_run import OUT,R,STUDY,digest,read,job

def archive(dest):
    assert read(OUT/"complete.json")["formal_fits"]==39
    source={}
    def add(p,relative=None):
        rel=str(p.relative_to(OUT)) if relative is None else relative
        if rel in source or not p.is_file():raise ValueError(f"Duplicate or missing {p}")
        if p.suffix not in (".csv",".json",".log",".md"):raise ValueError(f"Unexpected bulk file {p}")
        source[rel]=p
    for p in sorted(OUT.glob("*.json")):add(p)
    for pattern in ("fits/*/receipt.json","fits/*/history.json","wide/*.json",
                    "evaluation-*/*.json","evaluation-*/*.csv","contrasts/*.csv","contrasts/*.json","pred/*/*/*.json"):
        for p in sorted(OUT.glob(pattern)):add(p)
    for stage in ("prepare","fit","freeze-models","normal","calibrate","attack","evaluate"):
        for i in (STUDY if stage in ("fit","normal","attack") else [None]):
            n=job(stage,i)
            for f in ("receipt.json","stdout.log","stderr.log"):
                p=R/"jobs"/n/f;add(p,str(p.relative_to(R)))
            p=R/"submissions"/(n+".json");add(p,str(p.relative_to(R)))
    manifest={rel:dict(path=str(p),bytes=p.stat().st_size,sha256=digest(p)) for rel,p in source.items()}
    with tarfile.open(dest,"x:gz") as t:
        for rel,p in source.items():t.add(p,arcname=rel,recursive=False)
        b=(json.dumps(manifest,indent=2)+"\n").encode()
        i=tarfile.TarInfo("MANIFEST.json");i.size=len(b);t.addfile(i,io.BytesIO(b))
    print(json.dumps(dict(files=len(manifest),bytes=sum(r["bytes"] for r in manifest.values()),archive_sha256=digest(Path(dest)))))
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("output",type=Path);archive(p.parse_args().output)
