"""Read completed metric tables, compute predeclared paired comparisons and retain every row."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
from statistics import mean, stdev
from collections import defaultdict

SEEDS = (2021,3021,4021)
RECORDS = ("test1","test2")
BASE = Path(__file__).resolve().parents[1]/"redesign20261118"/"evidence"/"inference"/"all"/"complete"
def read_csv(p):
    with p.open() as f: return list(csv.DictReader(f))
def write_csv(p,rows):
    with p.open("x",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
def sha(p):
    with p.open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()
def authenticated(folder,name):
    p=folder/(name+".csv")
    expected=json.loads((folder/"evaluation_receipt.json").read_text())["table_sha256"][name]
    assert sha(p)==expected
    return read_csv(p)
def contrasts():
    for view in ("B","controller"):
        yield "RevIN off minus on/"+view,[(1,f"revin_off-{view}-frequency"),(-1,f"main-{view}-frequency")]
        yield "CD minus learned/"+view,[(1,f"cd-{view}-frequency"),(-1,f"main-{view}-frequency")]
    yield "CI minus learned/B",[(1,"ci-B-frequency"),(-1,"main-B-frequency")]
    yield "CD minus CI/B",[(1,"cd-B-frequency"),(-1,"ci-B-frequency")]
    yield "CD controller minus B",[(1,"cd-controller-frequency"),(-1,"cd-B-frequency")]
    yield "released controller minus copy",[(1,"released-controller-frequency"),(-1,"released-copy-frequency")]
    yield "study controller minus copy",[(1,"main-controller-frequency"),(-1,"main-copy-frequency")]
    yield "released minus study controller increment",[(1,"released-controller-frequency"),(-1,"released-copy-frequency"),(-1,"main-controller-frequency"),(1,"main-copy-frequency")]
    for mask in ("frequency","shared"):
        for ref in ("main-B","wide-widecopy","main-controller"):
            yield f"wide minus {ref}/{mask}",[(1,f"wide-wide-{mask}"),(-1,f"{ref}-{mask}")]
        yield "donor minus synchronous/"+mask,[(1,f"donor-donor-{mask}"),(-1,f"main-controller-{mask}")]
def summarize(package,out):
    native=json.loads((package/"complete.json").read_text())
    assert native["status"]=="COMPLETED" and native["formal_fits"]==39
    out.mkdir(parents=True,exist_ok=False)
    catalog={r["attack_id"]:r["manual_targets"].split(";") for r in read_csv(Path(__file__).resolve().parents[1]/"context/attack_catalog.csv")}
    def stratum(names):
        # Exact scenario metadata, kept independent of the score or outcome.
        if any(n.startswith(("P2_", "P3_")) for n in names):
            return "mixed_process"
        if any(n.startswith(("P1_FCV","P1_LCV","P1_PCV","P1_PP")) for n in names):
            return "P1_valve_or_pump_named"
        if any(n.startswith("P1_B") for n in names):
            return "P1_legacy_controller_tag_named"
        return "other_named_controller_or_internal"
    paired=[];summary=[];drift=[];events=[]
    for choice in ("best","terminal"):
        folder=package/f"evaluation-{choice}";base=BASE/f"evaluation-{choice}"
        assert native["evaluation"][choice]==sha(folder/"evaluation_receipt.json")
        new=authenticated(folder,"point_metrics");assert len(new)==39*4
        rows=new+authenticated(base,"point_metrics")
        by_key={(r["id"],r["record"]):r for r in rows}
        for contrast,terms in contrasts():
            values=defaultdict(list)
            for seed in SEEDS:
                pair={rec:sum(sign*float(by_key[(f"{key}-{seed}",rec)]["ap"]) for sign,key in terms) for rec in RECORDS}
                pair["equal_test_records"]=mean(pair.values())
                for rec,v in pair.items():
                    paired.append(dict(choice=choice,contrast=contrast,seed=seed,record=rec,ap_delta=v))
                    values[rec].append(v)
            for rec,v in values.items():
                summary.append(dict(choice=choice,contrast=contrast,record=rec,mean_delta=mean(v),sample_sd=stdev(v),positive=sum(x>0 for x in v),zero=v.count(0.),negative=sum(x<0 for x in v)))
        # RevIN drift and label-derived strata are reported at their named measurement/actuator scope.
        for r in rows:
            if r["family"] in ("main","revin_off") and r["mask"]=="frequency" and r["input"] in ("B","controller") and r["record"] in ("train3","train4"):
                drift.append(dict(choice=choice,**r))
        for src in (folder,base):
            for r in authenticated(src,"offline_events"):
                if r["family"] in ("main","revin_off") and r["mask"]=="frequency" and r["input"] in ("B","controller"):
                    events.append(dict(choice=choice,metadata_stratum=stratum(catalog[r["attack_id"]]),**r))
    groups=defaultdict(list)
    for row in events:
        groups[(row["choice"],row["id"],row["metadata_stratum"])].append(row)
    strata=[dict(choice=k[0],id=k[1],metadata_stratum=k[2],events=len(v),detected=sum(r["detected"]=="True" for r in v),timely=sum(r["timely"]=="True" for r in v),mean_point_coverage=mean(float(r["event_coverage"]) for r in v)) for k,v in groups.items()]
    for n,rows in (("revin_event_strata",strata),("paired_ap",paired),("paired_summary",summary),("revin_normal_shift",drift),("revin_event_detail",events)):
        write_csv(out/(n+".csv"),rows)
    assert len(events)==2*2*2*3*52
    save={p.name:sha(p) for p in out.iterdir()}
    (out/"receipt.json").write_text(json.dumps(dict(status="COMPLETED",source=sha(Path(__file__)),inputs=native["evaluation"],outputs=save),indent=2)+"\n")
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("package",type=Path);p.add_argument("out",type=Path)
    a=p.parse_args();summarize(a.package,a.out)
