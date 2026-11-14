"""Report point metrics, event coverage and report-time retrieval on the course HPC."""
from collections import defaultdict
import statistics

import numpy as np
from sklearn.metrics import average_precision_score

from base import CELLS, LABEL, NORMAL, OUT, ROOT, SEEDS, WIDTH, checked, read, receipt, rows, save, sha, table

BASE = OUT/"industrial-v1"


def evaluate():
    machine = receipt()
    pred = BASE/"predictions"
    assert read(pred/"status.json")["status"] == "COMPLETED"
    manifest = rows(pred/"prediction_manifest.csv")
    assert len(manifest) == 24
    assert {(int(r["seed"]), r["cell"], int(r["record"])) for r in manifest} == {
        (s,c,n) for s in SEEDS for c in CELLS for n in (1,2)}
    for item in manifest:
        assert sha(pred/item["path"]) == item["sha256"]
    out = BASE/"evaluation"
    out.mkdir(exist_ok=False)
    evidence = ROOT/"experiments/reproduce/attack_assets/event_eligibility.csv"
    checked(evidence, read(ROOT/"experiments/operating_envelope/FREEZE.json")["source_sha256"])
    annotations = rows(evidence)
    column_names = read(NORMAL/"columns.json")["targets"]
    truth = {}
    for r in (1,2):
        path = LABEL/f"test{r}_labels.npy"
        checked(path, read(ROOT/"experiments/operating_envelope/INPUTS.json"))
        raw = np.load(path).reshape(-1)
        assert set(np.unique(raw)) == {0,1}
        truth[r] = raw.astype(bool)
        expected = np.zeros(len(raw),dtype=bool)
        subset = [event for event in annotations if int(event["record"]) == r]
        assert len(subset) == {1:14,2:38}[r]
        for event in subset:
            a,b = int(event["start_index"]),int(event["end_exclusive"])
            assert 8 <= a < b <= len(expected) and not expected[a:b].any()
            expected[a:b] = True
        assert np.array_equal(expected, truth[r])
    metrics, events, retrieval, normal = [], [], [], []
    for item in manifest:
        seed, cell, r = int(item["seed"]),item["cell"],int(item["record"])
        errors = np.load(pred/item["path"])
        energies = np.square(errors.astype(np.float64))
        score = energies.mean(1)
        assert len(score) == len(truth[r]) and np.isfinite(score).all()
        threshold = float(item["threshold"])
        alarms = score > threshold
        rowset = []
        for event in annotations:
            if int(event["record"]) != r:
                continue
            a, b = int(event["start_index"]), int(event["end_exclusive"])
            hits = np.flatnonzero(alarms[a:b])
            t = int(a+hits[0]) if len(hits) else None
            q = ((t//WIDTH+1)*WIDTH-1) if t is not None else None
            eligible = event["direct_eligible"] == "True"
            named = set(filter(None, event["direct_scored_targets"].split(";")))
            assert eligible == bool(named) and named <= set(column_names)
            ranking = []
            if q is not None:
                assert t <= q < len(score)
                ranking = [column_names[j] for j in np.argsort(-energies[q-63:q+1].mean(0),kind="stable")]
            timely = q is not None and q < b
            row = dict(seed=seed,cell=cell,record=r,attack_id=event["attack_id"],start=a,end_exclusive=b,
                       direct_targets=event["direct_scored_targets"],eligible=int(eligible),detected=int(bool(len(hits))),
                       first_positive=t,report_index=q,timely=int(timely),coverage=float(alarms[a:b].mean()),
                       ranked_at_report=";".join(ranking))
            for k in (1,3,5):
                hit = int(bool(named.intersection(ranking[:k])))
                row[f"report_top{k}"] = hit if eligible else None
                row[f"timely_top{k}"] = hit*int(timely) if eligible else None
            rowset.append(row)
        events.extend(rowset)
        y, flagged = truth[r][8:], alarms[8:]
        negative = ~y
        false_alarm = flagged & negative
        episodes = int(np.diff(np.r_[False,false_alarm].astype(int)).clip(0).sum())
        subset = [p for p in rowset if p["eligible"]]
        assert len(subset) == {1:4,2:9}[r]
        retrieval.append(dict(seed=seed,cell=cell,record=r,eligible=len(subset),
            **{k:sum(x[k] for x in subset) for k in ("report_top1","report_top3","report_top5",
                                                      "timely_top1","timely_top3","timely_top5")}))
        metrics.append(dict(seed=seed,cell=cell,record=r,points=len(y),positive_points=int(y.sum()),
            ap=float(average_precision_score(y,score[8:])),threshold=threshold,
            normal_fpr=float(flagged[negative].mean()),false_episodes=episodes,
            episodes_per_normal_hour=episodes/(negative.sum()/3600),events=len(rowset),
            detected=sum(row["detected"] for row in rowset),timely=sum(row["timely"] for row in rowset),
            macro_event_coverage=float(np.mean([row["coverage"] for row in rowset]))))
        if r == 1:
            for entry in rows(BASE/"fits"/str(seed)/cell/"normal.csv"):
                normal.append(dict(seed=seed,cell=cell,**entry))
    contrasts = []
    for s in SEEDS:
        for r in (1,2):
            cfg = {row["cell"]:row for row in metrics if row["record"] == r and row["seed"] == s}
            for metric in ("ap","normal_fpr","episodes_per_normal_hour","macro_event_coverage","detected","timely"):
                dv = cfg["visible-real"][metric]-cfg["visible-copy"][metric]
                dh = cfg["hidden-real"][metric]-cfg["hidden-copy"][metric]
                contrasts.append(dict(seed=s,record=r,metric=metric,D_visible=dv,D_hidden=dh,I_access=dh-dv))
    summary = []
    for rec in (1,2):
        for metric in sorted({x["metric"] for x in contrasts}):
            selected = [x for x in contrasts if x["metric"]==metric and x["record"]==rec]
            for effect in ("D_visible","D_hidden","I_access"):
                values = [x[effect] for x in selected]
                summary.append(dict(record=rec,metric=metric,effect=effect,n=len(values),
                    mean=statistics.mean(values),sample_sd=statistics.stdev(values),minimum=min(values),
                    maximum=max(values),positive=sum(v>0 for v in values),negative=sum(v<0 for v in values)))
    for name,data in (("cells",metrics),("events",events),("retrieval",retrieval),("normal",normal),
                      ("contrasts",contrasts),("summary",summary)):
        table(out/f"{name}.csv",data)
    save(out/"receipt.json", dict(**machine,candidates=12,events_per_cell=52,eligible_per_cell=13,
        prediction_manifest_sha256=sha(pred/"prediction_manifest.csv"), evaluation_after_all_predictions=True,
        sha256={p.name:sha(p) for p in sorted(out.glob("*.csv"))}))


if __name__ == "__main__":
    evaluate()
