"""Independent metric arithmetic and comparison tables from completed HPC outputs."""
import argparse
from pathlib import Path
from statistics import mean, stdev

import numpy as np

from base import OUT, ROOT, SEEDS, CELLS, LABEL, NORMAL, WIDTH, read, rows, receipt, save, sha, table


def average_precision(y, scores):
    """Threshold-grouped AP; group tied scores before adding recall increments."""
    indices = np.argsort(-scores, kind="stable")
    sorted_scores = scores[indices]
    target = y[indices]
    ends = np.r_[np.flatnonzero(np.diff(sorted_scores)), len(y)-1]
    tp = np.cumsum(target, dtype=int)[ends]
    return float((np.diff(np.r_[0,tp]) * (tp/(ends+1))).sum()/tp[-1])


def near(a, b):
    np.testing.assert_allclose(float(a),float(b),rtol=1e-12,atol=1e-13)


def synthetic(path):
    assert read(path/"status.json")["status"] == "COMPLETED"
    pairs = []
    original = ROOT/"experiments/target_visibility/evidence/formal-v1"
    metrics = rows(path/"metrics.csv")
    training = rows(path/"training.csv")
    assert len(training)==18 and len(metrics)==648
    all_hashes = read(path/"manifest.json")["output_sha256"]
    for name,h in all_hashes.items():
        assert sha(path/name) == h, name
    for r in training:
        assert int(r["selected_epoch"]) == int(r["epochs"]) == 80 and int(r["updates"]) == 1280
        fit = path/f"fit-{r['replicate']}-{r['condition']}-{r['arm']}"
        curve = rows(fit/"history.csv")
        assert [int(x["updates"]) for x in curve] == list(range(16,1281,16))
        near(curve[-1]["validation_mse"],r["validation_mse"])
    baseline = rows(original/"visibility_contrasts.csv")
    for old in baseline:
        rep, condition = old["replicate"],old["condition"]
        matching = [r for r in training if r["replicate"]==rep and r["condition"]==condition]
        assert len(matching)==2
        for key in ("order_prefix_sha256","initial_state_sha256"):
            assert len({r[key] for r in matching})==1
        data = np.load(path/f"scores-{rep}-{condition}.npz")
        sub = [r for r in metrics if r["replicate"]==rep and r["condition"]==condition]
        for r in sub:
            method, form, family = r["method"],r["form"],r["family"]
            bg, event, cal = [data[f"{role}/{method}/{form}"] for role in ("clean",family,"calibration")]
            assert len(bg)==len(event)==len(cal)==2048
            limit = float(np.quantile(cal,.95))
            near(limit,r["threshold"])
            assert int((event>limit).sum())==int(r["alarm_count"])
            assert int((bg>limit).sum())==int(r["clean_false_positives"])
            if r["ap"]:
                y = np.r_[np.zeros(len(bg),int),np.ones(len(event),int)]
                near(average_precision(y,np.r_[bg,event]),r["ap"])
        result = dict(replicate=rep,condition=condition)
        for label in ("visible","hidden"):
            arm = label+"_fixed"
            cell = next(r for r in sub if r["method"]==arm and r["form"]=="joint" and r["family"]=="relation_flip")
            result[label+"_ap"] = float(cell["ap"])
            result[label+"_recall"] = float(cell["alarm_fraction"])
            result[label+"_mse"] = float(next(r for r in matching if r["arm"]==arm)["validation_mse"])
            result["plateau_"+label+"_ap"] = float(old[label+"_ap"])
        result["difference"] = result["hidden_ap"]-result["visible_ap"]
        result["plateau_difference"] = float(old["hidden_minus_visible_ap"])
        pairs.append(result)
    table(path/"budget_pairs.csv",pairs)
    agg = []
    for cond in ("positive","negative","mixed"):
        cells = [r for r in pairs if r["condition"]==cond]
        for key in cells[0]:
            if key in ("replicate","condition"):
                continue
            vals=[x[key] for x in cells]
            agg.append(dict(condition=cond,metric=key,mean=mean(vals),sample_sd=stdev(vals)))
    table(path/"budget_summary.csv",agg)
    gates=[x for x in metrics if x["method"] in ("visible_fixed","hidden_fixed") and x["form"]=="joint"
           and x["family"] in ("clean","pair_flip","nuisance_flip","common_phase90")]
    save(path/"budget_audit.json",dict(**receipt(),matched_pairs=len(pairs),checked_metric_rows=len(metrics),
        full_product_hashes=len(all_hashes),benign_normal_min_fpr=min(float(x["alarm_fraction"]) for x in gates),
        benign_normal_max_fpr=max(float(x["alarm_fraction"]) for x in gates),
        hidden_max_paired_new_benign_alarm=max(float(x["newly_alarming_fraction"]) for x in gates if x["method"]=="hidden_fixed"),
        target_checks=read(path/"test_entrance.json")["fits_completed"]))


def industrial():
    base = OUT/"industrial-v1"
    out = base/"evaluation"
    for name,digest in read(out/"receipt.json")["sha256"].items():
        assert sha(out/name)==digest
    raw = rows(base/"predictions/prediction_manifest.csv")
    recorded = rows(out/"cells.csv")
    ann = rows(ROOT/"experiments/reproduce/attack_assets/event_eligibility.csv")
    targets = read(NORMAL/"columns.json")["targets"]
    events = {(r["seed"],r["cell"],r["record"],r["attack_id"]):r for r in rows(out/"events.csv")}
    assert len(events)==624 and len(recorded)==24
    for item in raw:
        seed,cell,record = item["seed"],item["cell"],item["record"]
        data = np.load(base/"predictions"/item["path"]).astype(float)
        energy = data**2
        score = energy.sum(axis=1)/15.
        flag = score>float(item["threshold"])
        truth = np.load(LABEL/f"test{record}_labels.npy").reshape(-1).astype(bool)
        expected = next(r for r in recorded if (r["seed"],r["cell"],r["record"])==(seed,cell,record))
        near(average_precision(truth[8:],score[8:]),expected["ap"])
        neg = ~truth[8:]
        fa = flag[8:] & neg
        near(fa.sum()/neg.sum(),expected["normal_fpr"])
        assert int(fa[0])+int((fa[1:] & ~fa[:-1]).sum())==int(expected["false_episodes"])
        for info in (r for r in ann if r["record"]==record):
            a,b = int(info["start_index"]),int(info["end_exclusive"])
            obs = events[seed,cell,record,info["attack_id"]]
            near(flag[a:b].mean(),obs["coverage"])
            active = bool(np.any(flag[a:b]))
            assert active == bool(int(obs["detected"]))
            if not active:
                assert not obs["report_index"] and int(obs["timely"])==0
                continue
            t = a+int(np.argmax(flag[a:b]))
            q = t + (WIDTH-1-t%WIDTH)
            assert t==int(obs["first_positive"]) and q==int(obs["report_index"])
            assert int(q<b)==int(obs["timely"])
            order = sorted(range(15),key=lambda j:-energy[q-63:q+1,j].sum())
            assert [targets[j] for j in order]==obs["ranked_at_report"].split(";")
    contrasts = rows(out/"contrasts.csv")
    for s in SEEDS:
        for rec in (1,2):
            c = {r["cell"]:r for r in recorded if int(r["seed"])==s and int(r["record"])==rec}
            assert set(c)==set(CELLS)
            for row in (r for r in contrasts if int(r["seed"])==s and int(r["record"])==rec):
                m = row["metric"]
                d = [float(c[f"{a}-real"][m])-float(c[f"{a}-copy"][m]) for a in ("visible","hidden")]
                for val,key in zip([*d,d[1]-d[0]],("D_visible","D_hidden","I_access")):
                    near(val,row[key])
    save(out/"arithmetic_audit.json",dict(**receipt(),paired_cells=12,point_metric_rows=len(raw),
        event_rows=len(events),confirmed_contrasts=len(contrasts),all_pass=True))


if __name__ == "__main__":
    p=argparse.ArgumentParser()
    p.add_argument("study",choices=["synthetic","industrial"])
    p.add_argument("--run",type=Path)
    args=p.parse_args()
    if args.study=="synthetic":
        synthetic(args.run)
    else:
        industrial()
