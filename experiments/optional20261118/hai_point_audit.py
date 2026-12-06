"""Independently check both attack records and recover secondary pooled AP."""
import csv
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import average_precision_score

from .hai_data import OUT, metadata, verified_array
from .hai_summary import sha


def read_json(path):
    return json.loads(path.read_text())


def main():
    complete = read_json(OUT / "complete.json")
    assert complete["status"] == "COMPLETED" and complete["formal_fits"] == 39
    manifest = metadata()
    labels = {r: verified_array(manifest, r, "labels").astype(bool) for r in ("test1", "test2")}
    pooled = []
    discrepancies = []
    for choice in ("best", "terminal"):
        folder = OUT / f"evaluation-{choice}"
        receipt_path = folder / "evaluation_receipt.json"
        assert sha(receipt_path) == complete["evaluation"][choice]
        receipt = read_json(receipt_path)
        table = folder / "point_metrics.csv"
        assert sha(table) == receipt["table_sha256"]["point_metrics"]
        with table.open() as stream:
            rows = {(r["id"], r["record"]): r for r in csv.DictReader(stream)}
        catalog = OUT / f"catalog-{choice}.json"
        assert sha(catalog) == receipt["catalog_sha256"]
        for candidate in read_json(catalog)["candidates"]:
            scores, truth = [], []
            for record, whole in labels.items():
                row = rows[candidate["id"], record]
                path = Path(candidate["prediction_dir"]) / f"{record}_evaluation_offline.npz"
                assert sha(path) == receipt["prediction_sha256"][str(path)]
                with np.load(path, allow_pickle=False) as pred:
                    idx = pred["row_index"]
                    score = pred["energy"].mean(axis=1, dtype=np.float64)
                assert idx[0] >= 0 and idx[-1] < len(whole) and (np.diff(idx) > 0).all()
                y = whole[idx]
                assert len(score) == int(row["points"]) and y.sum() == int(row["positive_points"])
                difference = abs(float(average_precision_score(y, score)) - float(row["ap"]))
                assert difference < 1e-12, (choice, candidate["id"], record, difference)
                discrepancies.append(difference)
                scores.append(score)
                truth.append(y)
            truth = np.concatenate(truth)
            pooled.append(dict(choice=choice, identity=candidate["id"], points=len(truth),
                               positive_points=int(truth.sum()),
                               pooled_AP=average_precision_score(truth, np.concatenate(scores))))
    assert len(pooled) == 78 and len(discrepancies) == 156
    target = OUT / "point-audit"
    target.mkdir(exist_ok=False)
    table = target / "pooled_attack_ap.csv"
    with table.open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(pooled[0]))
        writer.writeheader()
        writer.writerows(pooled)
    result = dict(status="COMPLETED", per_record_AP_recomputed=len(discrepancies),
                  max_absolute_discrepancy=max(discrepancies), pooled_AP_rows=len(pooled),
                  method="sklearn.average_precision_score on the 15-target mean point energy",
                  source_sha256=sha(Path(__file__)), complete_sha256=sha(OUT / "complete.json"),
                  table_sha256=sha(table))
    (target / "receipt.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result))


if __name__ == "__main__":
    main()
