"""Readable six-fit SWaT table with separately identified pinned-paper references."""
from __future__ import annotations
import argparse
import csv
import json
from pathlib import Path
import statistics

from . import historical_official as historical


def summarize(rows, paper):
    expected = {(profile, seed) for profile in ("score", "label") for seed in (2021, 3021, 4021)}
    historical.require(len(rows) == 6 and {(r["profile"], r["seed"]) for r in rows} == expected,
                       "All six original profile/seed identities are required")
    result = []
    for profile, names in (("score", ("roc_auc", "average_precision")), ("label", ("affiliation_f1", "f1"))):
        group = sorted((r for r in rows if r["profile"] == profile), key=lambda r: r["seed"])
        for metric in names:
            values = [r["metrics"][metric] for r in group]
            reference = (paper["catch_score_roc_auc"] if metric == "roc_auc" else
                         paper["catch_label_affiliation_f1"] if metric == "affiliation_f1" else None)
            result.append(dict(profile=profile, metric=metric, seeds="2021;3021;4021", replicates=3,
                seed2021=values[0], seed3021=values[1], seed4021=values[2],
                mean=statistics.mean(values), sample_sd=statistics.stdev(values),
                paper_value=reference, paper_table=paper["table"] if reference is not None else None,
                paper_url=paper["url"] if reference is not None else None,
                source_modes=";".join(r["mode"] for r in group),
                training_hardware=";".join(r["training_gpu"] for r in group),
                historical_replay_status=group[0]["replay_status"],
                estimand="descriptive seed variation under the native published profile"))
    return result


def run(args):
    source, out = Path(args.suite).resolve(), Path(args.out).resolve()
    receipt = historical.read(source)
    historical.require(receipt.get("status") == "COMPLETED" and
                       receipt.get("scope") == "six_official_published_metrics", "Official suite is incomplete")
    for row in receipt["artifacts"]:
        historical.require(historical.sha(row["path"]) == row["sha256"], "Official suite artifact changed")
    protocol = historical.ROOT / "experiments/swat/protocol.json"
    paper = historical.read(protocol)["paper"]
    historical.require(paper["url"].endswith("2410.12261v5") and paper["table"] == 2 and
                       paper["catch_score_roc_auc"] == .345 and paper["catch_label_affiliation_f1"] == .755,
                       "Pinned paper reference changed")
    rows = summarize(receipt["fits"], paper)
    out.mkdir(parents=True, exist_ok=False)
    with (out / "table2_summary.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    # Preserve the original native/replay audit columns without reinterpreting them.
    raw_table, = [Path(row["path"]) for row in receipt["artifacts"] if row["path"].endswith("_table2.csv")]
    (out / "table2_per_seed.csv").write_bytes(raw_table.read_bytes())
    report = ["# Official SWaT reproduction\n", "| Profile | Metric | Three-seed mean ± sample SD | Paper v5 Table2 |",
              "|---|---|---:|---:|"]
    for row in rows:
        reference = "—" if row["paper_value"] is None else f"{row['paper_value']:.3f}"
        report.append(f"| {row['profile']} | {row['metric']} | {row['mean']:.6f} ± {row['sample_sd']:.6f} | {reference} |")
    report.extend(["", f"Paper references (ROC-AUC0.345, affiliation F1 0.755) were checked against [CATCH v5 Table2]({paper['url']}) on2026-11-18. They are separate published values, not additional runs.",
        "", "Seed2021 uses the authenticated original A800 fit and original metrics. Seeds3021/4021 use the new fits. The per-seed table retains source mode, hardware, archive admission and full A40 replay verdicts; replay discrepancies never replace the historical result.",
        "", "Score and label retain their different published configurations, native tails and metrics. The label threshold pools native train and test score distributions. This table does not claim independent normal calibration or a common-protocol comparison with HAI. Three seeds describe algorithm/training variation on this one dataset; they are not three independent plants."])
    (out / "README.md").write_text("\n".join(report) + "\n")
    historical.write_once(out / "receipt.json", dict(status="COMPLETED", suite_sha256=historical.sha(source),
        paper_protocol_sha256=historical.sha(protocol), source_sha256=historical.sha(__file__),
        artifacts=[dict(path=str(p), sha256=historical.sha(p)) for p in sorted(out.iterdir())]))


def self_test():
    rows = [dict(profile=p, seed=s, mode="released", training_gpu="fixture", replay_status="VERIFIED",
                 metrics={k:v for k in ("roc_auc", "average_precision", "affiliation_f1", "f1")})
            for p in ("score", "label") for s, v in zip((2021, 3021, 4021), (.1, .2, .3))]
    result = summarize(rows, dict(catch_score_roc_auc=.345, catch_label_affiliation_f1=.755, table=2, url="fixture"))
    assert all(abs(r["mean"]-.2) < 1e-12 and abs(r["sample_sd"]-.1) < 1e-12 for r in result)
    assert [r["paper_value"] for r in result] == [.345, None, .755, None]
    try:
        summarize(rows[:-1], {})
    except ValueError:
        pass
    else:
        raise AssertionError("Incomplete suite accepted")
    print(json.dumps(dict(status="PASS", checks=3, actual_results_read=False)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        self_test()
    else:
        historical.require(args.suite is not None and args.out is not None, "--suite and --out required")
        run(args)
