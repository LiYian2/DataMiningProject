"""Extract evidence for the three prespecified fields from the prior normal-only audits."""
import os
from base import ROOT, OUT, EXTRAS, rows, receipt, save, sha, table


def main():
    machine = receipt()
    out = OUT/f"field-review-{os.environ['SLURM_JOB_ID']}"
    out.mkdir(exist_ok=False)
    source = ROOT/"results/observability/full-context-information-v1/all_channel_periods.csv"
    attribution = ROOT/"results/evidence_paths/context-source-attribution-v1/channel_metrics.csv"
    selected = [r for r in rows(source) if r["channel"] in EXTRAS and r["mode"] in ("selected29","full86")]
    assert len(selected) == 30 and all(r["previous_selected21"]=="False" for r in selected)
    table(out/"controller_periods.csv",selected)
    fit = [r for r in rows(attribution) if r["condition"]=="aligned" and r["target"]=="P1_TIT01"]
    table(out/"temperature_target_periods.csv",fit)
    summary = []
    for field in EXTRAS:
        for mode in ("selected29","full86"):
            periods = [r for r in selected if r["channel"]==field and r["mode"]==mode]
            assert len(periods)==5
            values = [float(r["r2"]) for r in periods if r["r2"]]
            summary.append(dict(channel=field,mode=mode,defined_r2_periods=len(values),
                                minimum_r2=min(values) if values else None,
                                maximum_r2=max(values) if values else None))
    table(out/"controller_summary.csv",summary)
    save(out/"receipt.json",dict(**machine, selected=EXTRAS,
        source_sha256={str(path.relative_to(ROOT)):sha(path) for path in (source,attribution)},
        interpretation="Descriptive re-extraction of normal-only regression, original field order and controls; no new model fit or anomaly evidence."))


if __name__ == "__main__":
    main()
