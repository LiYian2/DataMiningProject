"""Acceptance of package artifact and complete-identity rejection paths."""
import copy
import json
from pathlib import Path
import tempfile

from .main_package import Artifacts, check_identities, sha


def rejected(call):
    try:
        call()
    except ValueError:
        return
    raise AssertionError("Incomplete, changed or fixture artifact was accepted")


def main():
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp); product = root / "table.csv"; product.write_text("value\n1\n")
        receipt = root / "receipt.json"
        value = dict(status="COMPLETED", artifacts=[dict(path=str(product), sha256=sha(product))])
        receipt.write_text(json.dumps(value))
        collected = Artifacts(); collected.receipt(receipt)
        assert len(collected.rows()) == 2
        product.write_text("value\n2\n")
        rejected(lambda: Artifacts().receipt(receipt))
        receipt.write_text(json.dumps(dict(status="RUNNING")))
        rejected(lambda: Artifacts().receipt(receipt))
        receipt.write_text(json.dumps(dict(status="COMPLETED", data_origin="synthetic_fixture")))
        rejected(lambda: Artifacts().receipt(receipt))
    values = dict(inference=dict(scope="industrial_inference_evaluation", block="all", formal_fits=30,
                  checkpoint_choices=["best", "terminal"], baseline_candidates=13),
                  official_suite=dict(scope="six_official_published_metrics",
                    fits=[dict(profile=p, seed=s) for p in ("score", "label") for s in (2021, 3021, 4021)]),
                  implementation=dict(main_fits=30, main_method_cells=10, official_identities=6))
    for name in ("summary", "terminal_summary"):
        values[name] = dict(block="all", detection_denominator=52, localization_denominator=13,
                            readout_alarm_identity_checked=True)
    check_identities(values)
    incomplete = copy.deepcopy(values); incomplete["official_suite"]["fits"].pop()
    rejected(lambda: check_identities(incomplete))
    partial = copy.deepcopy(values); partial["inference"]["block"] = "main"
    rejected(lambda: check_identities(partial))
    wrong_population = copy.deepcopy(values); wrong_population["summary"]["localization_denominator"] = 52
    rejected(lambda: check_identities(wrong_population))
    print(json.dumps(dict(status="PASS", checks=8, actual_experiment_artifacts_read=False)))


if __name__ == "__main__":
    main()
