"""Separate loop retrieval and conservative minute-boundary metadata reports.

python -m experiments.redesign20261118.event_sensitivity \
  --package-receipt INFERENCE/package_receipt.json --out FRESH_DIR
The default is the normal-selected best catalog; --checkpoint-choice terminal
creates a separate predeclared sensitivity. No model runs, new triggers, empirical
thresholds, or label-array reads occur. Main52/direct13 metrics are unchanged.

Loop-only summaries retain all39 events without direct T labels. Unknown loops
(including HC/P2/P3) remain explicit failures in the all39 event denominator;
known-loop recall has its own explicitly labeled mapped-metadata denominator.
Top-k means the original top-k TARGET positions, mapped to known loops without
compressing away targets whose loop is unknown. This is not direct-variable or
causal-root-cause success.

For test2, first and final-positive label minutes define a deliberately broad
boundary envelope. Lower/upper timely flags are CONDITIONAL ON THE SAME SAVED
TRIGGER: lower iff start_minute+60s <= q < final_positive_minute; upper iff
start_minute <= q < final_positive_minute+60s. No alternative positive report is
searched. The final-positive minute uses end_exclusive-1ns, including exact :00
end boundaries correctly. No-trigger failures remain failures. Test1 retains its
exact-second label contract; test2 never independently certifies exact timing.
"""
from __future__ import annotations
import argparse
import ast
import csv
import hashlib
import json
import math
from pathlib import Path
import statistics
import subprocess
import traceback

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SEEDS = (2021, 3021, 4021)
MINUTE = 60_000_000_000
TARGET_LOOPS = {
    "P1-PC": ("P1_PCV01Z", "P1_PCV02Z", "P1_PIT01"),
    "P1-LC": ("P1_LCV01Z", "P1_LIT01"),
    "P1-FC": ("P1_FCV03Z", "P1_FT03Z"),
    "P1-TC": ("P1_FCV01Z", "P1_FCV02Z", "P1_TIT01", "P1_FT02Z"),
    "P1-CC": ("P1_TIT03",),
}
IDENTITY = ("checkpoint_choice", "protocol", "clock", "cadence", "threshold_kind", "quantile", "primary")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False, ensure_ascii=False) + "\n")


def write_csv(path, rows, fields=None):
    fields = list(fields) if fields is not None else list(dict.fromkeys(key for row in rows for key in row))
    with Path(path).open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader(); writer.writerows(rows)


def integer(value):
    if value is None or str(value).lower() in ("", "none", "nan"):
        return None
    number = float(value)
    require(math.isfinite(number) and number.is_integer(), f"Not an integer: {value}")
    return int(number)


def boolean(value):
    require(str(value).lower() in ("true", "false", "1", "0"), f"Not a Boolean: {value}")
    return str(value).lower() in ("true", "1")


def probability(value):
    return None if value is None or str(value).lower() in ("", "none", "nan") else float(value)


def timestamp_text(value):
    return "" if value is None else np.datetime_as_string(np.datetime64(int(value), "ns"), unit="s")


class Package:
    """Authenticate each consumed input against one completed inference receipt."""
    def __init__(self, path):
        self.path = Path(path).resolve(); self.receipt = read(self.path)
        require(self.receipt.get("status") == "COMPLETED" and self.receipt.get("scope") == "industrial_inference_evaluation",
                "A completed industrial inference/evaluation package is required")
        require(self.receipt.get("block") in ("all", "main"), "Package has no main reference factorial")
        require(self.receipt.get("data_origin") != "synthetic_fixture", "Tagged fixtures cannot enter real metadata reporting")
        rows = self.receipt.get("artifacts", [])
        require(rows, "Package has no authenticated artifacts")
        self.members = {}
        for row in rows:
            path = Path(row["path"])
            path = path if path.is_absolute() else ROOT / path
            path = str(path.resolve())
            require(path not in self.members, f"Duplicate package member: {path}")
            self.members[path] = row["sha256"]
        self.checked = {str(self.path): sha(self.path)}

    def member(self, path, expected=None):
        path = Path(path).resolve(); value = sha(path)
        require(self.members.get(str(path)) == value, f"Input absent/changed in completed package: {path}")
        if expected is not None:
            require(value == expected, f"Input differs from owning receipt: {path}")
        self.checked[str(path)] = value
        return path

    def table(self, path, expected):
        with self.member(path, expected).open() as stream:
            return list(csv.DictReader(stream))


def frozen_mapping(commit, targets):
    """Use the committed reviewed mapping, never infer a loop from a target name."""
    relative = "experiments/redesign20261118/physical.py"
    blob = subprocess.check_output(["git", "show", f"{commit}:{relative}"], cwd=ROOT)
    tree = ast.parse(blob.decode())
    assignments = [node for node in tree.body if isinstance(node, ast.Assign)
                   and any(isinstance(target, ast.Name) and target.id == "GROUPS" for target in node.targets)]
    require(len(assignments) == 1, "Frozen GROUPS mapping is missing/ambiguous")
    groups = ast.literal_eval(assignments[0].value)
    known = {f"P1-{group}": tuple(name for name in names if name in targets) for group,names in groups.items()}
    require(known == TARGET_LOOPS, "Known-loop target mapping differs from the predeclared report")
    source_blob = subprocess.check_output(["git", "show", f"{commit}:experiments/redesign20261118/event_sensitivity.py"], cwd=ROOT)
    require(hashlib.sha256(source_blob).hexdigest() == sha(Path(__file__)),
            "Postprocessor source must be committed before the package checkpoint freeze")
    return dict(mapping={name:list(fields) for name,fields in known.items()},
                source_commit=commit, source_path=relative, source_sha256=hashlib.sha256(blob).hexdigest(),
                unknown_scored_targets=[name for name in targets if not any(name in fields for fields in known.values())])


def event_metadata(row):
    tokens = set(filter(None, row["loops"].split(";")))
    known = sorted(tokens & set(TARGET_LOOPS)); unknown = sorted(tokens - set(TARGET_LOOPS))
    return dict(record=row["record"], attack_id=row["attack_id"], direct_eligible=boolean(row["direct_eligible"]),
        event_loops=";".join(sorted(tokens)), known_event_loops=";".join(known), unknown_event_loops=";".join(unknown),
        mapped_loop_eligible=bool(known), incomplete_loop_metadata=bool(unknown),
        supported_loop_targets=";".join(sorted({field for group in known for field in TARGET_LOOPS[group]})))


def loop_retrieval(event, ranked, timely):
    metadata = event_metadata(event)
    known = set(filter(None, metadata["known_event_loops"].split(";")))
    result = {**metadata, "rank_available": ranked is not None,
              "ranked_targets": ";".join(ranked) if ranked is not None else "",
              "direct_variable_credit": False}
    for k in (1,3,5):
        top = [] if ranked is None else ranked[:k]
        predicted = {loop for loop, fields in TARGET_LOOPS.items() if any(field in fields for field in top)}
        covered = len(known & predicted)
        result[f"predicted_known_loops_at_{k}"] = ";".join(sorted(predicted))
        result[f"unmapped_target_positions_at_{k}"] = sum(not any(field in fields for fields in TARGET_LOOPS.values()) for field in top)
        result[f"loop_hit_at_{k}"] = bool(covered)
        result[f"joint_timely_loop_hit_at_{k}"] = bool(timely and covered)
        result[f"known_loop_recall_at_{k}"] = covered/len(known) if known else None
        result[f"joint_timely_known_loop_recall_at_{k}"] = (covered/len(known) if timely else 0.) if known else None
    return result


def minute_bounds(event, release_ns, saved_timely):
    start, end = int(event["feature_start_ns"]), int(event["feature_end_exclusive_ns"])
    require(end > start, "Event extent is empty")
    minute_precision = event["record"] == "test2"
    first = start//MINUTE*MINUTE; last = (end-1)//MINUTE*MINUTE
    present = release_ns is not None
    nominal = present and start <= release_ns < end
    require(bool(saved_timely) == bool(nominal), "Saved trigger timely flag differs from its feature-clock event extent")
    lower = present and (first+MINUTE <= release_ns < last) if minute_precision else nominal
    upper = present and (first <= release_ns < last+MINUTE) if minute_precision else nominal
    require(not lower or upper, "Invalid conservative interval")
    return dict(record=event["record"], attack_id=event["attack_id"],
        label_precision="minute" if minute_precision else "exact_seconds",
        exact_label_timing_independently_available=not minute_precision,
        fixed_trigger_present=present, release_feature_time=timestamp_text(release_ns), release_time_ns=release_ns,
        nominal_feature_start_ns=start, nominal_feature_end_exclusive_ns=end,
        start_minute_ns=first, final_positive_minute_ns=last,
        start_minute=timestamp_text(first), final_positive_minute=timestamp_text(last),
        possible_start_lower_ns=first if minute_precision else start,
        possible_start_upper_ns=first+MINUTE if minute_precision else start,
        possible_end_lower_ns=last if minute_precision else end,
        possible_end_upper_ns=last+MINUTE if minute_precision else end,
        release_in_start_minute=bool(present and first <= release_ns < first+MINUTE),
        release_in_final_positive_minute=bool(present and last <= release_ns < last+MINUTE),
        nominal_saved_timely=bool(nominal), conditional_guaranteed_timely=bool(lower), conditional_possible_timely=bool(upper),
        boundary_ambiguous_fixed_trigger=bool(minute_precision and present and lower != upper),
        no_saved_trigger_failure=not present, conditional_on_same_saved_trigger=True,
        alternative_positive_reports_searched=False, exact_response_delay_claim=False)


def protocol(row, choice, clock=None):
    if "cadence" not in row:
        return dict(checkpoint_choice=choice, protocol="offline_point_q99", clock=clock or "available_q",
                    cadence=None, threshold_kind="point_q99", quantile=None, primary=None)
    period = integer(row["cadence"]); quantile = probability(row["quantile"])
    label = "point_q99" if row["threshold_kind"] == "point_q99" else f"report_q{quantile:g}"
    return dict(checkpoint_choice=choice, protocol=f"R{period}_{label}", clock="available_q", cadence=period,
                threshold_kind=row["threshold_kind"], quantile=quantile, primary=boolean(row["primary"]))


def row_key(row, kind):
    common = (row["id"], row["record"], row["attack_id"])
    return common + ((row["clock"],) if kind == "offline" else
                     (integer(row["cadence"]), row["threshold_kind"], probability(row["quantile"])))


def ranks(values, targets):
    if values is None:
        return None
    values = np.asarray(values, dtype=np.float64)
    require(values.shape == (len(targets),) and np.isfinite(values).all(), "Invalid saved target energies")
    return [targets[index] for index in np.argsort(-values, kind="stable")]


def sample_rank(indices, energy, when, segments, targets):
    if when is None:
        return None
    for a,b in segments:
        if a <= when < b:
            wanted = np.arange(max(a,when-63),when+1)
            locations = np.searchsorted(indices, wanted)
            if np.any(locations >= len(indices)) or not np.array_equal(indices[locations], wanted):
                return None
            return ranks(np.asarray(energy[locations], dtype=np.float64).mean(0), targets)
    return None


def validate_ledgers(events, candidates, offline, reports, length):
    expected_events = {(row["record"],row["attack_id"]) for row in events}
    require(len(events) == 52 and len(expected_events) == 52 and sum(boolean(row["direct_eligible"]) for row in events) == 13,
            "Frozen main52/direct13 metadata changed")
    for candidate in candidates:
        own = [row for row in offline if row["id"] == candidate["id"]]
        require(len(own) == 52 and {(row["record"],row["attack_id"]) for row in own} == expected_events, "Incomplete fixed offline event ledger")
        own = [row for row in reports if row["id"] == candidate["id"]]
        groups = {}
        for row in own:
            key = (integer(row["cadence"]), row["threshold_kind"], probability(row["quantile"]))
            groups.setdefault(key, []).append(row)
        expected = {(period,kind,quantile) for period in sorted({128,length}) for kind,quantile in
                    [("point_q99",None), *[("report",q) for q in (.9,.95,.975,.99,.995)]]}
        require(set(groups) == expected, "Report operating-point grid incomplete")
        require(all(len(group) == 52 and {(row["record"],row["attack_id"]) for row in group} == expected_events for group in groups.values()),
                "Report fixed-trigger failure ledger incomplete")


def seed_summaries(rows, timing=False):
    grouped = {}
    for row in rows:
        populations = ("all_events",) if timing else ("all_events_loop_diagnostic", *( ("loop_only",) if not row["direct_eligible"] else ()))
        for population in populations:
            for record in (row["record"], "pooled_records"):
                key = tuple(row[name] for name in IDENTITY) + (row["seed"], record, population)
                grouped.setdefault(key, []).append(row)
    result = []
    for key, group in grouped.items():
        row = dict(zip((*IDENTITY,"seed","record","population"), key)); row["events"] = len(group)
        if timing:
            for name in ("fixed_trigger_present", "nominal_saved_timely", "conditional_guaranteed_timely", "conditional_possible_timely",
                         "boundary_ambiguous_fixed_trigger", "release_in_start_minute", "release_in_final_positive_minute", "no_saved_trigger_failure"):
                row[name] = sum(value[name] for value in group)
            row["minute_precision_events"] = sum(value["label_precision"] == "minute" for value in group)
        else:
            known = [value for value in group if value["mapped_loop_eligible"]]
            row.update(mapped_loop_events=len(known), unmapped_only_events=len(group)-len(known),
                       incomplete_loop_metadata_events=sum(value["incomplete_loop_metadata"] for value in group),
                       missing_rank_events=sum(not value["rank_available"] for value in group))
            for k in (1,3,5):
                for prefix in ("", "joint_timely_"):
                    row[f"{prefix}loop_hits_at_{k}"] = sum(value[f"{prefix}loop_hit_at_{k}"] for value in group)
                    row[f"{prefix}known_loop_recall_at_{k}"] = statistics.mean(value[f"{prefix}known_loop_recall_at_{k}"] for value in known) if known else None
        result.append(row)
    return result


def across_seeds(rows):
    grouped = {}
    for row in rows:
        key = tuple(row[name] for name in (*IDENTITY,"record","population"))
        grouped.setdefault(key, []).append(row)
    result = []
    excluded = {*IDENTITY,"seed","record","population"}
    for key, group in grouped.items():
        require(len(group) == 3 and {row["seed"] for row in group} == set(SEEDS), "Three-seed summary incomplete")
        identity = dict(zip((*IDENTITY,"record","population"),key))
        for metric in group[0]:
            if metric in excluded:
                continue
            values = [row[metric] for row in group]
            require(all(value is None for value in values) or all(value is not None and math.isfinite(value) for value in values), "Mixed/unavailable summary values")
            result.append({**identity,"metric":metric,"seeds":3,"mean":statistics.mean(values) if values[0] is not None else None,
                           "sample_sd":statistics.stdev(values) if values[0] is not None else None})
    return result


def run(args):
    gate = Package(args.package_receipt); package = gate.path.parent; choice = args.checkpoint_choice
    frozen = read(gate.member(package / "checkpoint_freeze.json")); data = Path(frozen["data_dir"])
    manifest = read(gate.member(data / "manifest.json", frozen["common"]["data_manifest_sha256"]))
    targets = manifest["targets"]; require(len(targets) == 15, "Expected the frozen T15")
    mapping = frozen_mapping(frozen["source_commit"], targets)
    events = gate.table(data / "events.csv", manifest["array_sha256"]["events.csv"])
    event_by_id = {(row["record"],row["attack_id"]):row for row in events}
    catalog_path = gate.member(package / f"catalog-{choice}.json")
    catalog = read(catalog_path); require(catalog["checkpoint_choice"] == choice, "Catalog checkpoint choice differs")
    candidates = [row for row in catalog["candidates"] if all(row.get(key) == value for key,value in
        dict(family="main",input="B",mask="frequency",access="ordinary",checkpoint_choice=choice).items())]
    require(len(candidates) == 3 and {row["seed"] for row in candidates} == set(SEEDS), "Three fixed B/frequency references are required")
    calibration_path = gate.member(package / f"calibration-{choice}.json")
    calibration = read(calibration_path)
    require(calibration["catalog_sha256"] == sha(catalog_path) and calibration["data_manifest_sha256"] == sha(data / "manifest.json"), "Calibration identity differs")
    evaluation = package / f"evaluation-{choice}"
    receipt = read(gate.member(evaluation / "evaluation_receipt.json"))
    require(receipt["all_predictions_precede_label_load"] is True and receipt["expected_events"] == 52 and receipt["expected_eligible_events"] == 13,
            "Evaluator did not certify the frozen population/barrier")
    require(receipt["catalog_sha256"] == sha(catalog_path) and receipt["calibration_sha256"] == sha(calibration_path)
            and receipt["data_manifest_sha256"] == sha(data / "manifest.json"), "Evaluation identity differs")
    tables = {name:gate.table(evaluation / f"{name}.csv",receipt["table_sha256"][name]) for name in
              ("offline_events","report_events","offline_localization","report_localization")}
    validate_ledgers(events,candidates,tables["offline_events"],tables["report_events"],catalog["length"])
    originals = {kind:{row_key(row,kind):row["ranked_targets"] for row in tables[f"{kind}_localization"] if row["readout"] == "catch"}
                 for kind in ("offline","report")}
    out = args.out.resolve(); require(not out.exists(), "Output exists; preserve it and choose a fresh directory"); out.mkdir(parents=True)
    write_json(out / "status.json",dict(status="RUNNING",source_sha256=sha(Path(__file__))))
    loops, boundaries = [], []
    try:
        for candidate in candidates:
            for record in ("test1","test2"):
                time_path = gate.member(data / record / "timestamps.npy",manifest["array_sha256"][f"{record}/timestamps.npy"])
                timestamps = np.load(time_path,mmap_mode="r",allow_pickle=False).astype("datetime64[ns]").astype(np.int64)
                segments = [tuple(value) for value in manifest["records"][record]["splits"]["evaluation"]["segments"]]
                for mode in ("offline",*[f"R{period}" for period in sorted({128,catalog["length"]})]):
                    path = Path(candidate["prediction_dir"]) / f"{record}_evaluation_{mode}.npz"
                    gate.member(path,receipt["prediction_sha256"][str(path)])
                    with np.load(path,allow_pickle=False) as archive:
                        q = archive["q"].copy(); rank_energy = archive["rank_energy"].copy()
                        indices = archive["row_index"].copy() if mode == "offline" else None
                        energy = archive["energy"].copy() if mode == "offline" else None
                    require(len(q) == len(set(q.tolist())) and rank_energy.shape == (len(q),15), "Saved report identities/rank shape differ")
                    ranked_at_q = {int(when):ranks(value,targets) for when,value in zip(q,rank_energy)}
                    kind = "offline" if mode == "offline" else "report"
                    own = [row for row in tables[f"{kind}_events"] if row["id"] == candidate["id"] and row["record"] == record
                           and (kind == "offline" or integer(row["cadence"]) == int(mode[1:]))]
                    for row in own:
                        event = event_by_id[record,row["attack_id"]]
                        require(integer(row["start_index"]) == int(event["start_index"]) and integer(row["end_exclusive"]) == int(event["end_exclusive"]), "Event index extent changed")
                        require(boolean(row["eligible"]) == boolean(event["direct_eligible"]), "Main direct eligibility changed")
                        when = integer(row["first_report"]); timely = boolean(row["timely"])
                        require(when is None or (0 <= when < len(timestamps) and when in ranked_at_q), "Saved first trigger is not an actual release")
                        first_positive = integer(row.get("first_positive")) if kind == "offline" else None
                        identity = {**protocol(row,choice),"id":candidate["id"],"seed":candidate["seed"],
                                    "first_positive":first_positive,"first_report":when,"saved_timely":timely}
                        boundaries.append({**identity,**minute_bounds(event,None if when is None else int(timestamps[when]),timely)})
                        for clock in (("sample_t","available_q") if kind == "offline" else ("available_q",)):
                            ranked = (sample_rank(indices,energy,integer(row["first_positive"]),segments,targets) if clock == "sample_t"
                                      else ranked_at_q.get(when))
                            rank_identity = {**identity,"clock":clock,"ranking_index":first_positive if clock == "sample_t" else when}
                            if boolean(event["direct_eligible"]):
                                key = row_key({**row,"clock":clock},kind)
                                require(key in originals[kind] and originals[kind][key] == (";".join(ranked) if ranked is not None else ""),
                                        "Derived ranking differs from the frozen direct-event CATCH readout")
                            loops.append({**rank_identity,**loop_retrieval(event,ranked,timely)})
        loop_seed = seed_summaries(loops); minute_seed = seed_summaries(boundaries,timing=True)
        products = {"loop_event_readouts":loops,"loop_seed_summary":loop_seed,"loop_three_seed_summary":across_seeds(loop_seed),
                    "minute_event_bounds":boundaries,"minute_seed_summary":minute_seed,"minute_three_seed_summary":across_seeds(minute_seed),
                    "minute_boundary_cases":[row for row in boundaries if row["label_precision"] == "minute" and row["boundary_ambiguous_fixed_trigger"]]}
        for name,rows in products.items():
            write_csv(out / f"{name}.csv",rows,fields=boundaries[0].keys() if name == "minute_boundary_cases" and not rows else None)
        write_json(out / "loop_mapping.json",mapping)
        (out / "README.md").write_text(__doc__+"\n\nAll source event rows, missing triggers and unavailable loop metadata are retained.\nThree-seed summaries use sample SD (ddof=1), with no significance claim.\n")
        result = dict(status="COMPLETED",scope="metadata_sensitivity_separate_from_main_results",checkpoint_choice=choice,
            main_detection_denominator_unchanged=52,main_direct_localization_denominator_unchanged=13,
            primary_loop_only_events=39,loop_only_mapped_events=sum(not boolean(row["direct_eligible"]) and event_metadata(row)["mapped_loop_eligible"] for row in events),
            no_new_inference=True,no_new_triggers=True,no_threshold_selection=True,no_label_array_reads=True,direct_variable_credit=False,
            source_commit=frozen["source_commit"],source_sha256=sha(Path(__file__)),input_sha256=gate.checked,
            output_sha256={path.name:sha(path) for path in sorted(out.iterdir()) if path.is_file() and path.name != "status.json"},
            rows={name:len(rows) for name,rows in products.items()},minute_bounds_conditional_on_same_saved_trigger=True)
        write_json(out / "manifest.json",result)
        write_json(out / "status.json",dict(status="COMPLETED",manifest_sha256=sha(out / "manifest.json")))
        return result
    except Exception:
        write_json(out / "status.json",dict(status="FAILED",traceback=traceback.format_exc()))
        raise


def self_test():
    event = dict(record="test2",attack_id="fixture",direct_eligible="False",loops="P1-PC;P1-HC;P2-SC",
                 feature_start_ns=10*MINUTE+5_000_000_000,feature_end_exclusive_ns=13*MINUTE)
    ranked = ["P1_PIT02","P1_PCV01Z","P1_FCV03Z","P1_PIT01","P1_TIT03"]
    row = loop_retrieval(event,ranked,True)
    require(not row["loop_hit_at_1"] and row["loop_hit_at_3"] and row["known_loop_recall_at_3"] == 1., "Unknown targets compressed or known loop missed")
    require(row["unknown_event_loops"] == "P1-HC;P2-SC" and row["direct_variable_credit"] is False, "Unmapped loops acquired direct credit")
    missing = loop_retrieval(event,None,False)
    require(not missing["joint_timely_loop_hit_at_5"] and missing["known_loop_recall_at_5"] == 0., "Missing trigger dropped")
    unknown = loop_retrieval({**event,"loops":"P1-HC"},ranked,True)
    require(not unknown["mapped_loop_eligible"] and unknown["known_loop_recall_at_5"] is None and not unknown["loop_hit_at_5"], "Unknown-only loop invented a target")
    interior = minute_bounds(event,11*MINUTE+20_000_000_000,True)
    require(interior["conditional_guaranteed_timely"] and interior["conditional_possible_timely"], "Interior trigger bounds incorrect")
    end = minute_bounds(event,12*MINUTE+30_000_000_000,True)
    require(end["final_positive_minute_ns"] == 12*MINUTE and not end["conditional_guaranteed_timely"] and end["conditional_possible_timely"], "Exact :00 exclusive end acquired an extra minute")
    late = minute_bounds(event,13*MINUTE,False)
    require(not late["conditional_possible_timely"], "Release at exclusive envelope end became timely")
    first = minute_bounds(event,10*MINUTE+30_000_000_000,True)
    require(first["boundary_ambiguous_fixed_trigger"] and not first["exact_label_timing_independently_available"], "Minute boundary was presented as exact")
    absent = minute_bounds(event,None,False)
    require(absent["no_saved_trigger_failure"] and not absent["conditional_possible_timely"], "No-trigger failure was replaced")
    exact = minute_bounds({**event,"record":"test1"},10*MINUTE+30_000_000_000,True)
    require(exact["conditional_guaranteed_timely"] and exact["exact_label_timing_independently_available"], "Exact-second contract changed")
    indices = np.arange(100,180);energy = np.ones((80,15),np.float32);energy[:,2] = 2
    target_names = [f"T{i}" for i in range(15)]
    require(sample_rank(indices,energy,120,[(0,180)],target_names) is None, "Unavailable trailing history crossed support")
    require(sample_rank(indices,energy,170,[(100,180)],target_names)[0] == "T2", "Fixed first-positive ranking differs")
    identity = dict(checkpoint_choice="best",protocol="offline_point_q99",clock="available_q",cadence=None,
                    threshold_kind="point_q99",quantile=None,primary=None)
    summary_rows = []
    for seed in SEEDS:
        summary_rows.extend([{**identity,"seed":seed,**loop_retrieval(event,None,False)},
                             {**identity,"seed":seed,**loop_retrieval({**event,"attack_id":"unknown","loops":"P1-HC"},ranked,True)}])
    summaries = seed_summaries(summary_rows)
    pooled = [row for row in summaries if row["record"] == "pooled_records" and row["population"] == "loop_only"]
    require(len(pooled) == 3 and all(row["events"] == 2 and row["mapped_loop_events"] == 1 and row["unmapped_only_events"] == 1
            and row["joint_timely_loop_hits_at_5"] == 0 and row["joint_timely_known_loop_recall_at_5"] == 0 for row in pooled),
            "Loop-only denominator dropped unknown or missing-trigger events")
    require(all(row["sample_sd"] == 0 for row in across_seeds(summaries)), "Three identical seed summaries should have zero sample SD")
    return dict(status="PASSED",data_origin="synthetic_fixture",checks=["unmapped_rank_positions_retained","unknown_loops_no_direct_credit",
        "missing_trigger_failure_retained","unknown_only_loop_unavailable","interior_minute_bounds","exclusive_minute_end",
        "strict_envelope_endpoint","ambiguous_boundary_not_exact","no_alternative_trigger_search","test1_exact_contract","trailing_history_support",
        "loop_only_unknown_and_missed_events_kept","three_seed_sample_SD"],
        model_runs=0,actual_attack_inputs_read=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--package-receipt",type=Path)
    parser.add_argument("--out",type=Path)
    parser.add_argument("--checkpoint-choice",choices=("best","terminal"),default="best")
    parser.add_argument("--self-test",action="store_true")
    args = parser.parse_args()
    if args.self_test:
        result = self_test()
    else:
        require(args.package_receipt is not None and args.out is not None,"package-receipt/out required")
        result = run(args)
    print(json.dumps(result,indent=2,allow_nan=False))


if __name__ == "__main__":
    main()
