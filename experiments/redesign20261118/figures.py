"""Render authenticated CATCH result summaries; never fit models or read labels.

python figures.py --summary-dir SUMMARY --out NEW_FIGURES
python figures.py --self-test --out /tmp/explicitly-labeled-fixture-figures
Every normal result figure has exact unrounded plotting inputs and source hashes.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

try:
    from . import results_summary as summary
except ImportError:
    import results_summary as summary

HERE = Path(__file__).resolve().parent
SEEDS = summary.SEEDS
MARKERS = ("o", "s", "^")
COLORS = {"B": "#666666", "controller": "#0072B2", "copy": "#D55E00",
          "frequency": "#0072B2", "shared": "#7B3294", "visible": "#0072B2", "hidden": "#D55E00"}


def plotting():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9,
        "axes.spines.top": False, "axes.spines.right": False,
        "pdf.fonttype": 42, "savefig.dpi": 220})
    return plt


def panel(axis, frame, categories, labels, title, *, colors=None, zero=False, probability=False, connect=False):
    """Exactly three raw replicate values per category, plus mean/sample SD."""
    frame = frame.copy()
    summary.require(set(frame.category) == set(categories), f"Figure categories incomplete: {title}")
    values_by_category = {}
    for index, category in enumerate(categories):
        sample = frame[frame.category == category].sort_values("seed")
        summary.require(len(sample) == 3 and sample.seed.nunique() == 3, f"Incomplete three-seed figure cell: {title}/{category}")
        values = sample.value.to_numpy(dtype=float)
        summary.require(np.isfinite(values).all(), f"Nonfinite plotting values: {title}/{category}")
        values_by_category[category] = values
        color = colors[index] if colors else "#0072B2"
        axis.errorbar(index, values.mean(), yerr=values.std(ddof=1), fmt="D", markersize=5,
                      markerfacecolor="white", markeredgewidth=1.2, capsize=3, color=color, zorder=4)
        for shift, marker, value in zip((-.055, 0, .055), MARKERS, values):
            axis.scatter(index + shift, value, s=19, marker=marker, color=color, zorder=3)
    if connect:
        for i in range(3):
            axis.plot(range(len(categories)), [values_by_category[category][i] for category in categories],
                      color="#AAAAAA", alpha=.45, linewidth=.6, zorder=1)
    if zero:
        axis.axhline(0, color="#555555", linewidth=.8, linestyle=":")
    if probability:
        low = min(float(v.mean()-v.std(ddof=1)) for v in values_by_category.values())
        high = max(float(v.mean()+v.std(ddof=1)) for v in values_by_category.values())
        axis.set_ylim(min(-.025, low-.02), max(1.025, high+.02))
    axis.set_xticks(range(len(categories)), labels)
    axis.set_title(title, fontsize=10)
    axis.grid(axis="y", color="#E7E7E7", linewidth=.6)
    axis.set_axisbelow(True)
    axis.set_xlim(-.45, len(categories)-.55)


def save_figure(figure, name, inputs, out, caption, fixture=False):
    plt = plotting()
    if "seed" in inputs and inputs.seed.nunique() == 3:
        from matplotlib.lines import Line2D
        handles = [Line2D([], [], color="#555555", marker=marker, linestyle="none", markersize=4, label=f"Seed {int(seed)}")
                   for seed, marker in zip(sorted(inputs.seed.dropna().unique()), MARKERS)]
        figure.legend(handles=handles, loc="outside lower center", ncol=3, frameon=False, fontsize=8)
    if fixture:
        figure.suptitle("SYNTHETIC FIXTURE — NOT EXPERIMENT RESULTS", color="#9C2F2F", fontsize=11)
    figure.savefig(out / f"{name}.png", dpi=220, facecolor="white")
    figure.savefig(out / f"{name}.pdf", facecolor="white", metadata={"Title": name, "CreationDate": None, "ModDate": None})
    plt.close(figure)
    inputs.to_csv(out / f"{name}_input.csv", index=False)
    (out / f"{name}_caption.md").write_text(("SYNTHETIC FIXTURE — NOT EXPERIMENT RESULTS.\n\n" if fixture else "") + caption + "\n")


def main_factorial(ap, contrasts, out, fixture=False):
    plt = plotting()
    figure, axes = plt.subplots(2, 2, figsize=(10.6, 7.1), layout="constrained")
    selected = ap[(ap.family == "main") & (ap.record == "equal_record_mean")].copy()
    selected["category"] = selected["mask"] + "/" + selected.input; selected["value"] = selected.ap
    categories = [f"{mask}/{view}" for mask in ("frequency", "shared") for view in ("B", "controller", "copy")]
    panel(axes[0,0], selected, categories, [name.replace("/", "\n") for name in categories],
          "A  TIME AP: equal record mean within each seed", probability=True,
          colors=[COLORS[name.split("/")[1]] for name in categories])
    records = [selected.assign(panel="A")]
    paired = contrasts[(contrasts.family == "main") & (contrasts.record == "equal_record_mean")].copy()
    for axis, metrics, labels, title, letter in (
        (axes[0,1], ["controller_minus_copy_frequency", "controller_minus_copy_shared"], ["frequency", "shared"], "B  Controller − copy AP", "B"),
        (axes[1,0], [f"{view}_minus_B_{mask}" for mask in ("frequency","shared") for view in ("controller","copy")],
         ["frequency\ncontroller − B", "frequency\ncopy − B", "shared\ncontroller − B", "shared\ncopy − B"], "C  Actual additions relative to B", "C"),
        (axes[1,1], ["interaction"], ["Δfrequency − Δshared"], "D  Mask interaction", "D"),
    ):
        values = paired[paired.metric.isin(metrics)].rename(columns={"metric":"category"})
        panel(axis, values, metrics, labels, title, zero=True, connect=letter=="B")
        records.append(values.assign(panel=letter))
    save_figure(figure, "fig2_mask_factorial", pd.concat(records, ignore_index=True), out,
        "Three formal seeds; diamonds/whiskers are mean ± sample SD (ddof=1), small symbols show each seed. "
        "Each seed first averages test1/test2 AP equally. Δ is controller minus copy. Natural B comparisons are independently retained; "
        "a controller-copy gain alone does not establish a gain over B. Negative effects and interactions remain plotted. This is descriptive variation, not a significance test.", fixture)
    per_record_ap(ap, "main", "fig2_mask_by_record", out, fixture)


def access_factorial(ap, contrasts, out, fixture=False):
    plt = plotting()
    figure, axes = plt.subplots(1, 3, figsize=(11, 3.8), layout="constrained")
    selected = ap[(ap.family == "access") & (ap.record == "equal_record_mean")].copy()
    selected["category"] = selected.access + "/" + selected.input; selected["value"] = selected.ap
    categories = [f"{access}/{view}" for access in ("visible","hidden") for view in ("controller","copy")]
    panel(axes[0], selected, categories, [name.replace("/", "\n") for name in categories],
          "A  Independently fitted access models: TIME AP", probability=True,
          colors=[COLORS[name.split("/")[1]] for name in categories])
    paired = contrasts[(contrasts.family == "access") & (contrasts.record == "equal_record_mean")].copy()
    delta = paired[paired.metric.str.startswith("controller_minus_copy")].rename(columns={"metric":"category"})
    panel(axes[1], delta, ["controller_minus_copy_visible","controller_minus_copy_hidden"], ["visible","hidden"],
          "B  Controller − copy AP", zero=True, connect=True)
    interaction = paired[paired.metric == "interaction"].rename(columns={"metric":"category"})
    panel(axes[2], interaction, ["interaction"], ["Δhidden − Δvisible"], "C  Target-access interaction", zero=True)
    save_figure(figure, "fig4_access_factorial", pd.concat([selected.assign(panel="A"),delta.assign(panel="B"),interaction.assign(panel="C")], ignore_index=True), out,
        "Access models are fitted separately from the main mask factorial. Test1/test2 AP receive equal weight within each seed. "
        "Δaccess = AP(controller)−AP(copy); interaction = Δhidden−Δvisible. All three seeds, negative values, and zero effects remain. "
        "Diamonds/whiskers show mean ± sample SD across three seeds; no significance claim is implied.", fixture)
    per_record_ap(ap, "access", "fig4_access_by_record", out, fixture)


def per_record_ap(ap, family, name, out, fixture=False):
    plt = plotting()
    figure, axes = plt.subplots(1, 2, figsize=(10.4, 3.7), layout="constrained")
    key = "mask" if family == "main" else "access"
    axis_values = ("frequency","shared") if family == "main" else ("visible","hidden")
    inputs = ("B","controller","copy") if family == "main" else ("controller","copy")
    categories = [f"{axis}/{view}" for axis in axis_values for view in inputs]
    records = []
    for axis, record in zip(axes, ("test1","test2")):
        current = ap[(ap.family == family) & (ap.record == record)].copy()
        current["category"] = current[key] + "/" + current.input; current["value"] = current.ap
        panel(axis, current, categories, [value.replace("/", "\n") for value in categories], f"{record}: full-support TIME AP",
              probability=True, colors=[COLORS[value.split("/")[1]] for value in categories])
        records.append(current)
    save_figure(figure, name, pd.concat(records, ignore_index=True), out,
        "Per-record companion to the factorial figure. Every formal seed is shown; diamonds and whiskers are three-seed mean ± sample SD. "
        "The two records are not pooled into one point-level AP.", fixture)


def report_figure(pooled, out, fixture=False):
    plt = plotting()
    selected = pooled[(pooled.threshold_kind == "point_q99") | summary.bool_column(pooled.primary)].copy()
    selected["protocol"] = np.where(selected.threshold_kind == "point_q99", "point q99", "report q" + (selected["quantile"].fillna(0)*100).round(1).astype(str))
    selected["category"] = selected.protocol + "/R" + selected.cadence.astype(int).astype(str)
    categories = selected[["threshold_kind","quantile","cadence","category"]].drop_duplicates().sort_values(["threshold_kind","cadence"]).category.tolist()
    labels = [value.replace("/", "\n") for value in categories]
    figure, axes = plt.subplots(1, 3, figsize=(11.5, 3.9), layout="constrained")
    records = []
    for axis, metric, title, scale in zip(axes,
        ("timely_events","new_episodes_per_normal_hour","held_alarm_normal_fraction"),
        ("A  Timely events / 52", "B  New episodes per normal hour", "C  Held alarm time on normal records (%)"), (1,1,100)):
        values = selected.copy(); values["value"] = values[metric]*scale
        panel(axis, values, categories, labels, title)
        records.append(values.assign(plotted_metric=metric, plot_scale=scale))
    for index, category in enumerate(categories):
        ceiling = selected[selected.category == category].clock_possible_events
        summary.require(ceiling.nunique() == 1, "Clock opportunities unexpectedly vary across seeds")
        axes[0].scatter(index, ceiling.iloc[0], marker="_", s=190, color="#555555", linewidths=1.7, label="clock opportunities" if index == 0 else None)
    lower, upper = axes[0].get_ylim()
    axes[0].set_ylim(min(-.4, lower), max(53, upper)); axes[0].legend(frameon=False, fontsize=8)
    primary_exists = bool(summary.bool_column(pooled.primary).any())
    caption = ("Fixed B/frequency reference, three seeds. Timing keeps all 52 events; gray ticks show the number with a release opportunity. "
        "Normal burden uses only train3/train4, pooled by actual normal seconds/reports within each seed. Point-q99 replay and the normal-selected report quantile remain separate protocols. "
        "Partial first/tail reports remain real releases, but were excluded from normal threshold fitting. Test2 minute labels do not independently certify subminute timing. "
        "Diamonds/whiskers show mean ± sample SD; shorter cadence is not claimed to have an equal false-alarm workload.")
    if not primary_exists:
        caption += " No normal-supported primary report quantile was available; this figure contains only point-q99 replay. Exploratory report quantiles remain in the raw tables."
    save_figure(figure, "fig5_timing_and_normal_burden", pd.concat(records, ignore_index=True), out, caption, fixture)


def table3(offline, report, out, fixture=False):
    plt = plotting()
    records = []
    figure, axes = plt.subplots(1, 2, figsize=(10.2, 3.8), layout="constrained")
    labels = ["CATCH", "LOO", "LOO fit-RMS"]
    for axis, clock in zip(axes, ("sample_t","available_q")):
        selected = offline[offline.clock == clock]
        categories = [f"{readout}/Top{k}" for readout in summary.READOUTS for k in (1,3,5)]
        rows = []
        for row in selected.to_dict("records"):
            for k in (1,3,5):
                rows.append({**row, "k": k, "category": f'{row["readout"]}/Top{k}', "value": row[f"joint_timely_hit_at_{k}"]})
        values = pd.DataFrame(rows)
        panel(axis, values, categories, [label.replace(" ", "\n") + f"\nTop{k}" for label in labels for k in (1,3,5)],
              f"{clock}: joint timely retrieval / 13")
        axis.tick_params(axis="x", labelsize=7)
        lower, upper = axis.get_ylim(); axis.set_ylim(min(-.4, lower), max(13.5, upper))
        records.append(values)
    save_figure(figure, "table3_point_readout_diagnostic", pd.concat(records, ignore_index=True), out,
        "All 13 directly eligible events, with undetected, late and unavailable ranks counted as failures. Every readout uses the same fixed B/frequency detector alarm. "
        "sample_t uses retrospective trailing64 at the first positive observation; available_q uses the first score's actual release time. "
        "These are point-q99 diagnostics and are separate from report-threshold inspection. Mean ± sample SD across three seeds; exact per-seed counts and recall are in the companion CSV.", fixture)
    lines = ["# Table 3: fixed-reference readouts", "", "SYNTHETIC FIXTURE — NOT EXPERIMENT RESULTS" if fixture else "All denominators are 13 eligible events; mean ± sample SD across three formal seeds.", "",
             "| Protocol | Readout | Timely Top1 / 13 | Timely Top3 / 13 | Timely Top5 / 13 |", "|---|---|---:|---:|---:|"]
    groups = [(f"point q99, {clock}", group) for clock, group in offline.groupby("clock")]
    selected_report = report[summary.bool_column(report.primary)]
    for (cadence, probability), group in selected_report.groupby(["cadence","quantile"]):
        groups.append((f"report q{100*probability:g}, R={cadence}", group))
    if selected_report.empty:
        lines += ["| No normal-supported primary report quantile | — | — | — | — |"]
    for label, group in groups:
        for readout in summary.READOUTS:
            current = group[group.readout == readout]
            summary.require(len(current) == 3 and set(current.seed) == set(SEEDS), "Table3 seed cells missing")
            cells = [f'{current[f"joint_timely_hit_at_{k}"].mean():.3f} ± {current[f"joint_timely_hit_at_{k}"].std(ddof=1):.3f}' for k in (1,3,5)]
            lines.append(f"| {label} | {readout} | {' | '.join(cells)} |")
    lines += ["", "The full CSVs retain Hit@k, Recall@k, joint timely values, each record, every seed, and all report operating points. No detected-only denominator is used."]
    (out / "table3.md").write_text("\n".join(lines)+"\n")
    offline.to_csv(out / "table3_offline_input.csv", index=False)
    report.to_csv(out / "table3_report_input.csv", index=False)


def synthetic_figure(metrics, validation, out, fixture=False):
    plt = plotting()
    figure, axes = plt.subplots(1, 3, figsize=(10.8, 3.7), layout="constrained")
    records = []
    conditions = ("positive","negative","mixed")
    categories = [f"{condition}/{arm}" for condition in conditions for arm in ("visible_fixed","hidden_fixed")]
    labels = [name.replace("_fixed", "").replace("/", "\n") for name in categories]
    for axis, metric, title in zip(axes, ("AP","validation_MSE","max_benign_alarm"),
        ("A  Whole-window relation flip: JOINT AP", "B  Normal validation MSE", "C  Maximum benign alarm fraction")):
        rows = []
        for condition in conditions:
            for arm in ("visible_fixed","hidden_fixed"):
                for seed in (141111,142222,143333):
                    group = metrics[(metrics.condition == condition) & (metrics.method == arm) & (metrics.form == "joint") & (metrics.replicate == seed)]
                    if metric == "AP":
                        current = group[group.family == "relation_flip"].ap
                        summary.require(len(current)==1, "Synthetic AP cell missing"); value = float(current.iloc[0])
                    elif metric == "validation_MSE":
                        current = validation[(validation.condition==condition) & (validation.arm==arm) & (validation.replicate==seed)].validation_mse
                        summary.require(len(current)==1, "Synthetic normal MSE missing"); value=float(current.iloc[0])
                    else:
                        current=group[group.family.isin(("pair_flip","nuisance_flip","common_phase90"))].alarm_fraction
                        summary.require(len(current)==3, "Synthetic benign control missing"); value=float(current.max())
                    rows.append(dict(condition=condition, arm=arm, seed=seed, metric=metric, category=f"{condition}/{arm}", value=value))
        values=pd.DataFrame(rows)
        panel(axis, values, categories, labels, title, probability=metric=="AP", colors=[COLORS[category.split("/")[1].replace("_fixed","")] for category in categories])
        axis.tick_params(axis="x", labelsize=7); records.append(values)
    save_figure(figure, "fig3_verified_synthetic", pd.concat(records,ignore_index=True), out,
        "Verified independent historical synthetic study: known four-channel relation graph, common fixed selected-target statistics, 128-sample windows, original JOINT score and normal q95. "
        "Every checkpoint terminates at 1,280 updates. AP uses 50% clean/anomalous windows. The benign value is the maximum of the three fixed benign transformations per replicate. "
        "All three conditions and replicates are retained, with mean ± sample SD. This panel is not a new industrial result or evidence of full causal root-cause recovery.", fixture)


def normal_representation_figure(diagnostics, out, fixture=False):
    plt = plotting()
    rows = diagnostics["window_diagnostics"]
    selected = [row for row in rows if row["split"] == "validation"]
    sources = ["DM-PWIT-03","DM-HT01-D","DM-TWIT-04","P1_FCV01D","P1_FCV02D","P1_FCV03D"]
    figure, axes = plt.subplots(1, 2, figsize=(10.8, 4), layout="constrained")
    tidy=[]
    for axis, metric, title in zip(axes, ("constant_window_fraction","revin_window_std"),
        ("Normal validation: constant-window fraction", "Normal validation: median post-RevIN window SD")):
        for index, source in enumerate(sources):
            for j, record in enumerate(("train1","train2")):
                current=[row for row in selected if row["source"]==source and row["record"]==record]
                summary.require(len(current)==3, "Incomplete R6 length sweep")
                current=sorted(current,key=lambda row:row["L"])
                values=[row[metric]["median"] if isinstance(row[metric],dict) else row[metric] for row in current]
                axis.plot([row["L"] for row in current],values,marker="o" if j==0 else "s",linestyle="-" if j==0 else "--",color=f"C{index}",linewidth=.9,
                          label=source if j==0 else None)
                tidy += [dict(record=record,source=source,L=row["L"],metric=metric,value=float(value),windows=row["windows"]) for row,value in zip(current,values)]
        axis.set_title(title,fontsize=10);axis.set_xscale("log",base=2);axis.set_xticks([256,512,2048],["256","512","2048"]);axis.set_xlabel("L (seconds)")
        axis.grid(axis="y",alpha=.2)
    axes[0].set_ylim(-.02,1.02); axes[1].set_ylim(-.02,1.02)
    axes[1].legend(fontsize=7,frameon=False,loc="lower right")
    save_figure(figure,"normal_R6_representation",pd.DataFrame(tidy),out,
        "Normal train1/2 validation only. Solid circles and dashed squares denote train1/train2. The three controller and three copied-command fields use identical phase-0, stride-L/4 window diagnostics with legal tails. "
        "Constant heater-off and heater-on windows both become zero after RevIN; level removal limits the interpretation of the added observations. "
        "Window fractions and median SD describe these records, not independent-window uncertainty or attack performance.",fixture)


def render(summary_dir, out, allow_fixture=False):
    summary_dir=Path(summary_dir).resolve();out=Path(out).resolve()
    manifest=summary.read_json(summary_dir/"summary_manifest.json")
    fixture=manifest.get("data_origin")=="synthetic_fixture"
    summary.require(manifest["status"]=="COMPLETED" and (not fixture or allow_fixture),"Incomplete summary or fixture passed to real rendering")
    sources={str(summary_dir/"summary_manifest.json"):summary.sha(summary_dir/"summary_manifest.json")}
    for relative,digest in manifest["output_sha256"].items():
        summary.require(summary.sha(summary_dir/relative)==digest,f"Summary artifact changed: {relative}")
        sources[str(summary_dir/relative)]=digest
    summary.require(not out.exists(),"Figure output exists; preserve it and use a fresh directory")
    out.mkdir(parents=True)
    read=lambda name:pd.read_csv(summary_dir/f"{name}.csv")
    summary.require(manifest["block"] != "all" or (summary_dir/"synthetic_metrics_raw.csv").is_file(), "Complete figures require the verified historical synthetic panel")
    ap,contrasts=read("ap_seed_record"),read("contrasts_seed_record")
    if manifest["block"] in ("all","main"):
        main_factorial(ap,contrasts,out,fixture)
        report_figure(read("reference_report_pooled"),out,fixture)
        table3(read("table3_offline_seed"),read("table3_report_seed"),out,fixture)
    if manifest["block"] in ("all","access"):
        access_factorial(ap,contrasts,out,fixture)
    if (summary_dir/"synthetic_metrics_raw.csv").is_file():
        synthetic_figure(read("synthetic_metrics_raw"),read("synthetic_validation_raw"),out,fixture)
    if (summary_dir/"normal_representation.json").is_file():
        normal_representation_figure(summary.read_json(summary_dir/"normal_representation.json"),out,fixture)
    result={"status":"COMPLETED","data_origin":manifest["data_origin"],"source_sha256":sources,
        "script_sha256":summary.sha(Path(__file__)),"summary_script_sha256":summary.sha(HERE/"results_summary.py"),
        "uncertainty":"mean ± sample SD; three formal seeds; no significance claim",
        "output_sha256":{path.name:summary.sha(path) for path in sorted(out.iterdir()) if path.is_file()}}
    summary.write_json(out/"figure_manifest.json",result)
    return result


def fixture_figures(out):
    """Only layout QA; every figure and manifest is visibly and machine-readably tagged."""
    out=Path(out);summary.require(not out.exists(),"Fixture output already exists");out.mkdir(parents=True)
    ap=[];contrast=[]
    for family in ("main","access"):
        axes=("frequency","shared") if family=="main" else ("visible","hidden")
        views=("B","controller","copy") if family=="main" else ("controller","copy")
        for seed_index,seed in enumerate(SEEDS):
            for record_index,record in enumerate(("test1","test2","equal_record_mean")):
                for axis_index,axis in enumerate(axes):
                    for view_index,view in enumerate(views):
                        ap.append(dict(family=family,seed=seed,record=record,mask=axis if family=="main" else "frequency",access=axis if family=="access" else "ordinary",input=view,
                                       ap=.35+.07*axis_index+.04*view_index+.012*seed_index+.015*record_index))
                metrics=[f"controller_minus_copy_{axis}" for axis in axes]+["interaction"]
                if family=="main":metrics += [f"{view}_minus_B_{axis}" for axis in axes for view in ("controller","copy")]
                for j,metric in enumerate(metrics):
                    contrast.append(dict(family=family,seed=seed,record=record,metric=metric,value=(-1 if j%2 else 1)*(.02+.004*seed_index)))
    main_factorial(pd.DataFrame(ap),pd.DataFrame(contrast),out,True)
    access_factorial(pd.DataFrame(ap),pd.DataFrame(contrast),out,True)
    reports=[];offline=[];localization=[]
    for i,seed in enumerate(SEEDS):
        for kind,probability in (("point_q99",np.nan),("report",.95)):
            for cadence in (128,256):
                reports.append(dict(seed=seed,cadence=cadence,threshold_kind=kind,quantile=probability,primary=kind=="report",timely_events=8+i,clock_possible_events=30 if cadence==128 else 22,
                    new_episodes_per_normal_hour=.4+.1*i,held_alarm_normal_fraction=.03+.005*i))
                for readout in summary.READOUTS:
                    localization.append(dict(seed=seed,cadence=cadence,threshold_kind=kind,quantile=probability,primary=kind=="report",readout=readout,
                        **{f"joint_timely_hit_at_{k}":i+k for k in (1,3,5)}))
        for clock in ("sample_t","available_q"):
            for readout in summary.READOUTS:
                offline.append(dict(seed=seed,clock=clock,readout=readout,**{f"joint_timely_hit_at_{k}":i+k for k in (1,3,5)}))
    report_figure(pd.DataFrame(reports),out,True);table3(pd.DataFrame(offline),pd.DataFrame(localization),out,True)
    synthetic_metrics, synthetic_validation = [], []
    for condition_index, condition in enumerate(("positive","negative","mixed")):
        for arm_index, arm in enumerate(("visible_fixed","hidden_fixed")):
            for replicate_index, replicate in enumerate((141111,142222,143333)):
                synthetic_validation.append(dict(condition=condition,arm=arm,replicate=replicate,validation_mse=.05+.4*arm_index+.01*replicate_index))
                for family_index, family in enumerate(("relation_flip","pair_flip","nuisance_flip","common_phase90")):
                    synthetic_metrics.append(dict(condition=condition,method=arm,replicate=replicate,form="joint",family=family,
                        ap=.55+.1*arm_index+.03*condition_index+.005*replicate_index,alarm_fraction=.03+.005*family_index+.002*replicate_index))
    synthetic_figure(pd.DataFrame(synthetic_metrics),pd.DataFrame(synthetic_validation),out,True)
    normal_rows=[]
    normal_sources=("DM-PWIT-03","DM-HT01-D","DM-TWIT-04","P1_FCV01D","P1_FCV02D","P1_FCV03D")
    for record in ("train1","train2"):
        for source_index, source in enumerate(normal_sources):
            for length_index, length in enumerate((256,512,2048)):
                normal_rows.append(dict(record=record,split="validation",source=source,L=length,windows=100,
                    constant_window_fraction=.9-.1*length_index if source=="DM-HT01-D" else .02*source_index,
                    revin_window_std={"median":0.0 if source=="DM-HT01-D" else .6+.05*length_index+.02*source_index}))
    normal_representation_figure({"window_diagnostics":normal_rows},out,True)
    result={"status":"COMPLETED","data_origin":"synthetic_fixture","not_experiment_results":True,
            "output_sha256":{path.name:summary.sha(path) for path in sorted(out.iterdir()) if path.is_file()}}
    summary.write_json(out/"figure_manifest.json",result)
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--summary-dir",type=Path)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--self-test",action="store_true")
    args=parser.parse_args()
    if args.self_test:
        result=fixture_figures(args.out)
    else:
        summary.require(args.summary_dir is not None,"--summary-dir is required")
        result=render(args.summary_dir,args.out)
    print(json.dumps({"status":result["status"],"data_origin":result["data_origin"],"artifacts":len(result["output_sha256"])}))


if __name__=="__main__":
    main()
