"""Plot complete normal-validation histories without fitting or selecting models.

Use a complete ten-cell pilot directory (including config.json), or the frozen
thirty-fit formal registry. No model, feature, prediction or label array is read.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path

from .campaign import CELLS, cell_id
from .inference_control import matrix

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
SEEDS = (2021, 3021, 4021)
IDENTITY = ("id", "family", "input", "mask", "access", "seed")
BOUNDARIES = (2000, 4000, 8000)
# Columns1–3 hold ordinary-target cells; columns4–5 hold distinct access models.
PANELS = ([f"main-{view}-frequency" for view in ("B", "controller", "copy")]
          + [f"access-{view}-visible" for view in ("controller", "copy")]
          + [f"main-{view}-shared" for view in ("B", "controller", "copy")]
          + [f"access-{view}-hidden" for view in ("controller", "copy")])


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def resolve(path):
    path = Path(path)
    return (path if path.is_absolute() else ROOT / path).resolve()


def load_runs(pilot_root=None, checkpoint_freeze=None):
    require((pilot_root is None) != (checkpoint_freeze is None), "Choose exactly one normal input mode")
    inputs, frozen = {}, None

    def read(path, expected=None):
        path = resolve(path)
        require(path.is_file(), f"Required normal metadata missing: {path}")
        digest = sha(path)
        require(expected is None or digest == expected, f"Normal metadata SHA differs: {path}")
        inputs[str(path)] = digest
        return json.loads(path.read_text())

    if checkpoint_freeze is not None:
        frozen = read(checkpoint_freeze)
        require(frozen.get("status") == "FROZEN" and frozen.get("block") == "all", "Complete formal checkpoint freeze required")
        entries = frozen["fits"]
        identity = lambda row: tuple(row[key] for key in IDENTITY)
        require(len(entries) == 30 and {identity(row) for row in entries} == {identity(row) for row in matrix()}, "Formal main30 registry incomplete")
        owned = {str(resolve(path)): value for path, value in frozen["input_sha256"].items()}
        mode = "formal"
    else:
        pilot_root = resolve(pilot_root)
        entries = [dict(cell, id=cell_id(cell), seed=9001, fit_dir=str(pilot_root / cell_id(cell))) for cell in CELLS]
        require({path.name for path in pilot_root.iterdir() if path.is_dir() and (path / "fit.json").exists()}
                == {entry["id"] for entry in entries}, "Pilot directory does not contain exactly ten completed cell identities")
        owned, mode = {}, "pilot"
    runs = []
    for entry in entries:
        folder = resolve(entry["fit_dir"])
        metadata = {}
        for name in ("fit.json", "status.json", "history.json", "config.json"):
            path = folder / name
            if frozen:
                require(str(path) in owned, f"Normal metadata absent from checkpoint freeze: {path}")
            metadata[name] = read(path, owned.get(str(path)))
        fit, status, history, config = (metadata[name] for name in ("fit.json", "status.json", "history.json", "config.json"))
        require(fit.get("normal_only") is True and fit.get("attack_arrays_read") is False, "Learning curves require normal-only fits")
        require(status.get("status") == "COMPLETED" and status["updates"] == fit["updates"], "Normal fit is not completed")
        require(("main" if fit["family"] == "mask" else fit["family"]) == entry["family"]
                and all(fit[key] == entry[key] for key in ("input", "mask", "access", "seed")), "Normal fit/cell identity differs")
        terminal = fit["updates"]
        require(terminal in BOUNDARIES and (mode != "pilot" or terminal == 8000), "Pilot requires the full U8000 trajectory; formal U must be frozen")
        contract = fit["contract"]; cfg = contract["model_config"]
        require(contract["input"] == fit["input"] and contract["seed"] == fit["seed"], "Normal fit/contract identity differs")
        require(contract["validation_every"] == 200 and contract["validation_draws"] == 8, "Normal validation interval/draw count differs")
        require(set(contract["source_sha256"]) == {"model.py", "train.py", "data.py", "inference.py"}, "Normal source identity incomplete")
        require(all(config.get(key) == value for key, value in contract.items()), "Config and normal fit contract differ")
        require(cfg["seq_len"] == fit["length"] and cfg["n_vars"] == (29 if fit["input"] == "B" else 32)
                and cfg["target_count"] == 15 and cfg["mask_mode"] == fit["mask"] and cfg["access"] == fit["access"], "Model configuration differs from cell")
        for name, expected in contract["source_sha256"].items():
            path = HERE / name
            require(path.is_file() and sha(path) == expected, f"Normal fit source changed: {name}")
            inputs[str(path)] = expected
        if frozen:
            common = frozen["common"]
            require(fit["length"] == common["length"] and terminal == common["updates"]
                    and contract["batch_size"] == common["batch_size"]
                    and contract["data_manifest_sha256"] == common["data_manifest_sha256"], "Formal common settings differ")
            for name, expected in contract["source_sha256"].items():
                require(frozen["source_sha256"].get(str(HERE / name)) == expected, "Formal frozen source identity differs")
        require([row["update"] for row in history] == list(range(200, terminal+1, 200)), "Incomplete 200-update learning history")
        best_mse, best_update = math.inf, None
        for row in history:
            mse = row["validation_mse"]; by_record = row["validation_by_record"]
            require(set(by_record) == {"train1", "train2"} and all(math.isfinite(value) and value >= 0 for value in [mse, *by_record.values()]), "Invalid normal validation MSE")
            require(math.isclose(mse, sum(by_record.values())/2, rel_tol=1e-12, abs_tol=1e-15), "Validation MSE is not equal-run mean")
            if mse < best_mse:
                best_mse, best_update = mse, row["update"]
            require(row["best_validation_mse"] == best_mse and row["best_update"] == best_update, "Rolling earliest-min checkpoint history differs")
        require(fit["best_update"] == status["best_update"] == best_update and fit["best_validation_mse"] == best_mse,
                "Fit/status selected best is not the earliest minimum")
        require(fit["best_checkpoint"] == f"checkpoint_{best_update:06d}.pt" and
                fit["final_checkpoint"] == f"checkpoint_{terminal:06d}.pt", "Selected/terminal checkpoint names differ")
        require(history[-1]["samples"] == fit["samples"], "Terminal sample count differs")
        if frozen:
            for choice, prefix, update in (("best", "best", best_update), ("terminal", "final", terminal)):
                checkpoint = entry["checkpoints"][choice]
                require(checkpoint["update"] == update and checkpoint["checkpoint_sha256"] == fit[f"{prefix}_checkpoint_sha256"], "Frozen best/terminal checkpoint differs")
        # Same descriptive arithmetic as campaign.budget_select; never changes U.
        before = min(row["validation_mse"] for row in history if row["update"] <= terminal-1000)
        relative = (before-best_mse)/max(abs(before), 1e-12)
        runs.append(dict(entry=entry, fit=fit, config=config, history=history,
            cell=cell_id(entry), relative_improvement_last_1000=relative, plateau_last_1000=relative < .01))
    require(len({(run["fit"]["length"], run["fit"]["updates"], run["fit"]["contract"]["batch_size"],
                  run["fit"]["contract"]["data_manifest_sha256"], run["config"]["validation_window_sha256"]) for run in runs}) == 1,
            "Curves do not share the frozen data/window/batch/budget contract")
    fixtures = {run["fit"].get("data_origin") == "synthetic_fixture" for run in runs}
    require(len(fixtures) == 1, "Mixed real and fixture histories")
    return mode, runs, inputs, fixtures.pop()


def curve_rows(runs):
    rows = []
    for run in runs:
        entry, fit = run["entry"], run["fit"]
        folder = resolve(entry["fit_dir"])
        fit_hash, config_hash = sha(folder / "fit.json"), sha(folder / "config.json")
        for point in run["history"]:
            row = {key:entry[key] for key in IDENTITY} | dict(cell=run["cell"], length=fit["length"], terminal_updates=fit["updates"],
                selected_best_update=fit["best_update"], is_selected_best=point["update"] == fit["best_update"],
                is_terminal=point["update"] == fit["updates"], validation_draws=fit["contract"]["validation_draws"],
                objective="ordinary_T15" if fit["access"] == "ordinary" else f"selected_target_{fit['access']}; validation15views",
                relative_improvement_last_1000=run["relative_improvement_last_1000"], plateau_last_1000=run["plateau_last_1000"],
                fit_sha256=fit_hash, config_sha256=config_hash,
                best_checkpoint_sha256=fit["best_checkpoint_sha256"], terminal_checkpoint_sha256=fit["final_checkpoint_sha256"])
            row.update({key:json.dumps(value, sort_keys=True, allow_nan=False) if isinstance(value, (dict,list)) else value
                        for key, value in point.items()})
            row.update({f"validation_mse_{record}":value for record,value in point["validation_by_record"].items()})
            rows.append(row)
    return rows


def render(mode, runs, out, fixture=False):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    plt.rcParams.update({"font.family":"DejaVu Sans", "font.size":9, "axes.spines.top":False,
                         "axes.spines.right":False, "pdf.fonttype":42, "svg.fonttype":"none"})
    figure, axes = plt.subplots(2,5,figsize=(17.6,8.2))
    figure.subplots_adjust(left=.055,right=.99,bottom=.19,top=.79,wspace=.35,hspace=.48)
    colors = {9001:"#0072B2", 2021:"#0072B2", 3021:"#D55E00", 4021:"#009E73"}
    styles = {9001:"-", 2021:"-", 3021:"--", 4021:"-."}
    scales = {}; terminal = runs[0]["fit"]["updates"]
    for panel, (axis, cell) in enumerate(zip(axes.flat,PANELS)):
        selected = sorted((run for run in runs if run["cell"] == cell),key=lambda run:run["fit"]["seed"])
        require({run["fit"]["seed"] for run in selected} == ({9001} if mode == "pilot" else set(SEEDS)), "Panel seed population incomplete")
        values = [row["validation_mse"] for run in selected for row in run["history"]]
        low, high = min(values), max(values)
        logarithmic = low > 0 and high/low >= 100
        if logarithmic:
            axis.set_yscale("log"); axis.set_ylim(low/1.15,high*1.15)
        else:
            axis.set_ylim(0,high*1.12 if high else 1.)
        scales[cell] = "log" if logarithmic else "linear_zero_origin"
        for boundary in BOUNDARIES:
            if boundary <= terminal:axis.axvline(boundary,color="#B8B8B8",lw=.8,ls="--",zorder=0)
        for run in selected:
            fit, history = run["fit"], run["history"]
            axis.plot([row["update"] for row in history],[row["validation_mse"] for row in history],
                      color=colors[fit["seed"]],ls=styles[fit["seed"]],lw=1.4,alpha=.9,zorder=2)
            axis.scatter(fit["best_update"],fit["best_validation_mse"],marker="*",s=85,
                         color=colors[fit["seed"]],edgecolors="white",linewidths=.45,zorder=4)
        entry = selected[0]["entry"]
        family = "ordinary T15" if entry["access"] == "ordinary" else "selected target; 15-view validation"
        axis.set_title(f"({chr(97+panel)}) {entry['input']} · {entry['mask'] if entry['access']=='ordinary' else entry['access']}\n{family}",fontsize=9.5,pad=8)
        axis.set_xlim(0,terminal*1.035)
        axis.set_xticks([tick for tick in (0,2000,4000,6000,8000) if tick <= terminal])
        axis.set_xlabel("Optimizer updates",fontsize=8.5)
        axis.set_ylabel("Normal validation MSE" + (" (log)" if logarithmic else ""),fontsize=8.5)
        axis.tick_params(labelsize=8); axis.grid(axis="y",color="#E8E8E8",lw=.6);axis.set_axisbelow(True)
    title = ("Normal pilot learning curves · complete U8000 histories" if mode == "pilot" else "Formal normal-validation learning curves · all three seeds")
    figure.text(.5,.96,title,ha="center",fontsize=16,weight="bold")
    figure.text(.315,.87,"Ordinary-target training: six cells",ha="center",fontsize=12,weight="bold")
    figure.text(.812,.87,"Target-access training: four separate cells",ha="center",fontsize=12,weight="bold")
    seeds = (9001,) if mode == "pilot" else SEEDS
    handles = [Line2D([],[],color=colors[seed],ls=styles[seed],label=f"Seed {seed}",lw=1.6) for seed in seeds]
    handles += [Line2D([],[],color="#444444",marker="*",ls="none",markersize=10,label="Normal-selected earliest best"),
                Line2D([],[],color="#999999",ls="--",lw=.8,label="Pilot budget boundaries: 2000 / 4000 / 8000")]
    figure.legend(handles=handles,loc="lower center",bbox_to_anchor=(.5,.105),ncol=len(handles),frameon=False,fontsize=9)
    if mode == "pilot":
        ordinary = sum(not run["plateau_last_1000"] for run in runs if run["entry"]["family"] == "main")
        access = sum(not run["plateau_last_1000"] for run in runs if run["entry"]["family"] == "access")
        conclusion = f"At U8000, {ordinary}/6 ordinary and {access}/4 access cells fail the <1% last-1000 best-MSE rule. The common budget cap does not establish convergence."
    else:
        conclusion = "U is the common pilot-selected budget. Best stars use each fit's normal validation only; no seed is averaged away and no new model-selection rule is applied."
    figure.text(.5,.08,conclusion,ha="center",fontsize=9,color="#6F2D24")
    figure.text(.5,.045,"Equal-run mean of full fixed normal validation windows · 8 draws · every 200 updates · no smoothing or point removal\n"
                "Independent y axes; log is explicit when range ≥100×. Target-access contracts differ: do not generalize MSE levels across objectives.",
                ha="center",fontsize=9,color="#444444")
    if fixture:figure.text(.5,.915,"SYNTHETIC FIXTURE — NOT EXPERIMENT RESULTS",ha="center",color="#A52A2A",fontsize=11,weight="bold")
    for suffix in ("png","pdf","svg"):
        figure.savefig(out/f"learning_curves.{suffix}",dpi=190,facecolor="white")
    plt.close(figure)
    return scales, conclusion


def build(out, *, pilot_root=None, checkpoint_freeze=None):
    out = resolve(out);require(not out.exists(),"Output exists; use a fresh directory")
    mode, runs, inputs, fixture = load_runs(pilot_root,checkpoint_freeze)
    rows = curve_rows(runs);out.mkdir(parents=True)
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with (out/"learning_curves.csv").open("w",newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=fields);writer.writeheader();writer.writerows(rows)
    scales, conclusion = render(mode,runs,out,fixture)
    (out/"caption.md").write_text(("SYNTHETIC FIXTURE — NOT EXPERIMENT RESULTS.\n\n" if fixture else "") + conclusion +
        "\n\nEvery normal validation checkpoint and seed is retained. Stars mark the original earliest minimum. "
        "Validation MSE averages train1/train2 equally using the full fixed windows and eight draws. "
        "Ordinary-T15 and selected-target access training differ; access validation evaluates all15 target views. "
        "Independent linear axes include zero; an explicitly labeled log axis is used only for a ≥100-fold positive range. "
        "The full CSV also retains each normal record's MSE and every original history field. "
        "This consumer reads completed normal metadata only and does not select or train another model.\n")
    # Fail if a long-running or concurrently changed producer altered any input.
    require(all(sha(path)==expected for path,expected in inputs.items()),"Normal inputs changed during plotting")
    receipt = dict(status="COMPLETED",scope="normal_learning_curves",mode=mode,fits=len(runs),cells=10,rows=len(rows),
        data_origin="synthetic_fixture" if fixture else "authenticated_normal_fit_metadata",not_experiment_results=fixture,
        normal_only=True,attack_arrays_read=False,models_loaded=False,new_training=False,new_selection=False,
        data_manifest_sha256=runs[0]["fit"]["contract"]["data_manifest_sha256"],
        length=runs[0]["fit"]["length"],updates=runs[0]["fit"]["updates"],validation_draws=8,
        checkpoint_freeze_sha256=sha(resolve(checkpoint_freeze)) if checkpoint_freeze else None,
        authentication="checkpoint_freeze input hashes" if checkpoint_freeze else "completed native metadata, cross-file/source checks, captured input hashes",
        axis_scales=scales,conclusion=conclusion,input_sha256=inputs,source_sha256=sha(__file__),
        artifacts=[dict(path=str(path),sha256=sha(path)) for path in sorted(out.iterdir())])
    (out/"receipt.json").write_text(json.dumps(receipt,indent=2,allow_nan=False)+"\n")
    return receipt


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    inputs=parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--pilot-root",type=Path)
    inputs.add_argument("--checkpoint-freeze",type=Path)
    parser.add_argument("--out",type=Path,required=True)
    args=parser.parse_args();build(args.out,pilot_root=args.pilot_root,checkpoint_freeze=args.checkpoint_freeze)


if __name__=="__main__":main()
