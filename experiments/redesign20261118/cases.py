"""Freeze metadata/normal-only cases; render Fig.1 and gated fixed-reference plots."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from .data import (BASE_COLUMNS, CONTROLLER_COLUMNS, COPY_SOURCES, TARGETS,
                   load_manifest, split_segments)
from .evaluate import load_npz, sha256, write_json


HERE=Path(__file__).resolve().parent
LENGTH=256
CADENCES=(128,256)
SEED=2021
NORMAL_TARGET="P1_TIT01"
SECOND=1_000_000_000


def require(condition,message):
    if not condition:raise ValueError(message)


def sources():
    return {name:sha256(HERE/name) for name in ("cases.py","CASE_PROTOCOL.md","data.py","model.py","evaluate.py")}


def read(path):
    return json.loads(Path(path).read_text())


def authenticate(root,manifest,relative):
    path=Path(root)/relative
    require(manifest["array_sha256"].get(relative)==sha256(path),f"Prepared artifact changed: {relative}")
    return path


def event_cases(events):
    """Use only official event metadata, including original full label extent."""
    eligible=[row for row in events if str(row["direct_eligible"]).lower() in ("true","1")]
    require(len(events)==52 and len(eligible)==13,"Case registry requires all52 and direct13 metadata")
    require(len({row["attack_id"] for row in events})==52,"Duplicate event metadata")
    def order(row):return (int(row["feature_start_ns"]),row["record"],row["attack_id"])
    selected=(("earliest_eligible",min(eligible,key=order)),
              ("longest_eligible",min(eligible,key=lambda row:(-int(row["label_duration_points"]),*order(row)))))
    cases=[]
    for name,row in selected:
        start,end=int(row["feature_start_ns"]),int(row["feature_end_exclusive_ns"])
        direct=set(filter(None,row["direct_scored_targets"].split(";")))
        targets=[name for name in TARGETS if name in direct]
        require(targets and direct<=set(TARGETS),"Invalid direct target metadata")
        require(end>start and int(row["end_exclusive"])>=int(row["start_index"]),"Invalid event extent")
        cases.append(dict(case=name,kind="attack",available=True,record=row["record"],attack_id=row["attack_id"],
            anchor_ns=start,start_index=int(row["start_index"]),end_exclusive=int(row["end_exclusive"]),
            feature_start_ns=start,feature_end_exclusive_ns=end,label_duration_points=int(row["label_duration_points"]),
            context_start_ns=start-3*LENGTH*SECOND,context_end_exclusive_ns=end+3*LENGTH*SECOND,
            targets=targets,event_metadata=dict(row)))
    return cases


def normal_case(command,timestamps,segments):
    """Earliest normal switch with exact distinct L-point plateaus and ±3L support."""
    command=np.asarray(command);timestamps=np.asarray(timestamps,dtype="datetime64[ns]").astype(np.int64)
    require(command.ndim==1 and len(command)==len(timestamps) and np.isfinite(command).all(),"Invalid normal heater series")
    for sid,(a,b) in enumerate(segments):
        changes=np.flatnonzero(command[a+1:b]!=command[a:b-1])+a+1
        for t in changes:
            if t-3*LENGTH<a or t+3*LENGTH>b:continue
            if not (np.all(command[t-LENGTH:t]==command[t-1]) and np.all(command[t:t+LENGTH]==command[t])):continue
            require(np.all(np.diff(timestamps[t-3*LENGTH:t+3*LENGTH])==SECOND),"Normal context crosses a timestamp gap")
            stamp=int(timestamps[t])
            return dict(case="normal_transition",kind="normal",available=True,record="train3",segment_id=sid,
                switch_index=int(t),anchor_ns=stamp,context_start_ns=stamp-3*LENGTH*SECOND,
                context_end_exclusive_ns=stamp+3*LENGTH*SECOND,targets=[NORMAL_TARGET],
                command="DM-HT01-D",pre_plateau_standardized=float(command[t-1]),post_plateau_standardized=float(command[t]))
    return dict(case="normal_transition",kind="normal",available=False,record="train3",
                reason="No DM-HT01-D switch has distinct constant L-point plateaus and complete ±3L continuous context; no substitute")


def register(data_dir,output):
    data_dir,output=Path(data_dir),Path(output)
    require(not output.exists(),"Case registry is immutable; choose a new output path")
    manifest=load_manifest(data_dir)
    require(manifest["targets"]==list(TARGETS),"Frozen target order differs")
    events_path=authenticate(data_dir,manifest,"events.csv")
    with events_path.open() as stream:events=list(csv.DictReader(stream))
    normal_path=authenticate(data_dir,manifest,"train3/controller.npy")
    time_path=authenticate(data_dir,manifest,"train3/timestamps.npy")
    normal=np.load(normal_path,mmap_mode="r",allow_pickle=False)
    timestamps=np.load(time_path,mmap_mode="r",allow_pickle=False)
    columns=manifest["columns_by_view"]["controller"]
    require(columns==list(BASE_COLUMNS+CONTROLLER_COLUMNS) and normal.shape[1]==32,"Normal input identity differs")
    cases=event_cases(events)+[normal_case(normal[:,columns.index("DM-HT01-D")],timestamps,split_segments(manifest,"train3","evaluation"))]
    result=dict(status="FROZEN",length=LENGTH,context_lengths=3,reference=dict(family="main",input="B",mask="frequency",access="ordinary",seed=SEED,checkpoint_choice="best"),
        cases=cases,data_manifest_sha256=sha256(data_dir/"manifest.json"),source_sha256=sources(),
        input_sha256={str(path.resolve()):sha256(path) for path in (events_path,normal_path,time_path)},
        attack_features_read=False,attack_predictions_read=False,attack_label_arrays_read=False,
        selection_basis="Official event metadata and train3 heater command only; no outcome replacement")
    output.parent.mkdir(parents=True,exist_ok=True);write_json(output,result)
    return result


def package_gate(path):
    from .secondary_control import package_barrier
    return package_barrier(path)


def authenticated_member(path,gate):
    path=Path(path).resolve()
    known={str(Path(row["path"]).resolve()):row["sha256"] for row in gate["artifacts"]}
    require(known.get(str(path))==sha256(path),f"Case input is not authenticated by completed main package: {path}")
    return path


def fixed_reference(catalog):
    require(catalog.get("checkpoint_choice")=="best" and catalog.get("length")==LENGTH,"Cases require common L256 selected-best catalog")
    rows=[row for row in catalog["candidates"] if all(row.get(key)==value for key,value in
        dict(family="main",input="B",mask="frequency",access="ordinary",seed=SEED,checkpoint_choice="best").items())]
    require(len(rows)==1,"Exactly one predeclared B/frequency/ordinary seed2021 best candidate is required")
    return rows[0]


def check_ledgers(evaluation,receipt,reference,events,gate):
    require(receipt.get("all_predictions_precede_label_load") is True and receipt.get("expected_events")==52 and receipt.get("expected_eligible_events")==13,
            "Complete all52/direct13 evaluator receipt is required before case plots")
    products={}
    for name in ("offline_events","report_events"):
        path=authenticated_member(Path(evaluation)/f"{name}.csv",gate)
        require(receipt["table_sha256"][name]==sha256(path),"Case ledger changed after evaluation")
        with path.open() as stream:rows=[row for row in csv.DictReader(stream) if row["id"]==reference["id"]]
        expected={(row["record"],row["attack_id"]) for row in events}
        if name=="offline_events":
            require(len(rows)==52 and {(row["record"],row["attack_id"]) for row in rows}==expected,"Offline failure ledger is incomplete")
        else:
            groups={}
            for row in rows:groups.setdefault((row["cadence"],row["threshold_kind"],row["quantile"]),[]).append(row)
            require(len(groups)==12,"Report ledger must retain two cadences and all six operating points")
            require(all(len(group)==52 and {(row["record"],row["attack_id"]) for row in group}==expected for group in groups.values()),"Report failure ledger is incomplete")
        products[name]=dict(path=str(path),sha256=sha256(path))
    return products


def segments_for_plot(times,values):
    """Break curves across unsupported timestamps instead of connecting gaps."""
    if not len(times):return []
    boundaries=np.r_[0,np.flatnonzero(np.diff(times)!=SECOND)+1,len(times)]
    return [(times[a:b],values[a:b]) for a,b in zip(boundaries[:-1],boundaries[1:])]


def render_case(case,array,timestamps,predictions,thresholds,primary,out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    out=Path(out)
    anchor=case["anchor_ns"];left,right=case["context_start_ns"],case["context_end_exclusive_ns"]
    stamps=np.asarray(timestamps,dtype="datetime64[ns]").astype(np.int64)
    visible=(stamps>=left)&(stamps<right)
    targets=case["targets"];normal=case["kind"]=="normal"
    fig,axes=plt.subplots(len(targets)+4+int(normal),1,figsize=(12,2.05*(len(targets)+4+int(normal))),sharex=True,layout="constrained")
    axes=np.atleast_1d(axes);axis=0
    palette=dict(observed="#244d77",prediction="#d28330",alarm="#b33746",report="#3b7a67",partial="#6d5895")
    offline=predictions["offline"]
    index=offline["row_index"].astype(int);observed=stamps[index];release=stamps[offline["available_at"].astype(int)]
    use=(observed>=left)&(observed<right)
    def line(ax,times,values,label,color,**kwargs):
        for i,(tt,vv) in enumerate(segments_for_plot(times,values)):
            ax.plot((tt-anchor)/SECOND,vv,label=label if i==0 else None,color=color,lw=1,**kwargs)
    for target in targets:
        j=TARGETS.index(target);ax=axes[axis];axis+=1
        line(ax,stamps[visible],array[visible,j],"Observed target at t",palette["observed"],rasterized=True)
        line(ax,observed[use],offline["mean_prediction"][use,j],"Offline mean prediction, released at q below",palette["prediction"],rasterized=True)
        ax.set_ylabel(f"{target}\nfit-standardized");ax.legend(loc="lower left",bbox_to_anchor=(0,1.01),fontsize=8,ncol=2,frameon=False)
    if normal:
        ax=axes[axis];axis+=1
        line(ax,stamps[visible],array[visible,30],"DM-HT01-D (normal context)",palette["report"])
        ax.set_ylabel("Heater command\nfit-standardized");ax.legend(loc="lower left",bbox_to_anchor=(0,1.01),fontsize=8,frameon=False)
    scores=np.asarray(offline["energy"],dtype=np.float64).mean(axis=1)
    limit=float(thresholds["point_threshold"])
    ax=axes[axis];axis+=1
    line(ax,observed[use],scores[use],"TIME score located at observation t",palette["observed"],rasterized=True)
    positive=use&(scores>limit)
    ax.scatter((release[positive]-anchor)/SECOND,scores[positive],marker="x",s=15,color=palette["alarm"],label="Positive point score available at q",rasterized=True)
    ax.axhline(limit,color=palette["alarm"],ls="--",lw=1,label="Normal point q99")
    ax.set_ylabel("Target-mean\nTIME energy");ax.legend(loc="lower left",bbox_to_anchor=(0,1.01),fontsize=8,ncol=2,frameon=False)
    ax=axes[axis];axis+=1
    line(ax,observed[use],(release[use]-observed[use])/SECOND,"Offline q − t",palette["prediction"])
    ax.set_ylabel("Availability lag\nseconds");ax.legend(loc="lower left",bbox_to_anchor=(0,1.01),fontsize=8,frameon=False)
    displayed_quantile=primary if primary is not None else .99
    report_selection=[]
    for cadence in CADENCES:
        report=predictions[f"R{cadence}"];q=stamps[report["q"].astype(int)];shown=(q>=left)&(q<right)
        complete=report["complete_report"].astype(bool)
        limit_row=next(row for row in thresholds["reports"][str(cadence)]["operating_points"] if row["quantile"]==displayed_quantile)
        value=float(limit_row["threshold"]);ax=axes[axis];axis+=1
        for group,sid in enumerate(np.unique(report["segment_id"][shown])):
            own=shown&(report["segment_id"]==sid)
            ax.plot((q[own]-anchor)/SECOND,report["score"][own],color=palette["report"],lw=.8,
                    label="Report max at actual release q" if group==0 else None)
        for mask,marker,label,color in ((shown&complete,"o","Complete",palette["report"]),(shown&~complete,"s","Partial; nominally unmatched",palette["partial"])):
            ax.scatter((q[mask]-anchor)/SECOND,report["score"][mask],marker=marker,s=21,facecolors="none",edgecolors=color,label=label)
        alarm=shown&(report["score"]>value)
        ax.scatter((q[alarm]-anchor)/SECOND,report["score"][alarm],marker="x",s=24,color=palette["alarm"],label="Strict report alarm")
        label=f"Report q{displayed_quantile*100:g}"+(" (exploratory)" if primary is None else " (primary)")
        ax.axhline(value,color=palette["alarm"],ls="--",lw=1,label=label)
        ax.axhline(limit,color="#777777",ls=":",lw=1,label="Point-q99 replay threshold")
        ax.set_ylabel(f"R={cadence} s\nreport energy");ax.legend(loc="lower left",bbox_to_anchor=(0,1.01),fontsize=7,ncol=3,frameon=False)
        report_selection.append(dict(cadence=cadence,quantile=displayed_quantile,primary=primary is not None,threshold=value))
    for ax in axes:
        if normal:ax.axvline(0,color="#777777",ls="--",lw=.8)
        else:ax.axvspan(0,(case["feature_end_exclusive_ns"]-anchor)/SECOND,color="#eed8da",alpha=.55,zorder=-2)
        ax.grid(alpha=.15);ax.spines[["top","right"]].set_visible(False)
        ax.set_xlim((left-anchor)/SECOND,(right-anchor)/SECOND)
    identity=case.get("attack_id","normal heater transition")
    fig.suptitle(f"{case['case'].replace('_',' ')} · {case['record']} / {identity}\nB29 · frequency mask · seed 2021 · normal-selected best · L=256",fontsize=12)
    axes[-1].set_xlabel(f"Seconds relative to {'switch' if normal else 'event start'} {np.datetime64(anchor,'ns')} (source clock)")
    paths=[]
    for extension in ("png","pdf","svg"):
        path=out/f"{case['case']}.{extension}";fig.savefig(path,dpi=160);paths.append(path)
    plt.close(fig)
    return dict(case=case["case"],artifacts=[dict(path=str(path.resolve()),sha256=sha256(path)) for path in paths],
                report_display=report_selection,observed_and_released_times_separate=True,full_event_extent_retained=True,
                target_prediction_coordinate="fit-standardized target units; offline predictions located at t and available at q")


def plot(data_dir,registry_path,package_receipt,catalog_path,calibration_path,evaluation,output):
    gate=package_gate(package_receipt)  # Before any prediction, table or test-input read.
    data_dir,output,evaluation=Path(data_dir),Path(output),Path(evaluation)
    registry=read(authenticated_member(registry_path,gate))
    require(registry["status"]=="FROZEN" and registry["source_sha256"]==sources(),"Case rules or registry changed")
    require(registry["data_manifest_sha256"]==sha256(data_dir/"manifest.json"),"Case data changed after selection")
    catalog=read(authenticated_member(catalog_path,gate));reference=fixed_reference(catalog)
    calibration=read(authenticated_member(calibration_path,gate));receipt=read(authenticated_member(evaluation/"evaluation_receipt.json",gate))
    expected=dict(data_manifest_sha256=registry["data_manifest_sha256"],catalog_sha256=sha256(catalog_path),calibration_sha256=sha256(calibration_path))
    require(all(receipt.get(key)==value for key,value in expected.items()),"Evaluation and fixed case inputs differ")
    require(calibration["catalog_sha256"]==expected["catalog_sha256"] and calibration["data_manifest_sha256"]==expected["data_manifest_sha256"],"Normal calibration identity differs")
    manifest=load_manifest(data_dir)
    with authenticate(data_dir,manifest,"events.csv").open() as stream:events=list(csv.DictReader(stream))
    require(registry["cases"][:2]==event_cases(events),"Case event metadata differs from frozen registry")
    normal=np.load(authenticate(data_dir,manifest,"train3/controller.npy"),mmap_mode="r",allow_pickle=False)
    normal_times=np.load(authenticate(data_dir,manifest,"train3/timestamps.npy"),mmap_mode="r",allow_pickle=False)
    require(registry["cases"][2]==normal_case(normal[:,30],normal_times,split_segments(manifest,"train3","evaluation")),
            "Normal case differs from deterministic frozen selection")
    ledgers=check_ledgers(evaluation,receipt,reference,events,gate)
    require(not output.exists(),"Case output exists")
    output.mkdir(parents=True)
    thresholds=calibration["candidates"][reference["id"]];primary=calibration["primary"]["primary_quantile"]
    outputs=[];inputs={}
    for case in registry["cases"]:
        if not case["available"]:
            outputs.append(dict(case=case["case"],available=False,reason=case["reason"]));continue
        record=case["record"];view="controller" if case["kind"]=="normal" else "B"
        array=np.load(authenticate(data_dir,manifest,f"{record}/{view}.npy"),mmap_mode="r",allow_pickle=False)
        timestamps=np.load(authenticate(data_dir,manifest,f"{record}/timestamps.npy"),mmap_mode="r",allow_pickle=False)
        predictions={}
        for mode in ("offline","R128","R256"):
            path=authenticated_member(Path(reference["prediction_dir"])/f"{record}_evaluation_{mode}.npz",gate)
            if record.startswith("test"):require(receipt["prediction_sha256"].get(str(path))==sha256(path),"Attack prediction differs from evaluated array")
            predictions[mode]=load_npz(path);inputs[str(path)]=sha256(path)
        outputs.append(render_case(case,array,timestamps,predictions,thresholds,primary,output))
    result=dict(status="COMPLETED",main_package=gate,registry_sha256=sha256(registry_path),source_sha256=sources(),
        reference=reference,input_sha256=inputs,full_failure_ledgers=ledgers,outputs=outputs,
        selection_changed_after_predictions=False)
    write_json(output/"case_receipt.json",result)
    return result


def pipeline(output):
    """Fig.1 reads frozen constants/source, never data, predictions or outcomes."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
    from .model import ModelConfig
    output=Path(output);require(not output.exists(),"Pipeline output exists");output.mkdir(parents=True)
    config=ModelConfig(seq_len=LENGTH).receipt()
    fig,ax=plt.subplots(figsize=(14,8));ax.set(xlim=(0,14),ylim=(0,8));ax.axis("off")
    def box(x,y,w,h,title,body,color):
        ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle="round,pad=0.12",facecolor=color,edgecolor="#8c9ba6",lw=.8))
        ax.text(x+.18,y+h-.24,title,fontsize=11,weight="bold",va="top",color="#213244")
        ax.text(x+.18,y+h-.68,body,fontsize=9,va="top",linespacing=1.5,color="#263d4b")
    def arrow(a,b):ax.add_patch(FancyArrowPatch(a,b,arrowstyle="-|>",mutation_scale=14,color="#577080",lw=1.2))
    box(.15,5.95,3.6,1.7,"Fixed inputs and targets",f"T: {len(TARGETS)} reconstructed P1 targets\nB: T + {len(BASE_COLUMNS)-len(TARGETS)} existing context = {len(BASE_COLUMNS)}\ncontroller: B + {len(CONTROLLER_COLUMNS)} E = 32\ncopy: B + 3 existing commands = 32","#e8eff6")
    box(.15,3.15,3.6,2.25,"Normal-only choices",f"train1/2: fit → validation → calibration\nFit-only scaler; gaps never crossed\nL={LENGTH}; batch/U from normal pilots\nThree seeds: 2021, 3021, 4021\nBest checkpoint; terminal sensitivity\nPaired windows and random draws","#edf2f1")
    box(4.35,5.05,4.05,2.6,"Mask factorial · 18 fits","B / controller / copy × frequency / shared\nEach cell reconstructs the same T15\n3 seeds per cell; paired input/mask contrasts\n\nSame active CATCH architecture and strict\nstraight-through mask algorithm","#edf2f1")
    box(4.35,2.15,4.05,2.45,"Access factorial · 12 separate fits","controller / copy × visible / hidden\nFrequency mask; balanced target schedule\nHidden target removed before RevIN and FFT\n3 seeds; matched objective and update budget\n\nOfficial SWaT score/label: +6 context fits","#f5efe3")
    box(9.0,5.0,4.65,2.65,"One detector, three ranking readouts","Reference: B / frequency, each seed\nFixed CATCH alarms and first actual report q\nCATCH residual / LOO / fit-RMS LOO rankings\nSame targets; current trailing 64 timestamps\n\nAll 52 detection events; direct 13 localization\nRetain missed and unavailable cases","#eeeaf3")
    box(9.0,1.8,4.65,2.7,"Observed t versus released q","TIME: mean draw squared target error\nOffline full windows retain actual availability\nReports q = segment start + L−1 + kR\nR=128 or L; append final partial release\nComplete-only normal report calibration\nStrict >; partials kept, nominally unmatched\nAP / normal burden / coverage / timely reports","#e9f0f4")
    arrow((3.87,6.8),(4.23,6.4));arrow((3.87,4.25),(4.23,3.4));arrow((8.52,6.25),(8.88,6.25));arrow((8.52,3.25),(8.88,3.25))
    ax.text(.2,.95,"COPY SOURCES",fontsize=9,weight="bold",color="#405968")
    ax.text(.2,.55,", ".join(COPY_SOURCES)+"  ·  exact copies after the source fit-only scaling",fontsize=9,color="#405968")
    ax.text(.2,.15,f"Study model: d_model={config['d_model']}, layers={config['e_layers']}, heads={config['n_heads']}, FFT patch={config['patch_size']}, stride={config['patch_stride']}; released CATCH 3647c69 active path",fontsize=8,color="#61737e")
    fig.suptitle("Controlled input and access comparisons with fixed alarm inspection",fontsize=15,weight="bold",y=.98)
    products=[]
    for extension in ("png","pdf","svg"):
        path=output/f"figure1_pipeline.{extension}";fig.savefig(path,dpi=180,bbox_inches="tight");products.append(dict(path=str(path.resolve()),sha256=sha256(path)))
    plt.close(fig)
    result=dict(status="COMPLETED",source_sha256=sources(),model_config=config,copy_sources=list(COPY_SOURCES),artifacts=products,model_results_read=False)
    write_json(output/"figure1_receipt.json",result);return result


def main():
    parser=argparse.ArgumentParser(description=__doc__);commands=parser.add_subparsers(dest="command",required=True)
    registry=commands.add_parser("register");registry.add_argument("--data-dir",type=Path,required=True);registry.add_argument("--out",type=Path,required=True)
    figure=commands.add_parser("pipeline");figure.add_argument("--out",type=Path,required=True)
    drawing=commands.add_parser("plot")
    for name in ("data-dir","registry","main-package-receipt","catalog","calibration","evaluation","out"):
        drawing.add_argument(f"--{name}",type=Path,required=True)
    args=parser.parse_args()
    if args.command=="register":register(args.data_dir,args.out)
    elif args.command=="pipeline":pipeline(args.out)
    else:plot(args.data_dir,args.registry,args.main_package_receipt,args.catalog,args.calibration,args.evaluation,args.out)


if __name__=="__main__":main()
