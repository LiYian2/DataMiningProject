"""Gated twelve-cell prior comparison, reusing frozen predictors and evaluators.

No command submits jobs. Freeze writes a command plan; independent normal/test
workers can be scheduled with the existing per-GPU job wrapper.
"""
from __future__ import annotations

import argparse
import csv
from decimal import Decimal
import json
import math
from pathlib import Path
import subprocess
import sys
import traceback

import numpy as np

from . import inference_control as control
from . import secondary_control as selection
from .data import BASE_COLUMNS, load_manifest
from .evaluate import QUANTILES,calibrate_catalog,choose_primary_quantile,evaluate_catalog,write_csv


HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
VARIANTS=("none","physical","shuffled","generic")
SEEDS=(2021,3021,4021)
CHOICES=("best","terminal")
NORMAL=(("train1","calibration"),("train2","calibration"),("train3","evaluation"),("train4","evaluation"))
ATTACK=(("test1","evaluation"),("test2","evaluation"))
read,write,sha,require=control.read,control.write,control.sha,control.require


def source_files():
    names=set(control.SOURCE_NAMES)|set(selection.SOURCES)|{"secondary_inference.py","SECONDARY_INFERENCE.md"}
    return [HERE/name for name in sorted(names)]


def source_freeze():
    paths=source_files();relative=[str(path.relative_to(ROOT)) for path in paths]
    subprocess.run(["git","ls-files","--error-unmatch","--",*relative],cwd=ROOT,check=True,stdout=subprocess.DEVNULL)
    require(subprocess.run(["git","diff","--quiet","HEAD","--",*relative],cwd=ROOT).returncode==0,
            "Commit secondary inference source/protocol before its freeze")
    return control.hashes(paths)


def read_csv(path):
    with Path(path).open() as stream:return list(csv.DictReader(stream))


def grid(rows):
    expected={(variant,seed) for variant in VARIANTS for seed in SEEDS}
    require(len(rows)==12 and {(row["variant"],row["seed"]) for row in rows}==expected,
            "Exactly physical/shuffled/generic/none × three seeds are required")
    require(len({row["id"] for row in rows})==12,"Duplicate secondary candidate ID")


def modes(length):return ("offline",f"R128",f"R{length}")


def data_guards(data_dir,records,*,labels=False):
    data_dir=Path(data_dir);manifest=load_manifest(data_dir)
    names=[f"{record}/{name}" for record in records for name in ("B.npy","timestamps.npy")]
    if labels:names += ["events.csv",*[f"{record}/labels.npy" for record in ("test1","test2")]]
    values={str((data_dir/name).resolve()):manifest["array_sha256"][name] for name in names}
    control.check_hashes(values)
    return values


def candidate(package,identifier,choice):
    rows=read(Path(package)/f"catalog-{choice}.json")["candidates"]
    selected=[row for row in rows if row["id"]==identifier]
    require(len(selected)==1,"Unknown secondary candidate")
    return selected[0]


def unique_candidates(package):
    rows={}
    for choice in CHOICES:
        for row in read(Path(package)/f"catalog-{choice}.json")["candidates"]:
            rows.setdefault((row["id"],row["checkpoint_sha256"]),row)
    return list(rows.values())


def worker_dir(package,row,stage):
    return Path(package)/stage/row["id"]/row["checkpoint_sha256"][:16]


def validate_fit(folder,variant,seed,common):
    folder=Path(folder);fit=read(folder/"fit.json");status=read(folder/"status.json");history=read(folder/"history.json")
    require(status.get("status")=="COMPLETED" and fit["normal_only"] and not fit["attack_arrays_read"],"Incomplete/non-normal fit")
    for key,value in dict(input="B",mask="frequency",access="ordinary",seed=seed,length=common["length"],updates=common["updates"]).items():
        require(fit[key]==value,f"Secondary fit differs: {key}")
    require(fit["contract"]["data_manifest_sha256"]==common["data_manifest_sha256"] and
            fit["contract"]["batch_size"]==common["batch_size"],"Secondary data/batch differs")
    require([row["update"] for row in history]==list(range(200,common["updates"]+1,200)),"Incomplete normal checkpoint history")
    require(all(math.isfinite(row["validation_mse"]) for row in history),"Nonfinite validation history")
    best=min(history,key=lambda row:(row["validation_mse"],row["update"]))
    require(best["update"]==fit["best_update"] and best["validation_mse"]==fit["best_validation_mse"],"Best checkpoint choice differs")
    if variant!="none":require(fit["prior"]["variant"]==variant and fit["family"]=="physical","Prior variant differs")
    products=control.hashes([folder/name for name in ("fit.json","status.json","history.json","config.json","steps.jsonl")])
    checkpoints={}
    for choice,prefix,update in (("best","best",best["update"]),("terminal","final",common["updates"])):
        path=folder/fit[f"{prefix}_checkpoint"]
        require(path.name==f"checkpoint_{update:06d}.pt" and sha(path)==fit[f"{prefix}_checkpoint_sha256"],"Selected/terminal checkpoint differs")
        products[str(path.resolve())]=sha(path)
        checkpoints[choice]=dict(path=str(path.resolve()),sha256=sha(path),update=update,
            validation_mse=next(row["validation_mse"] for row in history if row["update"]==update))
    return fit,checkpoints,products


def reuse_main(row,choice,gate,common):
    """Adopt already evaluated no-prior arrays by exact checkpoint identity."""
    members={str(Path(item["path"]).resolve()):item["sha256"] for item in gate["artifacts"]}
    matches=[]
    for name in sorted(members):
        if Path(name).name!=f"catalog-{choice}.json":continue
        catalog=read(name)
        if catalog.get("checkpoint_choice")!=choice or catalog.get("length")!=common["length"]:continue
        matches += [entry for entry in catalog["candidates"] if all(entry.get(key)==value for key,value in
            dict(family="main",input="B",mask="frequency",access="ordinary",seed=row["seed"],checkpoint_choice=choice,checkpoint_sha256=row["checkpoint_sha256"]).items())]
    require(matches,"Completed main package lacks the exact no-prior checkpoint/catalog")
    selected=min(matches,key=lambda item:item["prediction_dir"])
    folder=Path(selected["prediction_dir"]).resolve();products={"normal":{},"attack":{}}
    for phase,pairs in (("normal",NORMAL),("attack",ATTACK)):
        for record,split in pairs:
            anchor=folder/f"{record}_{split}_prediction_manifest.json"
            require(str(anchor) in members and sha(anchor)==members[str(anchor)],"Reused main prediction manifest is not authenticated")
            receipt=read(anchor);contract=receipt["contract"]
            require(receipt.get("status")=="COMPLETED" and receipt.get("label_arrays_read") is False,"Reused main prediction incomplete")
            for key,value in dict(record=record,split=split,input="B",mask="frequency",access="ordinary",seed=row["seed"],
                                  checkpoint_sha256=row["checkpoint_sha256"],length=common["length"],draws=common["draws"],
                                  data_manifest_sha256=common["data_manifest_sha256"]).items():
                require(contract[key]==value,f"Reused prediction contract differs: {key}")
            require({item["mode"] for item in receipt["artifacts"]}==set(modes(common["length"])) and len(receipt["artifacts"])==3,
                    "Reused no-prior prediction modes differ")
            products[phase][str(anchor)]=sha(anchor)
            for item in receipt["artifacts"]:
                path=folder/f"{record}_{split}_{item['mode']}.npz"
                require(item["path"]==path.name and members.get(str(path))==item["sha256"]==sha(path),"Reused array differs from main package")
                products[phase][str(path)]=item["sha256"]
    return str(folder),products


def freeze(package,data_dir,main_receipt):
    package,data_dir=Path(package).resolve(),Path(data_dir).resolve()
    require(not package.exists(),"Secondary package exists; preserve its freeze")
    gate=selection.package_barrier(main_receipt)
    audit=selection.formal_audit()  # Reauthenticates all nine completed priors and three main references.
    policy=read(selection.SELECTION/"freeze.json");common=policy["common"]
    require(sha(data_dir/"manifest.json")==common["data_manifest_sha256"],"Secondary prepared identity differs")
    require(sha(main_receipt)==read(selection.SELECTION/"main-gate.json")["main_package"]["sha256"],"Secondary and main gates differ")
    sources=source_freeze();inputs=control.hashes([data_dir/"manifest.json",selection.SELECTION/"freeze.json",selection.SELECTION/"formal-audit.json"])
    rows=[dict(variant=row["variant"],seed=row["seed"],path=row["path"]) for row in audit["fits"]]
    rows += [dict(variant="none",seed=row["fit"]["seed"],path=row["path"]) for row in audit["unpenalized_references"]]
    for row in rows:row["id"]=f"prior-{row['variant']}-{row['seed']}"
    grid(rows);package.mkdir(parents=True)
    catalogs={choice:[] for choice in CHOICES};reused={};fit_rows=[]
    for row in sorted(rows,key=lambda item:(item["seed"],VARIANTS.index(item["variant"]))):
        fit,checkpoints,products=validate_fit(row["path"],row["variant"],row["seed"],common);inputs.update(products)
        fit_rows.append(dict(**row,strength=0. if row["variant"]=="none" else fit["prior"]["strength"],checkpoints=checkpoints,
                             fit_sha256=sha(Path(row["path"])/"fit.json")))
        for choice,checkpoint in checkpoints.items():
            entry=dict(id=row["id"],variant=row["variant"],family="physical",input="B",mask="frequency",access="ordinary",seed=row["seed"],
                checkpoint_choice=choice,checkpoint=checkpoint["path"],checkpoint_sha256=checkpoint["sha256"],
                normal_validation_mse=checkpoint["validation_mse"],fit_dir=row["path"],
                prediction_dir=str(package/"predictions"/row["id"]/checkpoint["sha256"][:16]))
            if row["variant"]=="none":
                entry["prediction_dir"],products=reuse_main(entry,choice,gate,common)
                reused[f"{row['id']}/{checkpoint['sha256']}"]=products
            catalogs[choice].append(entry)
    catalog_hashes={}
    for choice,entries in catalogs.items():
        path=package/f"catalog-{choice}.json";write(path,dict(length=common["length"],checkpoint_choice=choice,candidates=entries),once=True)
        catalog_hashes[str(path)]=sha(path)
    result=dict(status="FROZEN",common=common,data_dir=str(data_dir),package_dir=str(package),main_package=gate,
        source_sha256=sources,input_sha256=inputs,catalog_sha256=catalog_hashes,fits=fit_rows,reused_predictions=reused,
        formal_density_labels=audit["realized_density_by_seed"],edge_design=policy["edge_design"],new_fits=9,reused_main_fits=3,
        normal_pilot_selection=dict(physical=policy["physical_selection"],generic=policy["generic_selection"]),
        family_convention="all twelve physical; variant identified by immutable candidate ID",attack_inference_authorized=False)
    write(package/"checkpoint_freeze.json",result,once=True)
    plan=[]
    for entry in unique_candidates(package):
        for stage in ("normal",) if entry["variant"]=="none" else ("normal","attack"):
            plan.append(dict(stage=stage,id=entry["id"],checkpoint_choice=entry["checkpoint_choice"],
                command=[sys.executable,"-B","-m","experiments.redesign20261118.secondary_inference",stage,
                         "--package-dir",str(package),"--candidate",entry["id"],"--choice",entry["checkpoint_choice"],"--device","cuda:0"],
                prerequisite="checkpoint_freeze.json" if stage=="normal" else "attack_freeze.json"))
    write(package/"worker_plan.json",dict(jobs=plan,submissions_made=False),once=True)
    return result


def load_package(package):
    package=Path(package).resolve();frozen=read(package/"checkpoint_freeze.json")
    require(frozen["status"]=="FROZEN" and frozen["package_dir"]==str(package),"Invalid secondary package")
    grid(frozen["fits"])
    require(selection.package_barrier(frozen["main_package"]["path"])==frozen["main_package"],"Completed main package changed")
    control.check_hashes(frozen["source_sha256"]);control.check_hashes(frozen["input_sha256"]);control.check_hashes(frozen["catalog_sha256"])
    return frozen


def graph_summary(record_matrices):
    require(set(record_matrices)=={"train1","train2"},"Both normal validation runs required")
    matrices={record:np.asarray(value,dtype=np.float64) for record,value in record_matrices.items()}
    require(all(value.shape==(29,29) and np.isfinite(value).all() and np.all((value>=0)&(value<=1)) for value in matrices.values()),"Invalid expected graph")
    for value in matrices.values():np.fill_diagonal(value,1.)
    matrix=np.mean(list(matrices.values()),axis=0);off=~np.eye(29,dtype=bool)
    return dict(expected_keep_matrix=matrix.tolist(),by_record_expected_keep_matrix={record:value.tolist() for record,value in matrices.items()},
        expected_offdiagonal_density=float(matrix[off].mean()),by_record_density={record:float(value[off].mean()) for record,value in matrices.items()},
        expected_row_degree=matrix.sum(1).tolist(),expected_row_offdiagonal_degree=(matrix.sum(1)-1).tolist(),
        columns=list(BASE_COLUMNS),offdiagonal_edges=812,diagonal="fixed one",averaging="equal run; within run equal fixed validation windows and frequency patches",
        interpretation="Expected keep probabilities, not causal graph recovery")


def normal_graph(frozen,row,device):
    import torch
    from .inference import load_model
    from .train import normal_data,validation_windows,batch_windows
    torch.set_num_threads(2)
    inputs=data_guards(frozen["data_dir"],("train1","train2"))
    model,payload=load_model(row["checkpoint"],device);model.eval();cfg=model.config
    require(cfg.n_vars==29 and cfg.access=="ordinary" and cfg.mask_mode=="frequency","Prior graph identity differs")
    require(payload["contract"]["data_manifest_sha256"]==frozen["common"]["data_manifest_sha256"],"Graph data differs")
    manifest,arrays,timestamps,_=normal_data(frozen["data_dir"],"B")
    windows=validation_windows(manifest,cfg.seq_len)
    totals={record:np.zeros((29,29),dtype=np.float64) for record in ("train1","train2")};counts=dict.fromkeys(totals,0)
    with torch.inference_mode():
        for start in range(0,len(windows),32):
            subset=windows[start:start+32];values,_=batch_windows(arrays,timestamps,subset,cfg.seq_len)
            normalized,_,_=model.normalize(torch.from_numpy(values).to(device),None)
            z=torch.fft.fft(normalized.transpose(1,2))
            real=z.real.unfold(-1,cfg.patch_size,cfg.patch_stride).transpose(1,2)
            imag=z.imag.unfold(-1,cfg.patch_size,cfg.patch_stride).transpose(1,2)
            probabilities=(2*model.mask_generator.generator(torch.cat((real,imag),-1))).sigmoid().double().mean(1).cpu().numpy()
            for (record,_),value in zip(subset,probabilities):totals[record]+=value;counts[record]+=1
    require(all(counts.values()),"Normal graph misses a validation run")
    result=graph_summary({record:total/counts[record] for record,total in totals.items()})
    return dict(status="COMPLETED",normal_only=True,checkpoint_sha256=row["checkpoint_sha256"],input_sha256=inputs,
                validation_windows_by_record=counts,normal_validation_mse=row["normal_validation_mse"],**result)


def prediction_products(frozen,row,pairs,freeze_path):
    result={};folder=Path(row["prediction_dir"])
    for record,split in pairs:
        anchor=folder/f"{record}_{split}_prediction_manifest.json";receipt=read(anchor)
        require(receipt.get("status")=="COMPLETED" and receipt.get("label_arrays_read") is False,"Prior prediction unfinished")
        contract=receipt["contract"]
        for key,value in dict(record=record,split=split,checkpoint_sha256=row["checkpoint_sha256"],seed=row["seed"],input="B",mask="frequency",access="ordinary",
                              length=frozen["common"]["length"],draws=frozen["common"]["draws"],freeze_sha256=sha(freeze_path),
                              data_manifest_sha256=frozen["common"]["data_manifest_sha256"]).items():
            require(contract[key]==value,f"Prior prediction contract differs: {key}")
        manifest=load_manifest(frozen["data_dir"])
        require(contract["input_sha256"]=={f"{record}/{name}":manifest["array_sha256"][f"{record}/{name}"] for name in ("B.npy","timestamps.npy")},"Prior input bytes differ")
        require(receipt["diagnostics"]["R_equals_L_replay"]["exact_on_common_support"] is True,"Prior R=L replay failed")
        require(len(receipt["artifacts"])==3 and {item["mode"] for item in receipt["artifacts"]}==set(modes(frozen["common"]["length"])),"Prior prediction mode missing")
        result[str(anchor)]=sha(anchor)
        for item in receipt["artifacts"]:
            path=folder/f"{record}_{split}_{item['mode']}.npz"
            require(item["path"]==path.name,"Invalid prior prediction path")
            result[str(path)]=item["sha256"]
    control.check_hashes(result);return result


def predict(frozen,row,pairs,freeze_path,device):
    data_guards(frozen["data_dir"],[record for record,_ in pairs])
    for record,split in pairs:
        command=[sys.executable,"-B","-m","experiments.redesign20261118.predict","--data-dir",frozen["data_dir"],
            "--checkpoint",row["checkpoint"],"--record",record,"--split",split,"--out",row["prediction_dir"],
            "--draws",str(frozen["common"]["draws"]),"--batch-size",str(frozen["common"]["batch_size"]),
            "--window-batch-size",str(frozen["common"]["batch_size"]),"--periods","128",str(frozen["common"]["length"]),
            "--threads","2","--device",device,"--freeze",str(freeze_path)]
        subprocess.run(command,cwd=ROOT,check=True)
    return prediction_products(frozen,row,pairs,freeze_path)


def reusable(frozen,row,phase):
    values=frozen["reused_predictions"][f"{row['id']}/{row['checkpoint_sha256']}"][phase]
    control.check_hashes(values);return values


def worker_receipt(package,frozen,row,stage):
    path=worker_dir(package,row,stage)/"receipt.json";receipt=read(path)
    require(receipt.get("status")=="COMPLETED" and receipt["checkpoint_sha256"]==row["checkpoint_sha256"] and
            receipt["checkpoint_freeze_sha256"]==sha(Path(package)/"checkpoint_freeze.json"),f"Secondary {stage} incomplete or changed")
    control.check_hashes(receipt["artifacts"])
    if stage=="normal":
        require(receipt.get("normal_only") is True and receipt.get("attack_predictions_read") is False,"Normal worker used attacks")
        graph_path=worker_dir(package,row,"normal")/"graph.json";graph=read(graph_path)
        require(graph.get("status")=="COMPLETED" and graph.get("normal_only") is True and
                graph["checkpoint_sha256"]==row["checkpoint_sha256"],"Normal graph diagnostic incomplete")
        expected={str(graph_path):sha(graph_path)}
        expected.update(reusable(frozen,row,"normal") if row["variant"]=="none" else
                        prediction_products(frozen,row,NORMAL,Path(package)/"checkpoint_freeze.json"))
    else:
        require(receipt.get("label_arrays_read") is False and receipt["attack_freeze_sha256"]==sha(Path(package)/"attack_freeze.json"),
                "Attack worker label/barrier contract differs")
        expected=prediction_products(frozen,row,ATTACK,Path(package)/"attack_freeze.json")
    require(receipt["artifacts"]==expected,"Secondary worker artifact set is incomplete")
    return {str(path):sha(path),**receipt["artifacts"]}


def run_normal(package,identifier,choice,device):
    package=Path(package).resolve();frozen=load_package(package);row=candidate(package,identifier,choice)
    folder=worker_dir(package,row,"normal")
    if (folder/"receipt.json").exists():return worker_receipt(package,frozen,row,"normal")
    folder.mkdir(parents=True,exist_ok=False);status=folder/"status.json";write(status,dict(status="RUNNING"))
    try:
        graph=normal_graph(frozen,row,device)
        fit=read(Path(row["fit_dir"])/"fit.json")
        if row["variant"]!="none" and row["checkpoint_sha256"]==fit["best_checkpoint_sha256"]:
            require(abs(graph["expected_offdiagonal_density"]-fit["validation_density"]["expected_offdiagonal_density"])<=1e-8,
                    "Expected graph density differs from the prior's normal fit receipt")
        write(folder/"graph.json",graph,once=True)
        products=control.hashes([folder/"graph.json"])
        products.update(reusable(frozen,row,"normal") if row["variant"]=="none" else predict(frozen,row,NORMAL,package/"checkpoint_freeze.json",device))
        receipt=dict(status="COMPLETED",normal_only=True,checkpoint_sha256=row["checkpoint_sha256"],
            checkpoint_freeze_sha256=sha(package/"checkpoint_freeze.json"),artifacts=products,attack_predictions_read=False)
        write(folder/"receipt.json",receipt,once=True);write(status,dict(status="COMPLETED"));return receipt
    except BaseException:
        write(status,dict(status="FAILED",traceback=traceback.format_exc()));raise


def normal_barrier(package,frozen):
    products={}
    for row in unique_candidates(package):products.update(worker_receipt(package,frozen,row,"normal"))
    return products


def calibrate(package):
    package=Path(package).resolve();frozen=load_package(package);products=normal_barrier(package,frozen)
    for choice in CHOICES:
        catalog=package/f"catalog-{choice}.json";path=package/f"calibration-{choice}.json"
        if not path.exists():calibrate_catalog(frozen["data_dir"],catalog,path)
        saved=read(path)
        require(saved["catalog_sha256"]==sha(catalog) and saved["data_manifest_sha256"]==frozen["common"]["data_manifest_sha256"] and
                saved["attack_performance_read"] is False,"Prior calibration identity differs")
        require(set(saved["candidates"])=={row["id"] for row in read(catalog)["candidates"]},"Prior calibration incomplete")
        counts=[]
        for row in read(catalog)["candidates"]:
            item=saved["candidates"][row["id"]]
            expected={str(Path(row["prediction_dir"])/f"{record}_calibration_{mode}.npz"):
                products[str(Path(row["prediction_dir"])/f"{record}_calibration_{mode}.npz")]
                for record in ("train1","train2") for mode in modes(frozen["common"]["length"])}
            require(item["input_sha256"]==expected and math.isfinite(item["point_threshold"]),"Prior calibration input/threshold differs")
            require(set(item["reports"])=={"128",str(frozen["common"]["length"])},"Prior calibration cadence missing")
            for diagnostic in item["reports"].values():
                require(diagnostic["complete_reports"]>0 and {point["quantile"] for point in diagnostic["operating_points"]}==set(QUANTILES),
                        "Prior complete-report calibration grid missing")
                counts.append(diagnostic["complete_reports"])
        require(saved["primary"]==choose_primary_quantile(counts),"Prior common supported quantile differs")
        products[str(path)]=sha(path)
    result=dict(status="COMPLETED",normal_only=True,checkpoint_freeze_sha256=sha(package/"checkpoint_freeze.json"),artifacts=products)
    write(package/"calibration_receipt.json",result,once=True);return result


def freeze_attacks(package):
    package=Path(package).resolve();frozen=load_package(package);normal=normal_barrier(package,frozen)
    calibration=read(package/"calibration_receipt.json")
    require(calibration["status"]=="COMPLETED" and calibration["checkpoint_freeze_sha256"]==sha(package/"checkpoint_freeze.json"),"Prior normal calibration incomplete")
    control.check_hashes(calibration["artifacts"])
    normal.update(calibration["artifacts"]);normal[str(package/"calibration_receipt.json")]=sha(package/"calibration_receipt.json")
    result=dict(allow_attack_evaluation=True,data_manifest_sha256=frozen["common"]["data_manifest_sha256"],
        checkpoint_freeze_sha256=sha(package/"checkpoint_freeze.json"),eligible_checkpoint_sha256=sorted({row["checkpoint_sha256"] for row in unique_candidates(package)}),
        normal_artifact_sha256=normal,all_twelve_cells_both_choices_normal_frozen=True,
        catalog_calibration_sha256={choice:dict(catalog_sha256=sha(package/f"catalog-{choice}.json"),
            calibration_sha256=sha(package/f"calibration-{choice}.json")) for choice in CHOICES})
    write(package/"attack_freeze.json",result,once=True)
    for choice,identity in result["catalog_calibration_sha256"].items():
        write(package/f"evaluation-freeze-{choice}.json",dict(allow_attack_evaluation=True,
            data_manifest_sha256=result["data_manifest_sha256"],**identity),once=True)
    return result


def attack_barrier(package,frozen):
    path=Path(package)/"attack_freeze.json";require(path.exists(),"Prior attacks require explicit freeze-attacks")
    saved=read(path)
    require(saved.get("allow_attack_evaluation") is True and saved["checkpoint_freeze_sha256"]==sha(Path(package)/"checkpoint_freeze.json") and
            saved["all_twelve_cells_both_choices_normal_frozen"] is True,"Prior attack barrier differs")
    require(set(saved["catalog_calibration_sha256"])==set(CHOICES) and
            set(saved["eligible_checkpoint_sha256"])=={row["checkpoint_sha256"] for row in unique_candidates(package)},
            "Prior attack barrier omits a checkpoint or choice")
    control.check_hashes(saved["normal_artifact_sha256"])
    for choice,identity in saved["catalog_calibration_sha256"].items():
        require(identity==dict(catalog_sha256=sha(Path(package)/f"catalog-{choice}.json"),calibration_sha256=sha(Path(package)/f"calibration-{choice}.json")),"Prior catalog/calibration changed")
    return saved


def run_attack(package,identifier,choice,device):
    package=Path(package).resolve();frozen=load_package(package);attack_barrier(package,frozen);row=candidate(package,identifier,choice)
    if row["variant"]=="none":return reusable(frozen,row,"attack")
    folder=worker_dir(package,row,"attack")
    if (folder/"receipt.json").exists():return worker_receipt(package,frozen,row,"attack")
    folder.mkdir(parents=True,exist_ok=False);status=folder/"status.json";write(status,dict(status="RUNNING"))
    try:
        products=predict(frozen,row,ATTACK,package/"attack_freeze.json",device)
        receipt=dict(status="COMPLETED",checkpoint_sha256=row["checkpoint_sha256"],checkpoint_freeze_sha256=sha(package/"checkpoint_freeze.json"),
            attack_freeze_sha256=sha(package/"attack_freeze.json"),artifacts=products,label_arrays_read=False)
        write(folder/"receipt.json",receipt,once=True);write(status,dict(status="COMPLETED"));return receipt
    except BaseException:
        write(status,dict(status="FAILED",traceback=traceback.format_exc()));raise


def attack_products(package,frozen):
    products={}
    for row in unique_candidates(package):
        if row["variant"]=="none":products.update(reusable(frozen,row,"attack"))
        else:
            products.update(worker_receipt(package,frozen,row,"attack"))
            receipt=read(worker_dir(package,row,"attack")/"receipt.json")
            require(receipt["attack_freeze_sha256"]==sha(Path(package)/"attack_freeze.json") and receipt["label_arrays_read"] is False,"Prior attack receipt barrier differs")
    return products


def evaluate(package,choice):
    package=Path(package).resolve();frozen=load_package(package);attack_barrier(package,frozen)
    products=attack_products(package,frozen)  # All best+terminal prior predictions before any labels.
    products.update(data_guards(frozen["data_dir"],("train3","train4","test1","test2"),labels=True))
    output=package/f"evaluation-{choice}";catalog=package/f"catalog-{choice}.json";calibration=package/f"calibration-{choice}.json";barrier=package/f"evaluation-freeze-{choice}.json"
    anchor=package/f"evaluation-receipt-{choice}.json"
    if anchor.exists():
        previous=read(anchor)
        require(previous["status"]=="COMPLETED" and previous["checkpoint_choice"]==choice and previous["attack_freeze_sha256"]==sha(package/"attack_freeze.json"),
                "Prior evaluation receipt belongs to another choice/barrier")
        control.check_hashes(previous["artifacts"]);return previous
    require(not output.exists(),"Incomplete prior evaluation output exists; preserve and diagnose it")
    evaluate_catalog(frozen["data_dir"],catalog,calibration,barrier,output)
    receipt=read(output/"evaluation_receipt.json")
    require(receipt["expected_events"]==52 and receipt["expected_eligible_events"]==13,"Prior event population differs")
    products.update({str(output/f"{name}.csv"):value for name,value in receipt["table_sha256"].items()})
    products[str(output/"evaluation_receipt.json")]=sha(output/"evaluation_receipt.json")
    control.check_hashes(products)
    result=dict(status="COMPLETED",checkpoint_choice=choice,attack_freeze_sha256=sha(package/"attack_freeze.json"),
        all_predictions_precede_label_load=True,artifacts=products)
    write(anchor,result,once=True);return result


def paired_rows(rows,identity,metrics):
    """Pair each seed/record/choice before summarizing; retain adverse/zero values."""
    groups={}
    for row in rows:
        group=groups.setdefault(tuple(row[key] for key in identity),{})
        require(row["variant"] not in group,"Duplicate prior contrast cell")
        group[row["variant"]]=row
    results=[]
    for key,group in groups.items():
        require(set(group)==set(VARIANTS),"Incomplete prior contrast cell")
        for comparator in ("none","shuffled","generic"):
            for metric in metrics:
                a,b=group["physical"].get(metric),group[comparator].get(metric)
                if a in (None,"") and b in (None,""):continue
                require(a not in (None,"") and b not in (None,""),"Asymmetric missing prior metric")
                results.append(dict(zip(identity,key),contrast=f"physical_minus_{comparator}",metric=metric,value=float(a)-float(b)))
    return results


def summarize_rows(rows,keys):
    groups={}
    for row in rows:groups.setdefault(tuple(row[key] for key in keys),[]).append(row)
    results=[]
    for key,group in groups.items():
        require(len(group)==3 and {int(row["seed"]) for row in group}==set(SEEDS),"Three paired seeds required")
        values=np.array([row["value"] for row in group],dtype=float)
        require(np.isfinite(values).all(),"Invalid prior contrast")
        results.append(dict(zip(keys,key),mean=float(values.mean()),sample_sd=float(values.std(ddof=1)),
            positive=int((values>0).sum()),zero=int((values==0).sum()),negative=int((values<0).sum())))
    return results


def summarize(package):
    package=Path(package).resolve();frozen=load_package(package);attack_barrier(package,frozen)
    output=package/"summary";require(not output.exists(),"Prior summary exists; preserve it")
    inputs={};points=[];reports=[];events=[];normal=[];edges=[];gradient_rows=[]
    penalty_masks,_=selection.design()
    for choice in CHOICES:
        proof=read(package/f"evaluation-receipt-{choice}.json")
        require(proof["status"]=="COMPLETED" and proof["checkpoint_choice"]==choice and
                proof["attack_freeze_sha256"]==sha(package/"attack_freeze.json"),"Prior evaluation incomplete or changed")
        control.check_hashes(proof["artifacts"]);inputs.update(proof["artifacts"])
        catalog=read(package/f"catalog-{choice}.json");lookup={row["id"]:row for row in catalog["candidates"]};grid(list(lookup.values()))
        current=read_csv(package/f"evaluation-{choice}"/"point_metrics.csv")
        require(len(current)==48 and {(row["id"],row["record"]) for row in current}=={(key,record) for key in lookup for record in ("train3","train4","test1","test2")},"Incomplete prior point matrix")
        for name,target in (("point_metrics",points),("report_metrics",reports),("offline_events",events)):
            for row in read_csv(package/f"evaluation-{choice}"/f"{name}.csv"):
                target.append(dict(row,variant=lookup[row["id"]]["variant"],checkpoint_choice=choice,seed=int(row["seed"])))
        matrices={}
        for row in lookup.values():
            path=worker_dir(package,row,"normal")/"graph.json";graph=read(path);inputs[str(path)]=sha(path)
            matrices[row["variant"],row["seed"]]=np.array(graph["expected_keep_matrix"])
            density_label=next(item for item in frozen["formal_density_labels"] if item["seed"]==row["seed"])["label"]
            normal.append(dict(checkpoint_choice=choice,id=row["id"],variant=row["variant"],seed=row["seed"],
                validation_mse=row["normal_validation_mse"],expected_offdiagonal_density=graph["expected_offdiagonal_density"],
                row_degree_min=min(graph["expected_row_degree"]),row_degree_max=max(graph["expected_row_degree"]),
                formal_best_control_label=density_label,graph_path=str(path)))
        for seed in SEEDS:
            for comparator in ("none","shuffled","generic"):
                delta=matrices["physical",seed]-matrices[comparator,seed]
                for i,source in enumerate(BASE_COLUMNS):
                    for j,target in enumerate(BASE_COLUMNS):
                        if i!=j:edges.append(dict(checkpoint_choice=choice,seed=seed,contrast=f"physical_minus_{comparator}",
                            query=source,key=target,expected_keep_difference=float(delta[i,j]),
                            physical_penalized=bool(penalty_masks["physical"][i,j]),shuffled_penalized=bool(penalty_masks["shuffled"][i,j]),
                            generic_penalized=bool(penalty_masks["generic"][i,j])))
    # Exact graph density is re-evaluated separately for best and terminal choices.
    for row in normal:
        same={item["variant"]:item for item in normal if item["seed"]==row["seed"] and item["checkpoint_choice"]==row["checkpoint_choice"]}
        mismatch=abs(Decimal(str(same["physical"]["expected_offdiagonal_density"]))-Decimal(str(same["generic"]["expected_offdiagonal_density"])))
        matched=mismatch<=Decimal("0.005")
        row.update(actual_density_mismatch=float(mismatch),density_matched=matched,
                   density_control_label="density-matched generic sparsity" if matched else "closest tested generic sparsity, density unmatched")
    for row in frozen["fits"]:
        path=Path(row["path"])/"steps.jsonl";inputs[str(path)]=sha(path)
        values=[json.loads(line) for line in path.read_text().splitlines() if line]
        for metric in ("prior_gradient_norm","mask_gradient_norm","off_diagonal_density","row_degree_min","row_degree_mean","row_degree_max","across_patch_mask_std"):
            sampled=[item[metric] for item in values if metric in item]
            if sampled:gradient_rows.append(dict(id=row["id"],variant=row["variant"],seed=row["seed"],metric=metric,
                recorded_updates=len(sampled),minimum=float(np.min(sampled)),median=float(np.median(sampled)),maximum=float(np.max(sampled))))
    point_contrasts=paired_rows(points,("checkpoint_choice","seed","record"),("ap","f1","normal_fpr","detected","timely"))
    for choice in CHOICES:
        for seed in SEEDS:
            for comparator in ("none","shuffled","generic"):
                own=[row for row in point_contrasts if row["checkpoint_choice"]==choice and row["seed"]==seed and row["contrast"]==f"physical_minus_{comparator}" and row["metric"]=="ap" and row["record"] in ("test1","test2")]
                require(len(own)==2,"Both attack APs required")
                point_contrasts.append(dict(checkpoint_choice=choice,seed=seed,record="equal_record_mean",contrast=f"physical_minus_{comparator}",metric="ap",value=float(np.mean([row["value"] for row in own]))))
    report_keys=("checkpoint_choice","seed","record","cadence","threshold_kind","quantile","primary")
    require(len(reports)==2*12*4*2*6,"Incomplete prior report matrix")
    report_contrasts=paired_rows(reports,report_keys,("timely_events","new_episodes_per_normal_hour","held_alarm_normal_fraction","positive_report_fraction"))
    normal_contrasts=paired_rows(normal,("checkpoint_choice","seed"),("validation_mse","expected_offdiagonal_density"))
    event_groups={}
    for row in events:event_groups.setdefault((row["checkpoint_choice"],row["seed"],row["variant"],row["record"]),[]).append(row)
    require(len(event_groups)==2*12*2,"Incomplete prior event population")
    event_metrics=[]
    for (choice,seed,variant,record),group in event_groups.items():
        require(len(group)==(14 if record=="test1" else 38) and len({row["attack_id"] for row in group})==len(group),"Prior missed/duplicate event rows")
        event_metrics.append(dict(checkpoint_choice=choice,seed=seed,variant=variant,record=record,events=len(group),
            mean_event_coverage=float(np.mean([float(row["event_coverage"]) for row in group])),
            detected=sum(row["detected"] in (True,"True","true","1") for row in group),
            timely=sum(row["timely"] in (True,"True","true","1") for row in group)))
    for choice in CHOICES:
        for seed in SEEDS:
            for variant in VARIANTS:
                own=[row for row in event_metrics if row["checkpoint_choice"]==choice and row["seed"]==seed and row["variant"]==variant]
                require(len(own)==2,"Prior all52 requires both records")
                event_metrics.append(dict(checkpoint_choice=choice,seed=seed,variant=variant,record="all52",events=52,
                    mean_event_coverage=sum(row["mean_event_coverage"]*row["events"] for row in own)/52,
                    detected=sum(row["detected"] for row in own),timely=sum(row["timely"] for row in own)))
    event_contrasts=paired_rows(event_metrics,("checkpoint_choice","seed","record"),("mean_event_coverage","detected","timely"))
    choice_groups={}
    for row in points:choice_groups.setdefault((row["variant"],row["seed"],row["record"]),{})[row["checkpoint_choice"]]=row
    checkpoint_rows=[]
    for (variant,seed,record),group in choice_groups.items():
        require(set(group)==set(CHOICES),"Missing terminal/best sensitivity cell")
        for metric in ("ap","f1","normal_fpr","detected","timely"):
            if group["best"][metric]=="" and group["terminal"][metric]=="":continue
            checkpoint_rows.append(dict(variant=variant,seed=seed,record=record,metric=metric,
                value=float(group["terminal"][metric])-float(group["best"][metric]),contrast="terminal_minus_best"))
    output.mkdir()
    tables=dict(point_metrics=points,report_metrics=reports,offline_events=events,normal_diagnostics=normal,edge_differences=edges,
        training_diagnostics=gradient_rows,point_contrasts=point_contrasts,report_contrasts=report_contrasts,normal_contrasts=normal_contrasts,
        event_metrics=event_metrics,event_contrasts=event_contrasts,
        event_contrast_summary=summarize_rows(event_contrasts,("checkpoint_choice","record","contrast","metric")),
        point_contrast_summary=summarize_rows(point_contrasts,("checkpoint_choice","record","contrast","metric")),
        normal_contrast_summary=summarize_rows(normal_contrasts,("checkpoint_choice","contrast","metric")),
        report_contrast_summary=summarize_rows(report_contrasts,tuple(key for key in report_keys if key!="seed")+("contrast","metric")),
        checkpoint_sensitivity=checkpoint_rows,checkpoint_sensitivity_summary=summarize_rows(checkpoint_rows,("variant","record","metric","contrast")))
    for name,rows in tables.items():write_csv(output/f"{name}.csv",rows)
    if "normal_pilot_selection" in frozen:
        physical=frozen["normal_pilot_selection"]["physical"];generic=frozen["normal_pilot_selection"]["generic"]
        pilot_rows=[dict(variant="none",strength=0,validation_mse=physical["unpenalized_pilot"]["fit"]["best_validation_mse"],
                         expected_offdiagonal_density=None,selected=False)]
        for variant,selection_data,chosen in (("physical",physical,physical["selected_strength"]),("generic",generic,generic["selected"]["strength"])):
            pilot_rows += [dict(variant=variant,strength=row["strength"],validation_mse=row["validation_mse"],
                expected_offdiagonal_density=row["expected_offdiagonal_density"],selected=row["strength"]==chosen) for row in selection_data["candidates"]]
        write_csv(output/"normal_pilots.csv",pilot_rows)
    lines=["# Physical-prior comparison", "", "Nine new fits plus three exact-checkpoint main references; best and terminal remain separate.",
        "AP contrasts pair each seed/record, then average the two records equally. Sample SD describes three seeds; adverse and zero results remain included.", "",
        "| Checkpoint | Paired AP contrast | Mean | Sample SD | Positive / zero / negative |", "|---|---|---:|---:|---:|"]
    for row in tables["point_contrast_summary"]:
        if row["record"]=="equal_record_mean" and row["metric"]=="ap":
            lines.append(f"| {row['checkpoint_choice']} | {row['contrast']} | {row['mean']:.6f} | {row['sample_sd']:.6f} | {row['positive']} / {row['zero']} / {row['negative']} |")
    lines += ["", "The CSVs retain all 52 events, normal burden, all report operating points, normal MSE, density and expected row degrees. The density-match label is recomputed per seed and checkpoint choice; an unmatched generic control is not relabeled as matched.",
        "", "Expected edge differences include all 812 off-diagonal edges, with explicit physical/shuffled/generic penalty membership. Unknown-node and cross-loop exemptions can change indirectly. These diagnostics do not establish causal graph recovery."]
    (output/"RESULTS.md").write_text("\n".join(lines)+"\n")
    result=dict(status="COMPLETED",new_fits=9,reused_no_prior_fits=3,choices=list(CHOICES),source_sha256=frozen["source_sha256"],
        checkpoint_freeze_sha256=sha(package/"checkpoint_freeze.json"),main_package=frozen["main_package"],input_sha256=inputs,
        artifacts=control.artifact_rows(control.hashes([path for path in output.iterdir() if path.is_file()])),no_adverse_or_null_results_dropped=True,
        graph_interpretation="Paired expected probability differences; no causal recovery claim")
    write(output/"receipt.json",result,once=True);return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("freeze","normal","calibrate","freeze-attacks","attack","evaluate","summarize"))
    parser.add_argument("--package-dir",type=Path,required=True);parser.add_argument("--data-dir",type=Path)
    parser.add_argument("--main-package-receipt",type=Path);parser.add_argument("--candidate")
    parser.add_argument("--choice",choices=CHOICES,default="best");parser.add_argument("--device",default="cuda:0")
    args=parser.parse_args()
    if args.stage=="freeze":
        require(args.data_dir is not None and args.main_package_receipt is not None,"Freeze requires prepared data and completed main receipt")
        result=freeze(args.package_dir,args.data_dir,args.main_package_receipt)
    elif args.stage in ("normal","attack"):
        require(args.candidate is not None,"Worker requires --candidate")
        result=(run_normal if args.stage=="normal" else run_attack)(args.package_dir,args.candidate,args.choice,args.device)
    elif args.stage=="evaluate":result=evaluate(args.package_dir,args.choice)
    else:result={"calibrate":calibrate,"freeze-attacks":freeze_attacks,"summarize":summarize}[args.stage](args.package_dir)
    print(json.dumps(dict(stage=args.stage,status=result.get("status","COMPLETED"))))


if __name__=="__main__":main()
