"""Train and assess the five HAI extensions against the frozen November study."""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
from statistics import mean, stdev

import numpy as np
import torch
from experiments.redesign20261118 import train, evaluate, predict, model as core, data
from .hai_data import OUT, PREP, R, WIDTH, L, Windows, metadata, prepare_wide, verified_array
from .hai_model import operators, network

SEEDS=(2021,3021,4021)
CELLS=[(kind,view,mask,seed)
       for kind,views,masks in (
           ("revin_off",("B","controller"),("frequency",)),("ci",("B",),("frequency",)),
           ("cd",("B","controller"),("frequency",)),("released",("copy","controller"),("frequency",)),
           ("wide",("wide","widecopy"),("frequency","shared")),("donor",("donor",),("frequency","shared")))
       for view in views for mask in masks for seed in SEEDS]
STUDY={"-".join(map(str,cell)):cell for cell in CELLS}
MOD="experiments.optional20261118.hai_run"
HERE=Path(__file__).resolve().parent
def read(path):
    return json.loads(path.read_text())
def save(path,d):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(".tmp")
    tmp.write_text(json.dumps(d,indent=2,allow_nan=False)+"\n")
    tmp.replace(path)
def digest(path): return data.sha256(path)
def sources():
    paths=[*(HERE/n for n in ("hai_run.py","hai_data.py","hai_model.py","hai_queue.py","HAI_PROTOCOL.md")),
           *(train.HERE/n for n in ("model.py","train.py","data.py","inference.py","evaluate.py","predict.py","sampling_diagnostics.py"))]
    return {str(p):digest(p) for p in paths}
def initial_freeze():
    m=metadata()
    anchor=R/"enhancement-v1/enhancement-package-receipt.json"
    assert digest(anchor)=="1b6a4793105c18e2c42b37721371acec2fee6c2c1d8d32615e820667bb5c3283"
    assert len(STUDY)==39 and len(m["targets"])==15
    path=OUT/"freeze.json"
    record=dict(cells=sorted(STUDY),sources=sources(),main_enhancement=digest(anchor),data=digest(PREP/"manifest.json"))
    if path.exists(): assert read(path)==record
    else: save(path,record)
def gate():
    f=read(OUT/"freeze.json")
    assert f["sources"]==sources() and f["cells"]==sorted(STUDY)
def job(stage,identity=None): return "opt-hai-"+stage+("-"+identity if identity else "")+"-v1"
def terminal(stage,identity=None):
    p=R/"jobs"/job(stage,identity)/"receipt.json"
    v=read(p)
    assert v["status"]=="COMPLETED" and v["exit_code"]==0, p

def fit(identity, smoke=False):
    kind,view,mask,seed=STUDY[identity]
    budget=2 if smoke else 8000
    device="cpu" if smoke else "cuda"
    output=OUT/("smoke" if smoke else "fits")/identity
    output.mkdir(parents=True,exist_ok=False)
    m=metadata()
    arrays={r:Windows(m,r,"fit",view) for r in ("train1","train2")}
    validations={r:Windows(m,r,"validation",view) for r in arrays} if view=="donor" else arrays
    ts={r:verified_array(m,r,"timestamps") for r in arrays}
    anchors=train.validation_windows(m,L)
    if smoke: anchors=[next(w for w in anchors if w[0]==r) for r in arrays]
    model=network(kind,view,mask,seed,WIDTH[view],device)
    opt=core.make_optimizer(model)
    mask_opt=None
    if kind=="released":
        opt=torch.optim.Adam([p for n,p in model.named_parameters() if not n.startswith("mask_generator.")],lr=.0001)
        mask_opt=torch.optim.Adam(model.mask_generator.parameters(),lr=.00001)
    best=float("inf"); best_step=0; audit=[]; epoch=-1; offset=0; windows=[]; mask_steps=0
    chain="0"*64
    initial=core.state_digest(model)
    with operators(kind,WIDTH[view]) as sample:
        for update in range(1,budget+1):
            if offset>=len(windows):
                epoch+=1; windows,phase=train.epoch_windows(m,L,seed,epoch); offset=0
            subset=windows[offset:offset+32]; offset+=len(subset)
            x,ids=train.batch_windows(arrays,ts,subset,L)
            chain=hashlib.sha256(bytes.fromhex(chain)+json.dumps(dict(epoch=epoch,phase=phase,windows=ids,targets=[-1]*len(ids),update=update),separators=(",",":")).encode()).hexdigest()
            noise=sample(seed,ids,[-1]*len(ids),update,stream="training",device=device,channel_ids=model.config.channel_ids)
            batch=torch.from_numpy(x).to(device)
            model.train(); opt.zero_grad(set_to_none=True)
            result=model(batch,gumbel_noise=noise,dropout_seed=core.stable_seed(seed,"dropout",update))
            mse=core.reconstruction_loss(result,batch)
            loss=mse+.005*result.dcl
            assert bool(torch.isfinite(loss))
            # Released code consumes earlier accumulated mask gradients before the current backward.
            if mask_opt is not None and math.ceil(offset/32)%max(1,min(math.ceil(len(windows)/32)//10,100))==0:
                mask_opt.step(); mask_opt.zero_grad(set_to_none=True); mask_steps+=1
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),float("inf"),error_if_nonfinite=True)
            opt.step()
            if update%200==0 or update==budget:
                val,by_record=train.validate(model,validations,ts,anchors,seed,32,8)
                assert np.isfinite(val)
                audit.append(dict(update=update,validation=val,by_record=by_record,training_loss=float(loss.detach()),mask_steps=mask_steps))
                state=dict(model=model.state_dict(),identity=identity,update=update,freeze_sha=digest(OUT/"freeze.json"))
                if val<best:
                    best=val;best_step=update;train.save_checkpoint(output/"best.pt",state)
                if update==budget: train.save_checkpoint(output/"terminal.pt",state)
                save(output/"history.json",audit)
    save(output/"receipt.json",dict(status="COMPLETED",identity=identity,normal_only=True,updates=budget,initial=initial,chain=chain,
        best_update=best_step,mask_steps=mask_steps,best_validation=best,history=digest(output/"history.json"),
        checkpoints={c:digest(output/(c+".pt")) for c in ("best","terminal")}))

def freeze_models():
    fits={}
    for i in STUDY:
        terminal("fit",i)
        p=OUT/"fits"/i/"receipt.json";v=read(p)
        assert v["updates"]==8000 and v["status"]=="COMPLETED" and v["identity"]==i
        for c,h in v["checkpoints"].items(): assert digest(p.parent/(c+".pt"))==h
        fits[i]=v["checkpoints"]
    for c in ("best","terminal"):
        rows=[dict(id=i,family=kind,input=view,mask=mask,seed=seed,checkpoint_sha256=fits[i][c],
                   prediction_dir=str(OUT/"pred"/i/fits[i][c][:18])) for i,(kind,view,mask,seed) in STUDY.items()]
        save(OUT/f"catalog-{c}.json",dict(length=L,candidates=rows,checkpoint_choice=c))
    save(OUT/"models.json",dict(fits=fits,catalogs={c:digest(OUT/f"catalog-{c}.json") for c in ("best","terminal")}))

def generate(identity,attack):
    kind,view,mask,seed=STUDY[identity]
    models=read(OUT/"models.json")
    if attack:
        assert read(OUT/"attack-freeze.json")["models"]==digest(OUT/"models.json")
    m=metadata();records=("test1","test2") if attack else ("train1","train2","train3","train4")
    for choice,h in models["fits"][identity].items():
        if choice=="terminal" and h==models["fits"][identity]["best"]:continue
        path=OUT/"fits"/identity/(choice+".pt");assert digest(path)==h
        state=torch.load(path,map_location="cpu",weights_only=True)
        assert state["freeze_sha"]==digest(OUT/"freeze.json") and state["identity"]==identity
        model=network(kind,view,mask,seed,WIDTH[view],"cuda");model.load_state_dict(state["model"])
        folder=OUT/"pred"/identity/h[:18];folder.mkdir(parents=True,exist_ok=True)
        products={}
        with operators(kind,WIDTH[view]):
            for record in records:
                split="calibration" if record in ("train1","train2") else "evaluation"
                arr=Windows(m,record,split,view);ts=verified_array(m,record,"timestamps")
                seg=data.split_segments(m,record,split)
                schedules={"offline":evaluate.offline_schedule(seg,L),**{f"R{p}":evaluate.report_schedule(seg,L,p) for p in (128,256)}}
                values,stats=predict.predict_schedules(model,arr,ts,record,schedules,seed,batch_size=32,draws=8)
                for mode,v in values.items():
                    f=folder/f"{record}_{split}_{mode}.npz"
                    np.savez(f,**v);products[f.name]=digest(f)
        save(folder/("attack.json" if attack else "normal.json"),dict(status="COMPLETED",products=products,labels_read=False,checkpoint=h))

def verify_predictions(stage):
    models=read(OUT/"models.json")
    for i in STUDY:
        terminal(stage,i)
        for h in set(models["fits"][i].values()):
            p=OUT/"pred"/i/h[:18]/(stage+".json")
            v=read(p);assert v["status"]=="COMPLETED" and v["checkpoint"]==h and not v["labels_read"]
            for name,value in v["products"].items(): assert digest(p.parent/name)==value

def calibrate():
    verify_predictions("normal")
    for c in ("best","terminal"):
        cat=OUT/f"catalog-{c}.json"
        assert digest(cat)==read(OUT/"models.json")["catalogs"][c]
        cal=OUT/f"calibration-{c}.json";evaluate.calibrate_catalog(PREP,cat,cal)
        save(OUT/f"barrier-{c}.json",dict(allow_attack_evaluation=True,catalog_sha256=digest(cat),
            calibration_sha256=digest(cal),data_manifest_sha256=digest(PREP/"manifest.json")))
    prepare_wide(("test1","test2"))
    save(OUT/"attack-freeze.json",dict(models=digest(OUT/"models.json"),barriers={c:digest(OUT/f"barrier-{c}.json") for c in ("best","terminal")}))

def evaluate_all():
    verify_predictions("attack")
    for c in ("best","terminal"):
        assert digest(OUT/f"barrier-{c}.json")==read(OUT/"attack-freeze.json")["barriers"][c]
        evaluate.evaluate_catalog(PREP,OUT/f"catalog-{c}.json",OUT/f"calibration-{c}.json",OUT/f"barrier-{c}.json",OUT/f"evaluation-{c}")
    save(OUT/"complete.json",dict(status="COMPLETED",formal_fits=len(STUDY),evaluation={c:digest(OUT/f"evaluation-{c}/evaluation_receipt.json") for c in ("best","terminal")}))
def main():
    p=argparse.ArgumentParser();p.add_argument("stage",choices=("prepare","fit","freeze-models","normal","calibrate","attack","evaluate"));p.add_argument("identity",nargs="?")
    a=p.parse_args();torch.set_num_threads(2);torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
    if a.stage=="prepare":
        initial_freeze();prepare_wide(("train1","train2","train3","train4"));return
    gate()
    if a.stage=="fit":fit(a.identity)
    elif a.stage=="freeze-models":freeze_models()
    elif a.stage in ("normal","attack"): generate(a.identity,a.stage=="attack")
    elif a.stage=="calibrate":calibrate()
    else:evaluate_all()
if __name__=="__main__": main()
