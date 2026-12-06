"""Synthetic normal-history checks and explicitly marked visual-QA figures."""
import argparse
import csv
import json
import math
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from . import learning_curves as curves
from .campaign import CELLS, cell_id
from .inference_control import matrix


def write(path,value):
    Path(path).write_text(json.dumps(value,indent=2,allow_nan=False)+"\n")


def fixture(root,formal=False):
    root.mkdir(parents=True);source=root/"source";source.mkdir()
    hashes={}
    for name in ("model.py","train.py","data.py","inference.py"):
        path=source/name;path.write_text(f"# synthetic source {name}\n");hashes[name]=curves.sha(path)
    entries=matrix() if formal else [dict(cell,id=cell_id(cell),seed=9001) for cell in CELLS]
    fits=[];inputs={}
    for entry in entries:
        folder=root/"fits"/entry["id"];folder.mkdir(parents=True)
        seed=entry["seed"];factor={9001:1.,2021:1.,3021:1.08,4021:.94}[seed]
        contract=dict(input=entry["input"],seed=seed,batch_size=32,validation_every=200,validation_draws=8,
            data_manifest_sha256="d"*64,source_sha256=hashes,
            model_config=dict(seq_len=256,n_vars=29 if entry["input"]=="B" else 32,target_count=15,
                              mask_mode=entry["mask"],access=entry["access"]))
        history=[];best=math.inf;best_update=None
        for update in range(200,8001,200):
            if entry["access"]=="ordinary":
                value=(.003+.04*math.exp(-update/800)+.008*(1-update/9000)+(.0003 if update==8000 else 0))*factor
                if entry["input"]=="B" and entry["mask"]=="frequency" and update==200:value=2.*factor
            elif entry["access"]=="visible":
                value=(.06 if update==200 else .04)*factor
            else:
                value=(1.14+.06*math.exp(-update/600))*factor
            if value<best:best,best_update=value,update
            history.append(dict(update=update,epoch=update//1000,samples=update*32,validation_mse=value,
                validation_by_record=dict(train1=value*.9,train2=value*1.1),best_validation_mse=best,best_update=best_update,
                train_mean=dict(loss=value+.01,mse=value,mask_gradient_norm=.001),
                validation_seconds=1.,elapsed_seconds=float(update)))
        fit=dict(family="mask" if entry["family"]=="main" else "access",**{key:entry[key] for key in ("input","mask","access","seed")},
            length=256,updates=8000,samples=256000,best_update=best_update,best_validation_mse=best,
            best_checkpoint=f"checkpoint_{best_update:06d}.pt",final_checkpoint="checkpoint_008000.pt",
            best_checkpoint_sha256="a"*64,final_checkpoint_sha256="b"*64,
            normal_only=True,attack_arrays_read=False,contract=contract,data_origin="synthetic_fixture")
        write(folder/"fit.json",fit);write(folder/"status.json",dict(status="COMPLETED",updates=8000,best_update=best_update))
        write(folder/"history.json",history);write(folder/"config.json",dict(contract,validation_window_sha256="w"*64))
        for path in folder.iterdir():inputs[str(path)]=curves.sha(path)
        fits.append(dict(entry,fit_dir=str(folder),checkpoints={"best":dict(update=best_update,checkpoint_sha256="a"*64),
                                                             "terminal":dict(update=8000,checkpoint_sha256="b"*64)}))
    freeze=root/"checkpoint_freeze.json"
    write(freeze,dict(status="FROZEN",block="all",fits=fits,input_sha256=inputs,
        source_sha256={str(source/name):value for name,value in hashes.items()},
        common=dict(length=256,updates=8000,batch_size=32,data_manifest_sha256="d"*64)))
    return (freeze if formal else root/"fits"),source


def execute(input_path,source,out,formal=False):
    with patch.object(curves,"HERE",source):
        return curves.build(out,**({"checkpoint_freeze":input_path} if formal else {"pilot_root":input_path}))


class LearningCurveChecks(unittest.TestCase):
    def test_complete_pilot_and_formal_plots(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp)
            for formal in (False,True):
                path,source=fixture(root/str(formal),formal);out=root/f"plots-{formal}"
                result=execute(path,source,out,formal)
                self.assertEqual(result["rows"],1200 if formal else 400)
                self.assertEqual(result["fits"],30 if formal else 10)
                self.assertEqual(result["axis_scales"]["main-B-frequency"],"log")
                self.assertTrue(result["not_experiment_results"])
                for suffix in ("png","pdf","svg"):
                    self.assertGreater((out/f"learning_curves.{suffix}").stat().st_size,1000)
                with (out/"learning_curves.csv").open() as stream:rows=list(csv.DictReader(stream))
                self.assertEqual(sum(row["is_selected_best"]=="True" for row in rows),30 if formal else 10)
                self.assertTrue(all("train_mean" in row and "validation_mse_train1" in row for row in rows))
                self.assertEqual({int(row["seed"]) for row in rows},set(curves.SEEDS) if formal else {9001})
                for product in result["artifacts"]:self.assertEqual(curves.sha(product["path"]),product["sha256"])

    def reject_pilot(self,mutate,message):
        with tempfile.TemporaryDirectory() as temp:
            path,source=fixture(Path(temp)/"fixture");mutate(path)
            with patch.object(curves,"HERE",source),self.assertRaisesRegex(ValueError,message):curves.load_runs(pilot_root=path)

    def test_missing_history_checkpoint_rejected(self):
        def mutate(path):
            file=path/"main-B-frequency/history.json";value=json.loads(file.read_text());value.pop(3);write(file,value)
        self.reject_pilot(mutate,"Incomplete 200-update")

    def test_later_tied_best_rejected(self):
        def mutate(path):
            folder=path/"access-controller-visible"
            for name in ("fit.json","status.json"):
                file=folder/name;value=json.loads(file.read_text());value["best_update"]=600;write(file,value)
        self.reject_pilot(mutate,"earliest minimum")

    def test_non_normal_fit_rejected(self):
        def mutate(path):
            file=path/"main-B-frequency/fit.json";value=json.loads(file.read_text());value["attack_arrays_read"]=True;write(file,value)
        self.reject_pilot(mutate,"normal-only")

    def test_config_missing_rejected(self):
        self.reject_pilot(lambda path:(path/"main-B-frequency/config.json").unlink(),"metadata missing")

    def test_source_identity_incomplete_rejected(self):
        def mutate(path):
            folder=path/"main-B-frequency"
            for name in ("fit.json","config.json"):
                file=folder/name;value=json.loads(file.read_text())
                (value["contract"] if name=="fit.json" else value)["source_sha256"].pop("train.py")
                write(file,value)
        self.reject_pilot(mutate,"source identity incomplete")

    def test_terminal_checkpoint_mismatch_rejected(self):
        def mutate(path):
            file=path/"main-B-frequency/fit.json";value=json.loads(file.read_text());value["final_checkpoint"]="checkpoint_007800.pt";write(file,value)
        self.reject_pilot(mutate,"checkpoint names differ")

    def test_formal_history_sha_change_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            path,source=fixture(Path(temp)/"fixture",True)
            frozen=json.loads(path.read_text());history=Path(frozen["fits"][0]["fit_dir"])/"history.json"
            history.write_text(history.read_text()+"\n")
            with patch.object(curves,"HERE",source),self.assertRaisesRegex(ValueError,"SHA differs"):
                curves.load_runs(checkpoint_freeze=path)

    def test_formal_population_incomplete_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            path,source=fixture(Path(temp)/"fixture",True)
            frozen=json.loads(path.read_text());frozen["fits"].pop();write(path,frozen)
            with patch.object(curves,"HERE",source),self.assertRaisesRegex(ValueError,"main30 registry incomplete"):
                curves.load_runs(checkpoint_freeze=path)


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument("--qa-out",type=Path)
    args,unknown=parser.parse_known_args()
    if args.qa_out:
        root=args.qa_out.resolve();root.mkdir(parents=True,exist_ok=False)
        for formal in (False,True):
            label="formal" if formal else "pilot";path,source=fixture(root/f"{label}-fixture",formal)
            execute(path,source,root/label,formal)
        print(root)
    else:unittest.main(argv=[__file__,*unknown])


if __name__=="__main__":main()
