"""Analytic and complete-package fixtures; no actual experiment arrays are read."""
import argparse
import csv
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from . import diagnostics_summary as d
from .inference_control import matrix
from .evaluate import offline_schedule


def write(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def rebind(root):
    path = root / "package_receipt.json"
    files = [item for item in root.rglob("*") if item.is_file() and item != path]
    write(path, dict(status="COMPLETED", scope="industrial_inference_evaluation", block="all", formal_fits=30,
        artifacts=[dict(path=str(item), sha256=d.sha(item)) for item in files]))


def fixture(root):
    root.mkdir(); sources = {}; source = root / "source"; source.mkdir(); data = root / "prepared"; data.mkdir()
    for name in ("model.py", "train.py", "data.py", "inference.py", "predict.py", "evaluate.py", "sampling_diagnostics.py"):
        path = source / name; path.write_text(f"# fixture source {name}\n"); sources[str(path)] = d.sha(path)
    records, input_hashes = {}, {}
    for record, split, _ in d.RECORDS:
        start = 10 if split == "calibration" else 0
        records[record] = dict(splits={split:dict(segments=[[start, start+257]])})
        for name in ("B.npy", "controller.npy", "copy.npy", "timestamps.npy"):
            input_hashes[f"{record}/{name}"] = "d"*64
    write(data / "manifest.json", dict(targets=[f"T{i}" for i in range(15)], records=records, array_sha256=input_hashes))
    common = dict(length=256, updates=2000, batch_size=32, draws=8, data_manifest_sha256=d.sha(data / "manifest.json"))
    fits, inputs, catalogs = [], {}, {}
    for cell in matrix():
        folder = root / "fits" / cell["id"]; folder.mkdir(parents=True)
        width = 29 if cell["input"] == "B" else 32
        fit = dict(family="mask" if cell["family"] == "main" else "access", **{key:cell[key] for key in ("input","mask","access","seed")},
            length=256, updates=2000, best_update=200, best_validation_mse=1., normal_only=True, attack_arrays_read=False,
            best_checkpoint_sha256="a"*64, final_checkpoint_sha256="b"*64,
            contract=dict(validation_every=200, data_manifest_sha256=common["data_manifest_sha256"],
                          source_sha256={name:sources[str(source / name)] for name in ("model.py","train.py","data.py","inference.py")}))
        write(folder / "fit.json", fit); write(folder / "status.json", dict(status="COMPLETED", updates=2000))
        means = dict(off_diagonal_density=.5, row_degree_min=1., row_degree_mean=(width+1)/2, row_degree_max=float(width),
            across_patch_mask_std=0. if cell["mask"] == "shared" else .25, blocked_attention_max=0., attention_row_sum_error=1e-7,
            backbone_gradient_norm=2., mask_gradient_norm=.5, loss=1.1, mse=1., dcl=20.)
        history = [dict(update=update, epoch=0, samples=32*update, validation_mse=1. if update==200 else 1.2,
            validation_by_record=dict(train1=.9 if update==200 else 1.1,train2=1.1 if update==200 else 1.3), train_mean=means)
            for update in range(200,2001,200)]
        write(folder / "history.json",history)
        for path in folder.iterdir(): inputs[str(path)] = d.sha(path)
        fits.append(dict(cell,fit_dir=str(folder),checkpoints={"best":dict(update=200,checkpoint_sha256="a"*64),
                                                             "terminal":dict(update=2000,checkpoint_sha256="b"*64)}))
    for choice in ("best","terminal"):
        candidates = [dict(cell,checkpoint_choice=choice,checkpoint_sha256=("a" if choice=="best" else "b")*64,
                           prediction_dir=str(root / "predictions" / choice / cell["id"])) for cell in matrix()]
        path = root / f"catalog-{choice}.json"
        write(path,dict(length=256,checkpoint_choice=choice,candidates=candidates));catalogs[str(path)] = d.sha(path)
    frozen = dict(status="FROZEN",block="all",fits=fits,common=common,data_dir=str(data),source_sha256=sources,
                  input_sha256=inputs,catalogs_sha256=catalogs)
    write(root / "checkpoint_freeze.json",frozen);write(root / "attack_freeze.json",dict(status="FROZEN"))
    for choice in ("best","terminal"):
        for candidate in d.read(root / f"catalog-{choice}.json")["candidates"]:
            folder = Path(candidate["prediction_dir"]);folder.mkdir(parents=True)
            for record,split,_ in d.RECORDS:
                schedule = offline_schedule(records[record]["splits"][split]["segments"],256)
                index = np.concatenate([np.arange(row["emit_start"],row["emit_end_exclusive"],dtype=np.int64) for row in schedule])
                available = np.concatenate([np.full(row["n_emitted"],row["available_at"],dtype=np.int64) for row in schedule])
                base = np.ones((len(index),15),dtype=np.float32)
                if candidate["id"]=="main-B-frequency-2021" and record=="train1":base *= 0
                path = folder / f"{record}_{split}_offline.npz"
                np.savez(path,row_index=index,available_at=available,energy=base*3,mean_error_energy=base,prediction_variance=base*2)
                contract = dict(record=record,split=split,checkpoint_sha256=candidate["checkpoint_sha256"],
                    **{key:candidate[key] for key in ("seed","input","mask","access")},length=256,draws=8,
                    data_manifest_sha256=common["data_manifest_sha256"],
                    input_sha256={f"{record}/{name}":input_hashes[f"{record}/{name}"] for name in (f"{candidate['input']}.npy","timestamps.npy")},
                    freeze_sha256=d.sha(root / ("attack_freeze.json" if record.startswith("test") else "checkpoint_freeze.json")),
                    modes=["offline","R128","R256"],source_sha256={name:sources[str(source/name)]
                        for name in ("model.py","inference.py","predict.py","evaluate.py","sampling_diagnostics.py")})
                artifacts = [dict(mode="offline",path=path.name,sha256=d.sha(path),points=len(index))]
                artifacts += [dict(mode=mode,path=f"{record}_{split}_{mode}.npz",sha256="e"*64,points=2) for mode in ("R128","R256")]
                write(folder / f"{record}_{split}_prediction_manifest.json",dict(status="COMPLETED",label_arrays_read=False,
                    contract=contract,artifacts=artifacts,diagnostics=dict(R_equals_L_replay=dict(exact_on_common_support=True))))
    rebind(root)
    return root


def rewrite_prediction(root, transform):
    candidate = d.read(root / "catalog-best.json")["candidates"][0]
    folder = Path(candidate["prediction_dir"]);path = folder / "test1_evaluation_offline.npz"
    with np.load(path) as saved: values = {name:saved[name] for name in saved.files}
    transform(values);np.savez(path,**values)
    receipt_path = folder / "test1_evaluation_prediction_manifest.json";receipt = d.read(receipt_path)
    receipt["artifacts"][0]["sha256"] = d.sha(path);write(receipt_path,receipt)


class DiagnosticsChecks(unittest.TestCase):
    def execute(self, root, out):
        with patch.object(d,"HERE",root/"source"), patch.object(d,"source_freeze",return_value=dict(commit="fixture",sha256={})):
            return d.build(root/"package_receipt.json",out)

    def test_full_consumer_preserves_records_choices_and_training_scopes(self):
        with tempfile.TemporaryDirectory() as temp:
            root=fixture(Path(temp)/"package");out=Path(temp)/"tables";result=self.execute(root,out)
            self.assertEqual((result["decomposition_rows"],result["history_rows"],result["checkpoint_audit_rows"]),(360,300,60))
            with (out/"offline_score_decomposition.csv").open() as stream: rows=list(csv.DictReader(stream))
            self.assertEqual({row["population"] for row in rows},{"normal_calibration","normal_heldout","attack_record"})
            zero=[row for row in rows if row["variance_fraction_status"]=="NA_zero_total_energy"]
            self.assertEqual(len(zero),2);self.assertTrue(all(row["variance_fraction"]=="" for row in zero))
            self.assertTrue(all(abs(float(row["variance_fraction"])-2/3)<1e-12 for row in rows if row not in zero))
            with (out/"checkpoint_training_audits.csv").open() as stream: audits=list(csv.DictReader(stream))
            first=next(row for row in audits if row["checkpoint_choice"]=="best")
            self.assertEqual(first["sampled_mask_audit_updates"],"1;200");self.assertEqual(first["sampled_mask_minibatches"],"2")
            self.assertTrue(all(row["full_validation_graph_estimate"]=="False" and row["audit_is_saved_checkpoint_forward"]=="False" for row in audits))
            for row in result["artifacts"]:self.assertEqual(d.sha(row["path"]),row["sha256"])

    def reject(self, mutate, expression, bind=True):
        with tempfile.TemporaryDirectory() as temp:
            root=fixture(Path(temp)/"package");mutate(root)
            if bind:rebind(root)
            with self.assertRaisesRegex(ValueError,expression):self.execute(root,Path(temp)/"out")

    def test_missing_offline_prediction_rejected(self):
        def mutate(root):
            candidate=d.read(root/"catalog-best.json")["candidates"][0]
            (Path(candidate["prediction_dir"])/"test1_evaluation_offline.npz").unlink()
        self.reject(mutate,"missing from completed package")

    def test_missing_last_product_rejected_before_any_component_read(self):
        with tempfile.TemporaryDirectory() as temp:
            root=fixture(Path(temp)/"package")
            candidate=d.read(root/"catalog-terminal.json")["candidates"][-1]
            (Path(candidate["prediction_dir"])/"test2_evaluation_offline.npz").unlink();rebind(root)
            with patch.object(d.np,"load") as loader, self.assertRaisesRegex(ValueError,"missing from completed package"):
                self.execute(root,Path(temp)/"out")
            loader.assert_not_called()

    def test_wrong_sha_rejected_before_array_read(self):
        def mutate(root):
            path=root/"catalog-best.json";path.write_text(path.read_text()+"\n")
        self.reject(mutate,"Artifact SHA changed",bind=False)

    def test_tagged_fixture_rejected(self):
        def mutate(root):
            path=root/"package_receipt.json";value=d.read(path);value["test_fixture"]=True;write(path,value)
        self.reject(mutate,"Tagged synthetic fixtures",bind=False)

    def test_broken_decomposition_rejected(self):
        def mutate(root):rewrite_prediction(root,lambda values:values["energy"].__iadd__(np.float32(.01)))
        self.reject(mutate,"decomposition exceeds")

    def test_missing_component_rejected(self):
        def mutate(root):rewrite_prediction(root,lambda values:values.pop("prediction_variance"))
        self.reject(mutate,"components missing")

    def test_missing_tail_support_rejected(self):
        def mutate(root):
            def truncate(values):
                for name in values:values[name]=values[name][:-1]
            rewrite_prediction(root,truncate)
        self.reject(mutate,"offline point/availability support")

    def test_same_energy_and_component_rounding_use_saved_float32_tolerance(self):
        values={name:np.full((2,15),value,dtype=np.float32) for name,value in
                (("energy",3.),("mean_error_energy",1.),("prediction_variance",2.))}
        values["energy"][0,0]=np.nextafter(np.float32(3.),np.float32(4.))
        result=d.component_summary(values)
        self.assertGreater(result["decomposition_max_abs"],0);self.assertLess(result["decomposition_max_scaled"],1)
        self.assertEqual((result["decomposition_rtol"],result["decomposition_atol"]),(5e-7,1e-7))

    def test_fraction_is_ratio_of_component_totals(self):
        energy=np.tile(np.array([1.,9.],dtype=np.float32)[:,None],(1,15))
        variance=np.ones((2,15),dtype=np.float32)
        result=d.component_summary(dict(energy=energy,prediction_variance=variance,mean_error_energy=energy-variance))
        self.assertAlmostEqual(result["variance_fraction"],.2)
        self.assertNotAlmostEqual(result["variance_fraction"],float((variance/energy).mean()))


if __name__=="__main__":unittest.main()
