"""Small analytic/synthetic checks for prior inference without jobs or attack data."""
from __future__ import annotations
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from . import secondary_inference as s
from .evaluate import paired_interactions,write_csv


class Contracts(unittest.TestCase):
    def test_exact_twelve_cells_and_family_separation(self):
        rows=[dict(id=f"{v}-{seed}",variant=v,seed=seed,family="physical") for v in s.VARIANTS for seed in s.SEEDS]
        s.grid(rows)
        with self.assertRaises(ValueError):s.grid(rows[:-1])
        self.assertEqual(paired_interactions(rows),([],[]))

    def test_equal_run_graph_and_fixed_diagonal(self):
        result=s.graph_summary({"train1":np.full((29,29),.2),"train2":np.full((29,29),.8)})
        self.assertEqual(result["offdiagonal_edges"],812)
        self.assertAlmostEqual(result["expected_offdiagonal_density"],.5)
        np.testing.assert_allclose(result["expected_row_degree"],15)
        np.testing.assert_array_equal(np.diag(result["expected_keep_matrix"]),1)
        with self.assertRaises(ValueError):s.graph_summary({"train1":np.ones((29,29))})

    def test_best_ties_and_terminal_bytes_remain_distinct(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);common=dict(length=256,updates=400,batch_size=8,data_manifest_sha256="data")
            for update in (200,400):(root/f"checkpoint_{update:06d}.pt").write_bytes(str(update).encode())
            fit=dict(input="B",mask="frequency",access="ordinary",seed=2021,length=256,updates=400,
                normal_only=True,attack_arrays_read=False,contract=dict(data_manifest_sha256="data",batch_size=8),
                best_update=200,best_validation_mse=1.,best_checkpoint="checkpoint_000200.pt",final_checkpoint="checkpoint_000400.pt",
                best_checkpoint_sha256=s.sha(root/"checkpoint_000200.pt"),final_checkpoint_sha256=s.sha(root/"checkpoint_000400.pt"))
            s.write(root/"fit.json",fit);s.write(root/"status.json",{"status":"COMPLETED"});s.write(root/"config.json",{})
            s.write(root/"history.json",[dict(update=200,validation_mse=1.),dict(update=400,validation_mse=1.)])
            (root/"steps.jsonl").write_text("{}\n")
            _,checkpoints,_=s.validate_fit(root,"none",2021,common)
            self.assertEqual(checkpoints["best"]["update"],200);self.assertEqual(checkpoints["terminal"]["update"],400)
            s.write(root/"fit.json",dict(fit,best_update=400))
            with self.assertRaisesRegex(ValueError,"Best checkpoint choice differs"):s.validate_fit(root,"none",2021,common)
            s.write(root/"fit.json",fit);(root/"checkpoint_000400.pt").write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError,"checkpoint differs"):s.validate_fit(root,"none",2021,common)

    def test_adverse_and_zero_pairing_and_missing_or_duplicate_rejection(self):
        rows=[]
        for seed in s.SEEDS:
            for variant,value in (("physical",.4),("none",.6),("shuffled",.4),("generic",.2)):
                rows.append(dict(seed=seed,record="test1",variant=variant,ap=value))
        contrasts=s.paired_rows(rows,("seed","record"),("ap",))
        summary=s.summarize_rows(contrasts,("record","contrast","metric"))
        self.assertEqual(next(row for row in summary if row["contrast"]=="physical_minus_none")["negative"],3)
        self.assertEqual(next(row for row in summary if row["contrast"]=="physical_minus_shuffled")["zero"],3)
        with self.assertRaises(ValueError):s.paired_rows(rows[:-1],("seed","record"),("ap",))
        with self.assertRaises(ValueError):s.paired_rows(rows+[rows[0]],("seed","record"),("ap",))

    def test_attack_gate_before_prediction_and_evaluation_gate_before_labels(self):
        with patch.object(s,"load_package",return_value={}),patch.object(s,"attack_barrier",side_effect=ValueError("normal incomplete")),patch.object(s,"predict") as predict:
            with self.assertRaisesRegex(ValueError,"normal incomplete"):s.run_attack("pkg","id","best","cpu")
            predict.assert_not_called()
        with patch.object(s,"load_package",return_value={}),patch.object(s,"attack_barrier"), \
             patch.object(s,"attack_products",side_effect=ValueError("missing full attacks")),patch.object(s,"data_guards") as data,patch.object(s,"evaluate_catalog") as evaluate:
            with self.assertRaisesRegex(ValueError,"missing full attacks"):s.evaluate("pkg","best")
            data.assert_not_called();evaluate.assert_not_called()

    def test_native_graph_matches_existing_density(self):
        import torch
        from .model import ModelConfig,StudyCATCH
        from . import inference,physical
        torch.set_num_threads(1)
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);records={};hashes={};rng=np.random.default_rng(23)
            for record,n in (("train1",512),("train2",768)):
                folder=root/record;folder.mkdir()
                np.save(folder/"B.npy",rng.normal(size=(n,29)).astype(np.float32))
                np.save(folder/"timestamps.npy",np.datetime64("2026-01-01","ns")+np.arange(n).astype("timedelta64[s]"))
                records[record]={"splits":{"validation":{"segments":[[0,n]]}}}
                for path in folder.iterdir():hashes[str(path.relative_to(root))]=s.sha(path)
            s.write(root/"manifest.json",dict(records=records,array_sha256=hashes))
            model=StudyCATCH(ModelConfig()).eval();digest=s.sha(root/"manifest.json")
            frozen=dict(data_dir=str(root),common={"data_manifest_sha256":digest})
            row=dict(checkpoint="unused",checkpoint_sha256="frozen",normal_validation_mse=.25)
            with patch.object(inference,"load_model",return_value=(model,{"contract":{"data_manifest_sha256":digest}})):
                current=s.normal_graph(frozen,row,"cpu")
            previous=physical.validation_density(model,root)
            self.assertAlmostEqual(current["expected_offdiagonal_density"],previous["expected_offdiagonal_density"],places=12)
            self.assertEqual(current["validation_windows_by_record"],{"train1":2,"train2":3})

    def test_no_prior_adoption_requires_exact_checkpoint_and_member_hashes(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);folder=root/"predictions";folder.mkdir()
            common=dict(length=256,draws=8,data_manifest_sha256="data")
            row=dict(seed=2021,checkpoint_sha256="checkpoint")
            entry=dict(family="main",input="B",mask="frequency",access="ordinary",seed=2021,checkpoint_choice="best",
                       checkpoint_sha256="checkpoint",prediction_dir=str(folder))
            catalog=root/"catalog-best.json";s.write(catalog,dict(length=256,checkpoint_choice="best",candidates=[entry]))
            paths=[catalog]
            for record,split in (*s.NORMAL,*s.ATTACK):
                artifacts=[]
                for mode in s.modes(256):
                    path=folder/f"{record}_{split}_{mode}.npz";path.write_bytes(b"authenticated fixture")
                    paths.append(path);artifacts.append(dict(path=path.name,mode=mode,sha256=s.sha(path)))
                anchor=folder/f"{record}_{split}_prediction_manifest.json"
                contract=dict(record=record,split=split,input="B",mask="frequency",access="ordinary",seed=2021,checkpoint_sha256="checkpoint",**common)
                s.write(anchor,dict(status="COMPLETED",label_arrays_read=False,contract=contract,artifacts=artifacts));paths.append(anchor)
            gate={"artifacts":s.control.artifact_rows(s.control.hashes(paths))}
            adopted,products=s.reuse_main(row,"best",gate,common)
            self.assertEqual(adopted,str(folder));self.assertEqual(len(products["normal"]),16);self.assertEqual(len(products["attack"]),8)
            with self.assertRaises(ValueError):s.reuse_main({**row,"checkpoint_sha256":"other"},"best",gate,common)
            (folder/"test1_evaluation_offline.npz").write_bytes(b"tampered")
            with self.assertRaises(ValueError):s.reuse_main(row,"best",gate,common)


def summary_fixture(package):
    package.mkdir();s.write(package/"attack_freeze.json",{"fixture":True});fits=[]
    for variant in s.VARIANTS:
        for seed in s.SEEDS:
            folder=package/"fits"/f"{variant}-{seed}";folder.mkdir(parents=True)
            (folder/"steps.jsonl").write_text(json.dumps({"prior_gradient_norm":0.,"mask_gradient_norm":.1,"across_patch_mask_std":.2})+"\n")
            fits.append(dict(id=f"prior-{variant}-{seed}",variant=variant,seed=seed,path=str(folder)))
    frozen=dict(fits=fits,source_sha256={},main_package={},formal_density_labels=[dict(seed=seed,label="density-matched generic sparsity") for seed in s.SEEDS])
    s.write(package/"checkpoint_freeze.json",{"fixture":True})
    for choice in s.CHOICES:
        entries=[];points=[];reports=[];events=[];evaluation=package/f"evaluation-{choice}";evaluation.mkdir()
        for fit in fits:
            variant=fit["variant"];delta={"none":.2,"physical":0.,"shuffled":0.,"generic":-.1}[variant]
            row=dict(**fit,checkpoint_choice=choice,checkpoint_sha256=f"{variant}{fit['seed']}{choice}",normal_validation_mse=.5+delta)
            entries.append(row);graphdir=s.worker_dir(package,row,"normal");graphdir.mkdir(parents=True)
            graph=s.graph_summary({"train1":np.full((29,29),.5+delta),"train2":np.full((29,29),.5+delta)})
            s.write(graphdir/"graph.json",graph)
            for record in ("train3","train4","test1","test2"):
                identity=dict(id=fit["id"],seed=fit["seed"],record=record)
                points.append(dict(**identity,ap=.4+delta+(.01 if choice=="terminal" else 0) if record.startswith("test") else None,
                    f1=.2,normal_fpr=.01,detected=0,timely=0))
                for cadence in (128,256):
                    for kind,q in [("point_q99",None),*[("report",q) for q in (.9,.95,.975,.99,.995)]]:
                        reports.append(dict(**identity,cadence=cadence,threshold_kind=kind,quantile=q,primary=kind=="report" and q==.95,
                            timely_events=0,new_episodes_per_normal_hour=.1,held_alarm_normal_fraction=.01,positive_report_fraction=.01))
                if record.startswith("test"):
                    for i in range(14 if record=="test1" else 38):
                        events.append(dict(**identity,attack_id=f"{record}-{i}",event_coverage=0,detected=False,timely=False))
        s.write(package/f"catalog-{choice}.json",dict(candidates=entries))
        for name,rows in (("point_metrics",points),("report_metrics",reports),("offline_events",events)):write_csv(evaluation/f"{name}.csv",rows)
        s.write(package/f"evaluation-receipt-{choice}.json",dict(status="COMPLETED",checkpoint_choice=choice,
            attack_freeze_sha256=s.sha(package/"attack_freeze.json"),artifacts=s.control.hashes(list(evaluation.iterdir()))))
    return frozen


class Summary(unittest.TestCase):
    def test_complete_zero_success_and_adverse_summary(self):
        with tempfile.TemporaryDirectory() as temp:
            package=Path(temp)/"package";frozen=summary_fixture(package)
            with patch.object(s,"load_package",return_value=frozen),patch.object(s,"attack_barrier"):
                result=s.summarize(package)
            self.assertEqual(result["status"],"COMPLETED")
            events=s.read_csv(package/"summary/event_metrics.csv")
            all52=[row for row in events if row["record"]=="all52"]
            self.assertEqual(len(all52),24);self.assertTrue(all(row["events"]=="52" and row["detected"]=="0" for row in all52))
            contrasts=s.read_csv(package/"summary/point_contrast_summary.csv")
            adverse=[row for row in contrasts if row["contrast"]=="physical_minus_none" and row["metric"]=="ap"]
            self.assertTrue(all(row["negative"]=="3" for row in adverse))
            edges=s.read_csv(package/"summary/edge_differences.csv")
            self.assertEqual(len(edges),2*3*3*812)
            self.assertEqual(sum(row["physical_penalized"]=="True" for row in edges),2*3*3*260)
            sensitivity=s.read_csv(package/"summary/checkpoint_sensitivity.csv")
            self.assertTrue(all(abs(float(row["value"])-.01)<1e-12 for row in sensitivity if row["metric"]=="ap"))

    def test_missing_report_population_fails(self):
        with tempfile.TemporaryDirectory() as temp:
            package=Path(temp)/"package";frozen=summary_fixture(package)
            path=package/"evaluation-best/report_metrics.csv";rows=s.read_csv(path);write_csv(path,rows[:-1])
            proof=package/"evaluation-receipt-best.json";payload=s.read(proof);payload["artifacts"][str(path)]=s.sha(path);s.write(proof,payload)
            with patch.object(s,"load_package",return_value=frozen),patch.object(s,"attack_barrier"):
                with self.assertRaisesRegex(ValueError,"Incomplete prior report matrix"):s.summarize(package)


if __name__=="__main__":unittest.main()
