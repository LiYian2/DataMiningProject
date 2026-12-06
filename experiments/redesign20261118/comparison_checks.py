"""Complete synthetic package checks for supplementary comparison consumers."""
from __future__ import annotations
import argparse
from pathlib import Path
import tempfile
import unittest

import numpy as np
import pandas as pd

from . import comparison_tables as c
from . import inference_control as control
from .evaluate import paired_interactions,point_metrics,write_csv


def rebind(package):
    """Fixture-only completed receipt, after deliberate schema mutations."""
    path=package/"package_receipt.json"
    files=[item for item in package.rglob("*") if item.is_file() and item!=path]
    control.write(path,dict(status="COMPLETED",scope="industrial_inference_evaluation",final_main_package=False,
        block="all",formal_fits=30,test_fixture=True,artifacts=control.artifact_rows(control.hashes(files))))


def fixture(package):
    package.mkdir();data=package/"prepared";data.mkdir();baseline=package/"baselines";baseline.mkdir()
    truth={"test1":np.array([1,0],dtype=np.uint8),"test2":np.array([1,1,0,0],dtype=np.uint8)}
    normal=np.array([0,0,0,0],dtype=np.uint8)
    base_scores={"test1":np.array([.9,.8],dtype=np.float32),"test2":np.array([.2,.1,.4,.3],dtype=np.float32)}
    for record,labels in truth.items():
        folder=data/record;folder.mkdir();np.save(folder/"labels.npy",labels)
    control.write(data/"manifest.json",dict(array_sha256={f"{record}/labels.npy":control.sha(data/record/"labels.npy") for record in truth}))
    fits=[];cells=control.matrix()
    for i,cell in enumerate(cells):
        folder=package/"fits"/cell["id"];folder.mkdir(parents=True)
        control.write(folder/"fit.json",dict(parameters=1000+i,elapsed_seconds=30+i,peak_gpu_bytes=1_000_000+i))
        control.write(folder/"history.json",[dict(update=200,validation_mse=1.,validation_by_record={"train1":.9,"train2":1.1}),
            dict(update=400,validation_mse=1.2,validation_by_record={"train1":1.1,"train2":1.3})])
        fits.append(dict(cell,fit_dir=str(folder),checkpoints={"best":{"update":200},"terminal":{"update":400}}))
    data_sha=control.sha(data/"manifest.json")
    control.write(package/"checkpoint_freeze.json",dict(block="all",data_dir=str(data),baseline_dir=str(baseline),fits=fits,
        common=dict(length=256,data_manifest_sha256=data_sha)))
    for choice in ("best","terminal"):
        candidates=[];points=[];reports=[]
        for cell in cells:
            prediction=package/"predictions"/choice/cell["id"];prediction.mkdir(parents=True)
            candidates.append(dict(cell,prediction_dir=str(prediction),checkpoint_choice=choice))
            for record in ("train3","train4","test1","test2"):
                y=truth.get(record,normal);score=base_scores.get(record,np.array([.1,.2,.6,.7],dtype=np.float32)).copy()
                if choice=="terminal" and cell["seed"]==2021:
                    if record=="test1":score=np.array([.1,.9],dtype=np.float32)
                    if record=="test2":score=np.array([.8,.7,.4,.3],dtype=np.float32)
                if choice=="terminal" and cell["seed"]==4021 and record=="test1":score=np.array([.1,.9],dtype=np.float32)
                if record.startswith("test"):
                    np.savez(prediction/f"{record}_evaluation_offline.npz",row_index=np.arange(len(y)),energy=np.tile(score[:,None],(1,15)))
                points.append(dict(cell,record=record,**point_metrics(y,score,.5),events=14 if record=="test1" else 38 if record=="test2" else 0,
                    eligible_events=4 if record=="test1" else 9 if record=="test2" else 0,detected=0,timely=0))
                for cadence in (128,256):
                    for kind,q in [("point_q99",None),*[("report",p) for p in (.9,.95,.975,.99,.995)]]:
                        reports.append(dict(cell,record=record,cadence=cadence,threshold_kind=kind,quantile=q,primary=kind=="report" and q==.95,
                            timely_events=0,clock_possible_events=0,positive_report_fraction=.1,complete_positive_fraction=.1,
                            new_episodes_during_normal=1,new_episodes_per_normal_hour=.2,wholly_false_episodes=1,
                            wholly_false_episodes_per_normal_hour=.2,held_alarm_normal_fraction=.1))
        catalog=package/f"catalog-{choice}.json";control.write(catalog,dict(length=256,checkpoint_choice=choice,candidates=candidates))
        calibration=package/f"calibration-{choice}.json";control.write(calibration,dict(data_manifest_sha256=data_sha,catalog_sha256=control.sha(catalog)))
        barrier=package/f"evaluation-freeze-{choice}.json";control.write(barrier,dict(allow_attack_evaluation=True,
            data_manifest_sha256=data_sha,catalog_sha256=control.sha(catalog),calibration_sha256=control.sha(calibration)))
        evaluation=package/f"evaluation-{choice}";evaluation.mkdir()
        contrasts,_=paired_interactions([row for row in points if row["record"].startswith("test")])
        for name,rows in (("point_metrics",points),("report_metrics",reports),("paired_contrasts",contrasts)):
            write_csv(evaluation/f"{name}.csv",rows)
        for name in control.TABLES:
            path=evaluation/f"{name}.csv"
            if not path.exists():path.write_text("")
        control.write(evaluation/"evaluation_receipt.json",dict(all_predictions_precede_label_load=True,expected_events=52,expected_eligible_events=13,
            data_manifest_sha256=control.sha(data/"manifest.json"),catalog_sha256=control.sha(catalog),calibration_sha256=control.sha(calibration),
            freeze_sha256=control.sha(barrier),table_sha256={name:control.sha(evaluation/f"{name}.csv") for name in control.TABLES}))
    entries=[];metrics=[]
    for kind,view,seed in [(kind,view,seed) for view in ("B","controller","copy")
                          for kind,seed in [("pca",0),*[("iforest",s) for s in (2021,3021,4021)]]] + [("loo","B",0)]:
        identifier=f"{kind}-{view}-{seed}";folder=baseline/identifier;folder.mkdir()
        entries.append(dict(id=identifier,kind=kind,input=view,seed=seed))
        for record in ("train3","train4","test1","test2"):
            y=truth.get(record,normal);score=base_scores.get(record,np.array([.1,.2,.6,.7],dtype=np.float32)).astype(np.float64)
            if record.startswith("test"):np.savez(folder/f"{record}_evaluation_offline.npz",row_index=np.arange(len(y)),score=score)
            metrics.append(dict(id=identifier,family="baseline",kind=kind,input=view,seed=seed,record=record,
                **point_metrics(y,score,.5),events=14 if record=="test1" else 38 if record=="test2" else 0,detected=0,
                normal_hours=float((y==0).sum()/3600),false_episodes=1,episodes_per_normal_hour=1.))
    control.write(baseline/"baseline_fit_manifest.json",dict(candidates=entries,length=256,data_manifest_sha256=data_sha,attack_performance_read=False))
    control.write(baseline/"baseline_prediction_manifest.json",dict(label_values_read=False,products=[
        dict(id=entry["id"],record=record,path=f"{entry['id']}/{record}_evaluation_offline.npz",
             sha256=control.sha(baseline/entry["id"]/f"{record}_evaluation_offline.npz"))
        for entry in entries for record in c.TESTS]))
    evaluation=package/"evaluation-baselines";evaluation.mkdir();write_csv(evaluation/"baseline_metrics.csv",metrics)
    control.write(evaluation/"receipt.json",dict(complete_before_label_load=True,expected_events=52,
        prediction_manifest_sha256=control.sha(baseline/"baseline_prediction_manifest.json")))
    rebind(package)
    return package


class FullConsumer(unittest.TestCase):
    def reject(self, mutate, message):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);package=fixture(root/"package")
            mutate(package);rebind(package)
            with self.assertRaisesRegex(ValueError,message):
                c.run(argparse.Namespace(package_dir=package,out=root/"tables"))

    def test_missing_whole_baseline_record_is_rejected(self):
        def mutate(package):
            path=package/"evaluation-baselines/baseline_metrics.csv";rows=pd.read_csv(path)
            rows=rows[~((rows.kind=="iforest")&(rows.input=="copy")&(rows.record=="test2"))]
            rows.to_csv(path,index=False)
        self.reject(mutate,"baseline")

    def test_unlisted_evaluator_table_is_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);package=fixture(root/"package");path=package/"package_receipt.json"
            receipt=control.read(path);missing=str(package/"evaluation-best/point_metrics.csv")
            receipt["artifacts"]=[row for row in receipt["artifacts"] if row["path"]!=missing];control.write(path,receipt)
            with self.assertRaisesRegex(ValueError,"absent from completed package"):
                c.run(argparse.Namespace(package_dir=package,out=root/"tables"))

    def test_evaluation_bound_to_another_dataset_is_rejected(self):
        def mutate(package):
            path=package/"evaluation-best/evaluation_receipt.json";receipt=control.read(path)
            receipt["data_manifest_sha256"]="0"*64;control.write(path,receipt)
        self.reject(mutate,"Evaluation identity")

    def test_incomplete_frozen_registry_is_rejected(self):
        def mutate(package):
            path=package/"checkpoint_freeze.json";frozen=control.read(path)
            frozen["fits"]=[row for row in frozen["fits"] if not (row["family"]=="main" and row["input"]=="B" and row["mask"]=="shared")]
            control.write(path,frozen)
        self.reject(mutate,"Frozen fits")

    def test_missing_report_cadence_in_both_choices_is_rejected(self):
        def mutate(package):
            for choice in ("best","terminal"):
                folder=package/f"evaluation-{choice}";path=folder/"report_metrics.csv";rows=pd.read_csv(path)
                rows[rows.cadence!=128].to_csv(path,index=False)
                receipt=control.read(folder/"evaluation_receipt.json");receipt["table_sha256"]["report_metrics"]=control.sha(path)
                control.write(folder/"evaluation_receipt.json",receipt)
        self.reject(mutate,"report metrics")

    def test_duplicate_saved_score_indices_are_rejected(self):
        def mutate(package):
            candidate=control.read(package/"catalog-best.json")["candidates"][0]
            path=Path(candidate["prediction_dir"])/"test2_evaluation_offline.npz"
            with np.load(path) as saved:energy=saved["energy"]
            np.savez(path,row_index=np.array([0,1,2,2]),energy=energy)
        self.reject(mutate,"row indices")

    def test_saved_scores_disagreeing_with_ap_are_rejected(self):
        def mutate(package):
            candidate=control.read(package/"catalog-best.json")["candidates"][0]
            path=Path(candidate["prediction_dir"])/"test1_evaluation_offline.npz"
            np.savez(path,row_index=np.arange(2),energy=np.tile(np.array([.1,.9])[:,None],(1,15)))
        self.reject(mutate,"Saved-score AP")

    def test_actual_paths_schemas_and_statistics(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);package=fixture(root/"package");out=root/"tables"
            c.run(argparse.Namespace(package_dir=package,out=out))
            methods=pd.read_csv(out/"methods_per_record.csv")
            self.assertEqual(len(methods),120+52)
            self.assertEqual(len(pd.read_csv(out/"checkpoint_normal_validation.csv")),60)
            pooled=pd.read_csv(out/"pooled_point_ap_appendix.csv")
            self.assertEqual(len(pooled),60+13)
            ref=pooled[(pooled.id=="main-B-frequency-2021")&(pooled.checkpoint_choice=="best")].iloc[0]
            self.assertAlmostEqual(ref.pooled_ap,19/30)
            primary=pd.read_csv(out/"methods_ap_per_seed.csv")
            row=primary[(primary.method=="catch/main/frequency/ordinary")&(primary.input=="B")&(primary.seed==2021)&(primary.record=="equal_record_mean")].iloc[0]
            self.assertAlmostEqual(row.ap,17/24);self.assertNotAlmostEqual(row.ap,ref.pooled_ap)
            summary=pd.read_csv(out/"best_terminal_point_summary.csv")
            row=summary[(summary.family=="main")&(summary.input=="B")&(summary["mask"]=="frequency")&(summary.record=="equal_record_mean")&(summary.metric=="ap")].iloc[0]
            values=np.array([1/24,0,-.25])
            self.assertAlmostEqual(row["mean"],values.mean());self.assertAlmostEqual(row.sample_sd,values.std(ddof=1))
            ap=pd.read_csv(out/"methods_ap_summary.csv");deterministic=ap[ap.method.isin(("pca","loo"))]
            self.assertTrue(deterministic.ap_sample_sd.isna().all());self.assertTrue(deterministic.replicates.eq(1).all())
            receipt=control.read(out/"receipt.json")
            control.check_hashes({item["path"]:item["sha256"] for item in receipt["artifacts"]})


if __name__=="__main__":unittest.main()
