"""Analytic case-selection, authentication and synthetic rendering checks."""
from __future__ import annotations

import csv
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from . import cases as c
from .data import COLUMNS_BY_VIEW
from .evaluate import report_schedule, write_csv, write_json


def events():
    result=[];origin=int(np.datetime64("2026-01-01","ns").astype(np.int64))
    for i in range(52):
        start=1000+i*10;duration=2500 if i==5 else 10
        result.append(dict(record="test1" if i<14 else "test2",attack_id=f"A{i:03d}",
            direct_eligible=i<13,direct_scored_targets="P1_FCV02Z;P1_FCV01Z" if i<13 else "",
            feature_start_ns=origin+start*c.SECOND,feature_end_exclusive_ns=origin+(start+duration)*c.SECOND,
            start_index=start,end_exclusive=start+duration,label_duration_points=duration))
    return result


def normal():
    n=4096;command=np.zeros(n,dtype=np.float32);command[1024:]=1
    timestamps=np.datetime64("2026-01-01","ns")+np.arange(n).astype("timedelta64[s]")
    return command,timestamps


class Rules(unittest.TestCase):
    def test_metadata_order_and_full_longest_extent(self):
        rows=events();selected=c.event_cases(list(reversed(rows)))
        self.assertEqual([row["attack_id"] for row in selected],["A000","A005"])
        self.assertEqual(selected[0]["targets"],["P1_FCV01Z","P1_FCV02Z"])
        longest=selected[1]
        self.assertEqual(longest["context_end_exclusive_ns"]-longest["context_start_ns"],(2500+6*c.LENGTH)*c.SECOND)
        self.assertEqual(longest["end_exclusive"]-longest["start_index"],2500)
        rows[6]["label_duration_points"]=2500
        self.assertEqual(c.event_cases(rows)[1]["attack_id"],"A005")

    def test_earliest_complete_stable_normal_switch_and_no_substitute(self):
        command,timestamps=normal();command[100:102]=1
        chosen=c.normal_case(command,timestamps,[(0,len(command))])
        self.assertEqual(chosen["switch_index"],1024)
        self.assertEqual(chosen["targets"],["P1_TIT01"])
        unavailable=c.normal_case(command,timestamps,[(0,1500),(1500,len(command))])
        self.assertFalse(unavailable["available"])
        self.assertFalse(c.normal_case(np.zeros_like(command),timestamps,[(0,len(command))])["available"])

    def test_registry_requires_only_metadata_and_normal_arrays(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);folder=root/"train3";folder.mkdir()
            command,timestamps=normal();array=np.zeros((len(command),32),dtype=np.float32);array[:,30]=command
            np.save(folder/"controller.npy",array);np.save(folder/"timestamps.npy",timestamps)
            write_csv(root/"events.csv",events())
            products=[root/"events.csv",folder/"controller.npy",folder/"timestamps.npy"]
            write_json(root/"manifest.json",dict(targets=list(c.TARGETS),columns_by_view=COLUMNS_BY_VIEW,
                records={"train3":{"splits":{"evaluation":{"segments":[[0,len(command)]]}}}},
                array_sha256={str(path.relative_to(root)):c.sha256(path) for path in products}))
            result=c.register(root,root/"registry.json")
            self.assertFalse(result["attack_features_read"])
            self.assertFalse(result["attack_predictions_read"])
            self.assertEqual(result["cases"][2]["switch_index"],1024)
            with self.assertRaisesRegex(ValueError,"immutable"):c.register(root,root/"registry.json")

    def test_plot_gate_precedes_all_reads(self):
        with patch.object(c,"package_gate",side_effect=ValueError("incomplete")),patch.object(c,"read") as read:
            with self.assertRaisesRegex(ValueError,"incomplete"):
                c.plot("data","registry","package","catalog","calibration","evaluation","out")
            read.assert_not_called()

    def test_fixed_reference_and_gap_breaks(self):
        row=dict(id="ref",family="main",input="B",mask="frequency",access="ordinary",seed=2021,checkpoint_choice="best")
        catalog=dict(length=256,checkpoint_choice="best",candidates=[row])
        self.assertEqual(c.fixed_reference(catalog),row)
        with self.assertRaises(ValueError):c.fixed_reference({**catalog,"checkpoint_choice":"terminal"})
        with self.assertRaises(ValueError):c.fixed_reference({**catalog,"candidates":[{**row,"seed":3021}]})
        groups=c.segments_for_plot(np.array([0,1,3,4])*c.SECOND,np.arange(4))
        self.assertEqual([len(t) for t,_ in groups],[2,2])


def synthetic_render(destination):
    destination=Path(destination);destination.mkdir(parents=True,exist_ok=True)
    command,timestamps=normal();n=len(command)
    array=np.tile(np.sin(np.arange(n)/80)[:,None],(1,32)).astype(np.float32);array[:,30]=command
    energy=np.tile((.1+.15*(np.sin(np.arange(n)/100)>0))[:,None],(1,15)).astype(np.float32)
    offline=dict(row_index=np.arange(n),available_at=np.minimum((np.arange(n)//256+1)*256-1,n-1),
                 energy=energy,mean_prediction=array[:,:15]+.1)
    predictions={"offline":offline};thresholds=dict(point_threshold=.2,reports={})
    for cadence in c.CADENCES:
        schedule=report_schedule([(0,n)],256,cadence)
        predictions[f"R{cadence}"]=dict(q=np.array([row["available_at"] for row in schedule]),
            score=np.array([energy[row["emit_start"]:row["emit_end_exclusive"]].mean(1).max() for row in schedule]),
            complete_report=np.array([row["complete_report"] for row in schedule]),
            segment_id=np.array([row["segment_id"] for row in schedule]))
        thresholds["reports"][str(cadence)]={"operating_points":[{"quantile":.95,"threshold":.22}]}
    return c.render_case(c.event_cases(events())[1],array,timestamps,predictions,thresholds,.95,destination)


class Rendering(unittest.TestCase):
    def test_synthetic_full_event_exports(self):
        with tempfile.TemporaryDirectory() as temp:
            result=synthetic_render(temp)
            self.assertTrue(result["full_event_extent_retained"])
            self.assertEqual(len(result["artifacts"]),3)
            for row in result["artifacts"]:
                self.assertGreater(Path(row["path"]).stat().st_size,1000)
                self.assertEqual(row["sha256"],c.sha256(row["path"]))

    def test_complete_authenticated_plot_path_and_tamper(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);data=root/"data";data.mkdir();pred=root/"pred";pred.mkdir();evaluation=root/"evaluation";evaluation.mkdir()
            command,timestamps=normal();n=len(command);arrays={};hashes={}
            for record in ("train3","test1","test2"):
                folder=data/record;folder.mkdir();array=np.zeros((n,32),dtype=np.float32);array[:,30]=command
                view="controller" if record=="train3" else "B"
                np.save(folder/f"{view}.npy",array if view=="controller" else array[:,:29]);np.save(folder/"timestamps.npy",timestamps)
                for path in folder.glob("*.npy"):hashes[str(path.relative_to(data))]=c.sha256(path)
                for mode in ("offline","R128","R256"):
                    path=pred/f"{record}_evaluation_{mode}.npz"
                    np.savez(path,placeholder=np.arange(3));arrays[str(path)]=c.sha256(path)
            write_csv(data/"events.csv",events());hashes["events.csv"]=c.sha256(data/"events.csv")
            write_json(data/"manifest.json",dict(targets=list(c.TARGETS),columns_by_view=COLUMNS_BY_VIEW,array_sha256=hashes,
                records={"train3":{"splits":{"evaluation":{"segments":[[0,n]]}}}}))
            registry=root/"registry.json";c.register(data,registry)
            reference=dict(id="ref",family="main",input="B",mask="frequency",access="ordinary",seed=2021,
                           checkpoint_choice="best",prediction_dir=str(pred))
            catalog=root/"catalog.json";write_json(catalog,dict(length=256,checkpoint_choice="best",candidates=[reference]))
            calibration=root/"calibration.json"
            write_json(calibration,dict(catalog_sha256=c.sha256(catalog),data_manifest_sha256=c.sha256(data/"manifest.json"),
                primary={"primary_quantile":.95},candidates={"ref":{"point_threshold":.2}}))
            offline=[dict(id="ref",record=row["record"],attack_id=row["attack_id"],detected=False) for row in events()]
            reports=[dict(**row,cadence=cadence,threshold_kind=kind,quantile=p) for row in offline for cadence in (128,256)
                     for kind,p in [("point_q99",None),*[("report",p) for p in (.9,.95,.975,.99,.995)]]]
            write_csv(evaluation/"offline_events.csv",offline);write_csv(evaluation/"report_events.csv",reports)
            receipt=dict(all_predictions_precede_label_load=True,expected_events=52,expected_eligible_events=13,
                data_manifest_sha256=c.sha256(data/"manifest.json"),catalog_sha256=c.sha256(catalog),calibration_sha256=c.sha256(calibration),
                prediction_sha256=arrays,table_sha256={name:c.sha256(evaluation/f"{name}.csv") for name in ("offline_events","report_events")})
            write_json(evaluation/"evaluation_receipt.json",receipt)
            products=[registry,catalog,calibration,*evaluation.iterdir(),*[Path(path) for path in arrays]]
            package=root/"package.json";write_json(package,dict(status="COMPLETED",artifacts=[dict(path=str(path),sha256=c.sha256(path)) for path in products]))
            with patch.object(c,"render_case",side_effect=lambda case,*args:dict(case=case["case"],synthetic_fixture=True)) as renderer:
                result=c.plot(data,registry,package,catalog,calibration,evaluation,root/"plots")
                self.assertEqual(renderer.call_count,3)
            self.assertEqual(result["status"],"COMPLETED")
            self.assertEqual(len(result["input_sha256"]),6)  # Both event rules choose test1; plus train3.
            self.assertEqual(set(result["full_failure_ledgers"]),{"offline_events","report_events"})
            (pred/"test1_evaluation_offline.npz").write_bytes(b"tamper")
            with patch.object(c,"load_npz") as loaded:
                with self.assertRaisesRegex(ValueError,"artifact changed"):
                    c.plot(data,registry,package,catalog,calibration,evaluation,root/"blocked")
                loaded.assert_not_called()


if __name__=="__main__":unittest.main()
