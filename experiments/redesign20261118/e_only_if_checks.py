"""Analytic contracts and a small synthetic full-stage E-only IF check."""
from __future__ import annotations

import csv
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from . import e_only_if as e
from .data import COLUMNS_BY_VIEW


class ExtraChecks(unittest.TestCase):
    def test_only_extra_columns_enter_model(self):
        values=np.full((4,32),np.nan,dtype=np.float32)
        values[:,29:]=np.arange(12).reshape(4,3)
        np.testing.assert_array_equal(e.extra_values(values,COLUMNS_BY_VIEW["controller"]),values[:,29:])
        with self.assertRaises(ValueError):e.extra_values(values,COLUMNS_BY_VIEW["copy"])

    def test_release_clock_partial_and_maximum(self):
        points=np.arange(777,dtype=np.float64)
        release=e.release_scores(points,[(0,777)],256)
        np.testing.assert_array_equal(release["q"],[255,511,767,776])
        np.testing.assert_array_equal(release["score"],[255,511,767,776])
        np.testing.assert_array_equal(release["complete_report"],[False,True,True,False])
        points[255]=1e6;points[776]=2e6
        release=e.release_scores(points,[(0,777)],256)
        diagnostic=e.calibration_diagnostics({"normal":release},{"normal":[(0,777)]},bootstrap_draws=0)
        self.assertEqual(diagnostic["complete_reports"],2)
        self.assertEqual(diagnostic["partial_reports"],2)
        self.assertLess(max(row["threshold"] for row in diagnostic["operating_points"]),768)
        self.assertEqual(release["score"].dtype,np.float64)

    def test_gate_is_first_before_test_access(self):
        with tempfile.TemporaryDirectory() as temp, patch.object(e,"package_gate",side_effect=ValueError("incomplete")), \
             patch.object(e,"load_prepared") as load, patch.object(e,"validate_fit") as validate:
            destination=Path(temp)/"attack"
            with self.assertRaisesRegex(ValueError,"incomplete"):
                e.attack("unread-data","unread-fit","receipt",destination)
            load.assert_not_called();validate.assert_not_called()
            self.assertFalse(destination.exists())

    def test_native_scores_and_released_state_are_distinct(self):
        points=np.zeros(777);points[270]=4
        events=[dict(record="test1",attack_id="a",start_index=268,end_exclusive=280,label_duration_points=12)]
        point=e.point_events(points,1,events)[0]
        report=e.report_events(e.release_scores(points,[(0,777)],256),1,[(0,777)],events)[0]
        self.assertTrue(point["native_timely"])
        self.assertFalse(report["timely"])
        self.assertFalse(report["clock_possible"])
        self.assertEqual(report["held_alarm_event_fraction"],0)


def fixture(root):
    root.mkdir();rng=np.random.default_rng(173)
    records={};artifacts={};events=[]
    n=1536
    for number,record in enumerate(e.NORMAL_RUNS+e.EVALUATION_RUNS):
        folder=root/record;folder.mkdir()
        values=rng.normal(size=(n,32)).astype(np.float32)
        stamps=np.datetime64("2026-01-01","ns")+np.arange(n).astype("timedelta64[s]")
        np.save(folder/"controller.npy",values);np.save(folder/"timestamps.npy",stamps)
        if record in e.NORMAL_RUNS:
            splits={name:{"segments":[bounds]} for name,bounds in (("fit",[0,512]),("validation",[512,1024]),("calibration",[1024,n]))}
        else:splits={"evaluation":{"segments":[[0,n]]}}
        records[record]={"splits":splits}
        if record.startswith("test"):
            truth=np.zeros(n,dtype=np.uint8)
            for i in range(14 if record=="test1" else 38):
                a=10+i*20;b=a+5;truth[a:b]=1
                events.append(dict(record=record,attack_id=f"{record}-{i:02d}",start_index=a,end_exclusive=b,
                                   label_duration_points=5,P1_scope="in_scope"))
            np.save(folder/"labels.npy",truth)
        for path in folder.glob("*.npy"):artifacts[str(path.relative_to(root))]=e.sha256(path)
    e.write_csv(root/"events.csv",events);artifacts["events.csv"]=e.sha256(root/"events.csv")
    e.write_json(root/"manifest.json",dict(columns_by_view=COLUMNS_BY_VIEW,records=records,array_sha256=artifacts))


class FullStages(unittest.TestCase):
    def test_normal_only_fit_then_authenticated_attack(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);data=root/"prepared";fixture(data)
            fitted=root/"fit";results=root/"results"
            with patch.object(e,"load_prepared",wraps=e.load_prepared) as loaded:
                manifest=e.fit_normal(data,fitted,threads=1)
            self.assertEqual([call.args[2] for call in loaded.call_args_list],["train1","train2"])
            self.assertFalse(manifest["attack_features_read"])
            self.assertEqual(manifest["complete_calibration_reports"],{"128":4,"256":2})
            artifact=root/"main-complete.txt";artifact.write_text("synthetic complete package")
            receipt=root/"main-package.json"
            e.write_json(receipt,dict(status="COMPLETED",artifacts=[dict(path=str(artifact),sha256=e.sha256(artifact))]))
            result=e.attack(data,fitted,receipt,results)
            self.assertEqual(result["status"],"COMPLETED")
            self.assertTrue(result["all_predictions_precede_label_load"])
            counts={"point_metrics":12,"point_events":156,"report_metrics":144,"report_events":1872}
            for name,count in counts.items():
                with (results/f"{name}.csv").open() as stream:rows=list(csv.DictReader(stream))
                self.assertEqual(len(rows),count,name)
                self.assertEqual(result["table_sha256"][name],e.sha256(results/f"{name}.csv"))
            artifact.write_text("tampered")
            with patch.object(e,"load_prepared") as loaded:
                with self.assertRaisesRegex(ValueError,"artifact changed"):
                    e.attack(data,fitted,receipt,root/"blocked")
                loaded.assert_not_called()
            self.assertFalse((root/"blocked").exists())


if __name__=="__main__":unittest.main()
