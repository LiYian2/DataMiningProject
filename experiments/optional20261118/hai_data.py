"""Frozen inputs for the optional HAI study. The main prepared arrays stay read-only."""
from pathlib import Path
import json

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from experiments.redesign20261118 import data
from experiments.redesign20261118.model import stable_seed

R = Path("results/redesign20261118").resolve()
PREP = R / "prepared-v2"
OUT = Path("results/optional20261118/hai-v1").resolve()
EXTRA = ("DM-TWIT-03", "DM-TWIT-05", "DM-CIP-STEP1", "DM-CIPH-STEP1")
DUPLICATE = (*data.COPY_SOURCES, "P1_LCV01D", "P1_PCV01D", "P1_PCV02D", "P1_PP04SP")
WIDTH = {"B": 29, "controller": 32, "copy": 32, "donor": 32, "wide": 36, "widecopy": 36}
L = 256


def metadata():
    assert data.sha256(PREP / "manifest.json") == "f603b177523bb82ee710fe97a395cd6c595a5f7f40265b6c0eab295fb50efe3f"
    return data.load_manifest(PREP)


def verified_array(manifest, record, filename):
    name = f"{record}/{filename}.npy"
    assert data.sha256(PREP / name) == manifest["array_sha256"][name], name
    return np.load(PREP / name, mmap_mode="r", allow_pickle=False)


def prepare_wide(records):
    manifest = metadata()
    root = OUT / "wide"
    root.mkdir(parents=True, exist_ok=True)
    scaler = StandardScaler()
    def columns(record):
        name = f"haiend-23.05/end-{record}.csv"
        path = Path(manifest["raw_root"]) / name
        assert data.sha256(path) == manifest["raw_sha256"][name]
        raw = pd.read_csv(path, usecols=["Timestamp", *EXTRA])
        index = verified_array(manifest, record, "end_row_indices")
        selected = raw.iloc[index]
        ts = pd.to_datetime(selected["Timestamp"]).to_numpy(dtype="datetime64[ns]")
        assert np.array_equal(ts, verified_array(manifest, record, "timestamps"))
        x = selected[list(EXTRA)].to_numpy(dtype=np.float64)
        assert np.isfinite(x).all(), f"missing extra inputs in {record}"
        return x
    normals = {record: columns(record) for record in ("train1", "train2")}
    for record, x in normals.items():
        for a,b in data.split_segments(manifest, record, "fit"):
            scaler.partial_fit(x[a:b])
    config = dict(columns=EXTRA, means=scaler.mean_.tolist(), scales=scaler.scale_.tolist(), fit_rows=int(scaler.n_samples_seen_))
    hashes = {}
    for record in records:
        path = root / f"{record}.npy"
        x = normals[record] if record in normals else columns(record)
        scaled = scaler.transform(x).astype(np.float32)
        if path.exists():
            assert np.array_equal(scaled, np.load(path, mmap_mode="r"))
        else:
            np.save(path, scaled, allow_pickle=False)
        hashes[record] = data.sha256(path)
    dest = root / ("attack.json" if "test1" in records else "normal.json")
    data.write_json(dest, dict(scaler=config, arrays=hashes))


class Windows:
    """Create an exact view of one contiguous reconstruction window."""
    def __init__(self, manifest, record, split, view):
        self.record, self.split, self.view = record, split, view
        source = view if view in data.COLUMNS_BY_VIEW else ("B" if view == "widecopy" else "controller")
        self.x = verified_array(manifest, record, source)
        self.shape = (len(self.x), WIDTH[view])
        if view == "wide":
            root = OUT / "wide"
            index = json.loads((root / ("attack.json" if record.startswith("test") else "normal.json")).read_text())
            path = root / f"{record}.npy"
            assert data.sha256(path) == index["arrays"][record]
            self.extra = np.load(path, mmap_mode="r")
        if view == "donor":
            if record in ("train1", "train2"):
                self.bank = self.x
                self.ranges = data.split_segments(manifest, record, split)
                self.same_run = True
            else:
                # Separate normal fit banks assigned by fixed run number.
                bank = "train1" if record.endswith(("1","3")) else "train2"
                self.bank = verified_array(manifest, bank, "controller")
                self.ranges = data.split_segments(manifest, bank, "fit")
                self.same_run = False

    def donor_start(self, start):
        ranges = []
        for a,b in self.ranges:
            hi = b-L+1
            intervals = [(a, min(hi, start-4*L+1)), (max(a,start+4*L), hi)] if self.same_run else [(a,hi)]
            ranges.extend((lo,end) for lo,end in intervals if end>lo)
        total = sum(end-lo for lo,end in ranges)
        if total <= 0:
            raise ValueError("no eligible donor window")
        rank = stable_seed("normal-donor-v1", self.record, self.split, int(start)) % total
        for lo,end in ranges:
            if rank < end-lo:
                return lo+rank
            rank -= end-lo
        raise AssertionError("invalid donor index")

    def __getitem__(self, window):
        x = self.x[window]
        if self.view == "wide":
            return np.column_stack((x, self.extra[window]))
        if self.view == "widecopy":
            return np.column_stack((x, x[:, [data.BASE_COLUMNS.index(c) for c in DUPLICATE]]))
        if self.view == "donor":
            assert window.stop-window.start == L
            start = self.donor_start(window.start)
            return np.column_stack((x[:, :29], self.bank[start:start+L,29:]))
        return x
