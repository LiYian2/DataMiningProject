"""Synthetic metadata checks for A7; no datasets or models are accessed."""
import csv
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from . import implementation_table as a
from .inference_control import matrix


def fixture(root):
    source = root / "experiments/redesign20261118"; source.mkdir(parents=True)
    sources = {}
    for name in ("model.py", "train.py", "inference.py", "data.py"):
        path = source / name; path.write_text(f"# fixture {name}\n"); sources[str(path)] = a.sha(path)
    local_sources = {Path(path).name: value for path, value in sources.items()}
    common = dict(length=256, batch_size=32, updates=2000, draws=8, data_manifest_sha256="d" * 64)
    fits, inputs = [], {}
    for cell in matrix():
        folder = root / "fits" / cell["id"]; folder.mkdir(parents=True)
        n_vars = 29 if cell["input"] == "B" else 32
        model = dict(seq_len=256, n_vars=n_vars, mask_mode=cell["mask"], access=cell["access"], target_count=15,
            d_model=16, cf_dim=32, d_ff=64, e_layers=2, n_heads=2, head_dim=16, dropout=.2, head_dropout=.1)
        effective = dict(model, patch_size=16, patch_stride=8, patch_count=31, head_dropout_effective=0,
                         omitted_unused_released_modules=["norm", "rfftlayer", "final"])
        contract = dict(model_config=model, input=cell["input"], seed=cell["seed"], batch_size=32,
            validation_every=200, validation_draws=8, source_sha256=local_sources, data_manifest_sha256="d" * 64)
        fit = dict(family="mask" if cell["family"] == "main" else "access", input=cell["input"], mask=cell["mask"],
            access=cell["access"], seed=cell["seed"], normal_only=True, attack_arrays_read=False, length=256,
            updates=2000, best_update=200, parameters=1000+n_vars, contract=contract,
            best_checkpoint_sha256="a" * 64, final_checkpoint_sha256="b" * 64)
        a.write(folder / "fit.json", fit)
        a.write(folder / "config.json", dict(contract, effective_model=effective, parameters=1000+n_vars,
            optimizer="fixture optimizer", validation_aggregation="equal-run mean"))
        a.write(folder / "status.json", dict(status="COMPLETED", updates=2000))
        for path in folder.iterdir(): inputs[str(path)] = a.sha(path)
        fits.append(dict(cell, fit_dir=str(folder), checkpoints={
            "best":dict(update=200, checkpoint_sha256="a" * 64),
            "terminal":dict(update=2000, checkpoint_sha256="b" * 64)}))
    path = root / "checkpoint_freeze.json"
    a.write(path, dict(status="FROZEN", block="all", fits=fits, common=common, source_commit="fixture-commit",
                       source_sha256=sources, input_sha256=inputs))
    return path


def official_fixture(root):
    rows = []
    for profile in ("score", "label"):
        for seed in (2021, 3021, 4021):
            folder = root / "official" / f"{profile}-{seed}"; folder.mkdir(parents=True)
            historical = seed == 2021
            receipt = folder / ("admission.json" if historical else "fit.json"); a.write(receipt, {"fixture":True})
            row = dict(profile=profile, seed=seed, path=str(folder), mode="released", checkpoint_sha256="c"*64,
                scaler_sha256="s"*64, rng_sha256="r"*64,
                origin="historical_already_observed" if historical else "fresh_current_campaign")
            row.update(dict(admission_path=str(receipt), admission_sha256=a.sha(receipt)) if historical else dict(fit_sha256=a.sha(receipt)))
            rows.append(row)
    path = root / "official-freeze.json"
    a.write(path, dict(kind="mixed_origin_official_swat_freeze", allow_attack_evaluation=True, fits=rows, runtime={"fixture":True}))
    return path


class ImplementationChecks(unittest.TestCase):
    def test_complete_metadata_join_and_effective_values(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp); freeze = fixture(root); official = official_fixture(root)
            with patch.object(a, "ROOT", root): result = a.build(freeze, root / "table", official)
            self.assertEqual((result["main_fits"], result["main_method_cells"], result["official_identities"]), (30,10,6))
            self.assertFalse(result["actual_arrays_read"]); self.assertFalse(result["models_loaded"])
            with (root / "table/a7_methods.csv").open() as stream: methods = list(csv.DictReader(stream))
            self.assertTrue(all(row["head_dropout"] == "0.1" and row["head_dropout_effective"] == "0" for row in methods))
            with (root / "table/a7_fit_identities.csv").open() as stream: fits = list(csv.DictReader(stream))
            self.assertTrue(all(row["best_update"] == "200" and row["terminal_update"] == "2000" for row in fits))
            for row in result["artifacts"]: self.assertEqual(a.sha(row["path"]), row["sha256"])

    def reject(self, mutate, expression, rebind=False):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp); path = fixture(root); frozen = a.read(path)
            mutate(root, frozen)
            if rebind:
                frozen["input_sha256"] = {name:a.sha(name) for name in frozen["input_sha256"]}
            a.write(path, frozen)
            with patch.object(a, "ROOT", root), self.assertRaisesRegex(ValueError, expression):
                a.build(path, root / "table")

    def test_missing_whole_cell_is_rejected(self):
        self.reject(lambda root, frozen:frozen["fits"].pop(), "main30 identities")

    def test_changed_config_is_rejected(self):
        def mutate(root, frozen):
            path = Path(frozen["fits"][0]["fit_dir"]) / "config.json"; path.write_text("{}")
        self.reject(mutate, "metadata absent/changed")

    def test_changed_frozen_source_is_rejected(self):
        def mutate(root, frozen): Path(next(iter(frozen["source_sha256"]))).write_text("# changed")
        self.reject(mutate, "Frozen source changed")

    def test_effective_configuration_must_match_contract(self):
        def mutate(root, frozen):
            path = Path(frozen["fits"][0]["fit_dir"]) / "config.json"; config = a.read(path)
            config["effective_model"]["n_vars"] = 99; a.write(path, config)
        self.reject(mutate, "Effective/base model settings differ", rebind=True)

    def test_paired_capacity_must_match(self):
        def mutate(root, frozen):
            for entry in frozen["fits"]:
                if entry["family"] == "main" and entry["input"] == "B" and entry["mask"] == "shared":
                    for name in ("fit.json", "config.json"):
                        path = Path(entry["fit_dir"]) / name; value = a.read(path); value["parameters"] += 1; a.write(path,value)
        self.reject(mutate, "Paired mask/access capacity differs", rebind=True)


if __name__ == "__main__": unittest.main()
