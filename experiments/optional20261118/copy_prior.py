"""Fixed copy-source and prior-permutation follow-ups to the completed study.

This module never submits a job. Numerical training remains the frozen study
trainer; only an explicit redundant-input transform or prior edge set changes.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
import traceback

import numpy as np

from experiments.redesign20261118 import data

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SEEDS = (2021, 3021, 4021)
MASKS = ("frequency", "shared")
CHOICES = ("best", "terminal")
NEW_COPY_SETS = {
    "copy_lc_pc": ("P1_LCV01D", "P1_PCV01D", "P1_PCV02D"),
    "copy_cross_loop": ("P1_FCV03D", "P1_LCV01D", "P1_PCV01D"),
}
PERMUTATION_SEEDS = (19018, 19019)
PRIOR_STRENGTH = 0.02
SCHEMA = "optional-copy-prior-20261118-v1"
NORMAL_RECORDS = ("train1", "train2")
NORMAL_PREDICTIONS = (("train1", "calibration"), ("train2", "calibration"),
                      ("train3", "evaluation"), ("train4", "evaluation"))
ATTACK_PREDICTIONS = (("test1", "evaluation"), ("test2", "evaluation"))


def require(condition, message):
    if not condition:
        raise ValueError(message)


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def digest(value):
    return hashlib.sha256(canonical(value).encode()).hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    return data.sha256(Path(path))


def write(path, value, *, once=False):
    path = Path(path)
    if path.exists() and once:
        require(read(path) == value, f"Immutable receipt differs: {path}")
        return value
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    tmp.replace(path)
    return value


def check_hashes(values):
    for path, expected in values.items():
        require(Path(path).is_file() and sha(path) == expected, f"Bound artifact changed: {path}")


def copy_columns(copy_set):
    require(copy_set in NEW_COPY_SETS, "Unknown frozen copy set")
    sources = NEW_COPY_SETS[copy_set]
    require(len(set(sources)) == 3 and set(sources) <= set(data.BASE_COLUMNS) - set(data.TARGETS),
            "Copy sources must be three distinct existing non-target fields")
    # These D fields are actuator commands, not aliases of measured Z positions.
    allowed = {"P1_FCV01D", "P1_FCV02D", "P1_FCV03D", "P1_LCV01D", "P1_PCV01D", "P1_PCV02D"}
    require(set(sources) <= allowed, "A new semantic source needs a new protocol")
    return list(data.BASE_COLUMNS) + [f"copy::{name}" for name in sources]


def transform_copy(base, copy_set):
    """Append exact existing fit-standardized values; never fit another scaler."""
    copy_columns(copy_set)
    require(base.ndim == 2 and base.shape[1] == 29 and base.dtype == np.float32,
            "Copy transform requires prepared float32 B29")
    indices = [data.BASE_COLUMNS.index(name) for name in NEW_COPY_SETS[copy_set]]
    return np.column_stack((base, base[:, indices]))


def permutation_design(seed):
    """Permute the old known-node penalty matrix, retaining every exemption."""
    from experiments.redesign20261118.physical import design
    matrices, original = design()
    require(seed in (*PERMUTATION_SEEDS, 19017), "Permutation seed was not predeclared")
    known = [i for i, name in enumerate(data.BASE_COLUMNS) if name not in original["unknown_nodes"]]
    permutation = np.arange(29)
    permutation[known] = np.random.default_rng(seed).permutation(known)
    selected = matrices["physical"][np.ix_(permutation, permutation)]
    require(int(selected.sum()) == 260 and not np.diag(selected).any(), "Penalty edge count/diagonal changed")
    require(np.array_equal(np.sort(selected.sum(0)), np.sort(matrices["physical"].sum(0))) and
            np.array_equal(np.sort(selected.sum(1)), np.sort(matrices["physical"].sum(1))),
            "Permutation changed the row/column degree multiset")
    unknown = [i for i in range(29) if i not in known]
    require(not selected[unknown].any() and not selected[:, unknown].any(), "Unknown-node exemption changed")
    if seed == 19017:
        require(np.array_equal(selected, matrices["shuffled"]), "Original shuffle cannot be reconstructed")
    else:
        require(not np.array_equal(selected, matrices["physical"]) and not np.array_equal(selected, matrices["shuffled"]),
                "Predeclared permutation repeats an existing edge set; stop without replacement")
    return selected, dict(shuffle_seed=seed, permutation=permutation.tolist(),
        penalty_edges=260, columns=list(data.BASE_COLUMNS), groups=original["groups"],
        unknown_nodes=original["unknown_nodes"], exempt_cross_groups=original["exempt_cross_groups"],
        edges=[[data.BASE_COLUMNS[i], data.BASE_COLUMNS[j]] for i, j in zip(*np.where(selected))],
        semantics="Permuted known-node physical penalty matrix; exemptions move with known-node roles; unknown nodes stay fixed",
        strength=PRIOR_STRENGTH, strength_selection="Reuse the completed normal-only physical selection; no new strength search")


def new_candidates():
    rows = [dict(id=f"copy-{variant}-{mask}-{seed}", block="copy", variant=variant,
                 input="copy", mask=mask, access="ordinary", seed=seed)
            for variant in NEW_COPY_SETS for mask in MASKS for seed in SEEDS]
    rows += [dict(id=f"prior-shuffle{permutation}-{seed}", block="prior", variant=f"shuffle{permutation}",
                  input="B", mask="frequency", access="ordinary", seed=seed, permutation_seed=permutation,
                  strength=PRIOR_STRENGTH) for permutation in PERMUTATION_SEEDS for seed in SEEDS]
    require(len(rows) == 18 and len({r["id"] for r in rows}) == 18, "Optional matrix is incomplete")
    return rows


def specification():
    original = tuple(data.COPY_SOURCES)
    require(original == ("P1_FCV01D", "P1_FCV02D", "P1_FCV03D"), "Original copy contract changed")
    permutations = {str(seed): permutation_design(seed)[1] for seed in PERMUTATION_SEEDS}
    require(permutations["19018"]["edges"] != permutations["19019"]["edges"],
            "Predeclared permutations coincide; stop without replacement")
    return dict(schema=SCHEMA, original_copy_sources=list(original),
        added_copy_sources={k: list(v) for k, v in NEW_COPY_SETS.items()},
        copy_scope="Sensitivity among three fixed command-source sets; sets overlap and are not independent source samples",
        added_input_slots=[29, 30, 31], target_slots=list(range(15)), canonical_slots=list(range(32)),
        scaler="Append exact values in the original B fit-standardized coordinates; source mean/variance/scale unchanged",
        semantic_alias_rule="D command and Z measured valve position are distinct fields; numerical agreement is reported, not used to redefine aliases",
        permutations=permutations, candidates=new_candidates(),
        historical_results_already_observed=True, selection_uses_new_attack_results=False,
        checkpoint_choices=list(CHOICES), no_new_hyperparameter_search=True)


def checked_freeze(path):
    path = Path(path).resolve()
    frozen = read(path)
    require(frozen.get("status") == "FROZEN" and frozen.get("schema") == SCHEMA,
            "A committed optional source/design freeze is required")
    require(frozen["specification"] == specification(), "Frozen optional input/edge design differs")
    from .copy_prior_evaluate import sources
    require(set(frozen["source_sha256"]) == {str(p) for p in sources()}, "Frozen source set is incomplete")
    require(frozen["binding_sha256"], "Reference/data bindings are missing")
    check_hashes(frozen["source_sha256"])
    check_hashes(frozen["binding_sha256"])
    require(frozen["common"] == dict(length=256, updates=8000, batch_size=32, draws=8,
                                    data_manifest_sha256=sha(Path(frozen["data_dir"]) / "manifest.json")),
            "Optional fits must retain frozen common L/U/batch/draw settings")
    require({r["id"] for r in frozen["new_candidates"]} == {r["id"] for r in new_candidates()} and
            len(frozen["new_candidates"]) == 18, "Frozen optional candidate grid differs")
    for row in frozen["new_candidates"]:
        expected = next(r for r in new_candidates() if r["id"] == row["id"])
        require(all(row[k] == v for k, v in expected.items()), "Frozen candidate scientific identity differs")
    return frozen


def candidate(frozen, identifier):
    rows = [r for r in frozen["new_candidates"] if r["id"] == identifier]
    require(len(rows) == 1, "Unknown new optional fit")
    return rows[0]


def data_guards(root, records, *, labels=False):
    root = Path(root).resolve()
    manifest = data.load_manifest(root)
    names = [f"{record}/{name}" for record in records for name in ("B.npy", "timestamps.npy")]
    if labels:
        names += ["events.csv", "test1/labels.npy", "test2/labels.npy"]
    values = {str(root / name): manifest["array_sha256"][name] for name in names}
    check_hashes(values)
    return values


def normal_audit(root):
    """Describe source agreement on fit/validation only; never select a source."""
    inputs = data_guards(root, NORMAL_RECORDS)
    manifest = data.load_manifest(root)
    rows = []
    for record in NORMAL_RECORDS:
        array = data.load_view(root, record, "B")
        for split in ("fit", "validation"):
            segments = data.split_segments(manifest, record, split)
            values = np.concatenate([array[a:b] for a, b in segments])
            for variant, sources in NEW_COPY_SETS.items():
                transformed = transform_copy(values, variant)
                require(np.array_equal(transformed[:, :29], values), "Copy transform altered base observations")
                for j, source in enumerate(sources):
                    original = values[:, data.BASE_COLUMNS.index(source)]
                    require(np.array_equal(original, transformed[:, 29+j]), "Copy is not bit-exact")
                    rows.append(dict(record=record, split=split, copy_set=variant, slot=29+j, source=source,
                        points=len(values), bit_exact=True, target_name_or_semantic_alias=False,
                        equal_target_columns=[name for k, name in enumerate(data.TARGETS) if np.array_equal(original, values[:, k])],
                        variance=float(original.astype(np.float64).var()),
                        identical_values_do_not_establish_semantic_alias=True))
    return dict(status="COMPLETED", normal_only=True, attack_arrays_read=False,
                no_feature_selection=True, input_sha256=inputs, rows=rows)


def prior_step(matrix, strength):
    """The existing synchronous prior objective with only its selected edges changed."""
    import torch
    from experiments.redesign20261118 import train as base
    def step(model, optimizer, batch, targets, noise, dropout_seed, *, audit=False):
        model.train(); optimizer.zero_grad(set_to_none=True)
        output = model(batch, targets=targets, gumbel_noise=noise, dropout_seed=dropout_seed)
        mse = base.reconstruction_loss(output, batch, targets, model.config.target_count)
        selected = torch.as_tensor(matrix, device=output.logits.device)
        penalty = (2 * output.logits).sigmoid()[..., selected].mean()
        loss = mse + .005 * output.dcl + strength * penalty
        if not bool(torch.isfinite(loss)):
            raise FloatingPointError("Nonfinite optional permutation objective")
        diagnostic = base.gradient_audit(model, output, mse, targets) if audit else None
        metrics = dict(mse=float(mse.detach()), dcl=float(output.dcl.detach()),
                       loss=float(loss.detach()), prior_penalty=float(penalty.detach()))
        if audit:
            metrics.update(base.mask_statistics(output))
            gradient = torch.autograd.grad(strength * penalty, tuple(model.mask_generator.parameters()), retain_graph=True)
            metrics["prior_gradient_norm"] = float(torch.sqrt(sum(g.square().sum() for g in gradient)))
        loss.backward()
        for group in optimizer.param_groups:
            parameters = [p for p in group["params"] if p.grad is not None]
            norm = torch.nn.utils.clip_grad_norm_(parameters, float("inf"), error_if_nonfinite=True)
            metrics[group["name"] + "_gradient_norm"] = float(norm)
        optimizer.step()
        return metrics, diagnostic
    return step


@contextmanager
def training_adapter(row, declaration, out):
    """Process-local hooks; frozen source files and global data definitions stay intact."""
    from experiments.redesign20261118 import train as base
    originals = {name: getattr(base, name) for name in
                 ("normal_data", "source_hashes", "synchronous_step", "COLUMNS_BY_VIEW", "write_json")}
    def sources():
        return {**originals["source_hashes"](), "optional_copy_prior.py": sha(__file__),
                "optional_specification": digest(declaration)}
    def normal(root, view):
        if row["block"] != "copy":
            return originals["normal_data"](root, view)
        require(view == "copy", "Copy fit input identity differs")
        manifest, arrays, stamps, inputs = originals["normal_data"](root, "B")
        return manifest, {k: transform_copy(v, row["variant"]) for k, v in arrays.items()}, stamps, inputs
    def writer(path, value):
        if Path(path).resolve() == (Path(out)/"status.json").resolve() and value.get("status") == "COMPLETED":
            value = {**value, "status": "TRAINED_AWAITING_OPTIONAL_AUDIT"}
        originals["write_json"](path, value)
    base.source_hashes, base.normal_data, base.write_json = sources, normal, writer
    if row["block"] == "copy":
        base.COLUMNS_BY_VIEW = {**originals["COLUMNS_BY_VIEW"], "copy": copy_columns(row["variant"])}
    else:
        base.synchronous_step = prior_step(permutation_design(row["permutation_seed"])[0], row["strength"])
    try:
        yield
    finally:
        for name, value in originals.items():
            setattr(base, name, value)


def train_candidate(freeze_path, identifier, device="cuda:0", resume=False):
    frozen = checked_freeze(freeze_path); row = candidate(frozen, identifier)
    data_guards(frozen["data_dir"], NORMAL_RECORDS)
    reference = read(Path(row["reference_fit"])/"fit.json")
    require(sha(Path(row["reference_fit"])/"fit.json") == row["reference_fit_sha256"], "Pairing reference changed")
    out = Path(row["fit_dir"])
    declaration = dict(schema=SCHEMA, candidate={k: row[k] for k in next(x for x in new_candidates() if x["id"]==identifier)},
        design=specification(), freeze_sha256=sha(freeze_path), reference_fit_sha256=row["reference_fit_sha256"])
    out.mkdir(parents=True, exist_ok=True)
    write(out/"optional.json", declaration, once=True)
    if (out/"status.json").exists() and read(out/"status.json").get("status") == "COMPLETED":
        require(not resume, "Completed optional fit must not be extended")
        fit = read(out/"fit.json")
        require(fit.get("optional") == declaration and sha(out/"fit.json")==read(out/"status.json")["fit_sha256"],
                "Completed optional fit changed")
        return fit
    from experiments.redesign20261118 import train as base
    args = SimpleNamespace(data_dir=frozen["data_dir"], out=str(out), input=row["input"], mask=row["mask"],
        access="ordinary", length=256, updates=8000, seed=row["seed"], batch_size=32,
        validation_every=200, validation_draws=8, device=device, threads=2, resume=resume)
    stage="training"; fit=None
    try:
        with training_adapter(row, declaration, out):
            fit=base.train(args)
        stage="pairing_audit"
        for key in ("initial_state_sha256", "order_target_chain_sha256", "samples", "updates"):
            require(fit[key]==reference[key], f"Original/new fit pairing differs: {key}")
        fit.update(family="optional_copy_prior", optional=declaration)
        products={str(out/"optional.json"):sha(out/"optional.json")}
        if row["block"]=="prior":
            stage="normal_selected_density"
            from experiments.redesign20261118.inference import load_model
            from experiments.redesign20261118.physical import validation_density
            model,_=load_model(out/fit["best_checkpoint"],device=device)
            density=validation_density(model,frozen["data_dir"])
            fit["validation_density"]=density
            write(out/"density.json",density,once=True);products[str(out/"density.json")]=sha(out/"density.json")
        stage="write_final_receipts"
        write(out/"fit.json",fit)
        write(out/"status.json",dict(status="COMPLETED",stage="complete",updates=8000,
              best_update=fit["best_update"],fit_sha256=sha(out/"fit.json"),artifacts=products))
        return fit
    except BaseException:
        previous = read(out/"status.json") if (out/"status.json").exists() else {}
        if stage!="training" or previous.get("status") != "FAILED":
            write(out/"status.json",dict(status="FAILED",stage=stage,traceback=traceback.format_exc()))
        raise


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("design","normal-audit","train"))
    parser.add_argument("--freeze",type=Path)
    parser.add_argument("--candidate")
    parser.add_argument("--out",type=Path)
    parser.add_argument("--data-dir",type=Path)
    parser.add_argument("--device",default="cuda:0")
    parser.add_argument("--resume",action="store_true")
    args=parser.parse_args()
    if args.stage=="design":
        result=specification()
        if args.out:write(args.out,result,once=True)
    elif args.stage=="normal-audit":
        require(args.freeze is not None and args.out is not None,"normal-audit needs --freeze and --out")
        frozen=checked_freeze(args.freeze)
        result=normal_audit(frozen["data_dir"]);write(args.out,result,once=True)
    else:
        require(args.freeze is not None and args.candidate is not None,"train needs --freeze and --candidate")
        result=train_candidate(args.freeze,args.candidate,args.device,args.resume)
    print(json.dumps(dict(stage=args.stage,status=result.get("status","DEFINED"))))


if __name__=="__main__":
    main()
