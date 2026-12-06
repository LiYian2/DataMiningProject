"""Verify exact scientific source and pinned runtime across all job commits."""
import subprocess

from base import OUT, ROOT, read, receipt, save, sha

INDUSTRIAL_FREEZE = "9c37f61"
SYNTHETIC_FREEZE = "798f92a"


def git(*args):
    return subprocess.check_output(["git","-C",str(ROOT),*args],text=True).strip()


def tree_blob(commit, path):
    return git("rev-parse",f"{commit}:{path}")


def main():
    machine = receipt()
    fits = sorted((OUT/"industrial-v1/fits").glob("*/*/fit.json"))
    assert len(fits)==12
    names = ["experiments/issue4/"+s for s in ("industrial.py","views.py","base.py")]
    names.extend(["experiments/context/strict_mask_screen.py","experiments/context/trained_mask_model.py",
                  "experiments/evidence_paths/target_paths.py","experiments/reproduce/backbone_config.json",
                  "experiments/issue4/evaluate.py","experiments/issue4/INDUSTRIAL_PROTOCOL.md"])
    commits = {read(p)["source_commit"] for p in fits}
    commits.add(read(OUT/"industrial-v1/predictions/status.json")["source_commit"])
    for source in commits:
        for name in names:
            assert tree_blob(source,name)==tree_blob(INDUSTRIAL_FREEZE,name), (source,name)
        assert tree_blob(source,"CATCH")==tree_blob(INDUSTRIAL_FREEZE,"CATCH")
    working = {key:sha(ROOT/key) for key in names}
    for path in names:
        assert git("hash-object",path)==tree_blob(INDUSTRIAL_FREEZE,path)
    for path, h in read(ROOT/"experiments/reproduce/runtime_source.json").items():
        assert sha(ROOT/path)==h
    out=OUT/"industrial-v1/evaluation"
    save(out/"source_verification.json",dict(**machine, n_fits=len(fits),
        industrial_source=git("rev-parse",INDUSTRIAL_FREEZE),synthetic_source=git("rev-parse",SYNTHETIC_FREEZE),
        industrial_job_commits=sorted(commits), runtime_submodule=tree_blob(INDUSTRIAL_FREEZE,"CATCH"),
        verified_scientific_files=working, conclusion="Exact scientific source across staggered job start revisions."))


if __name__ == "__main__":
    main()
