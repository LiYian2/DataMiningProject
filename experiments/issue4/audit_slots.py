"""Identify explicit numerical duplicates of each scored target on the complete fit data."""
import os
import numpy as np
from base import EXTRAS, NORMAL, OUT, ROOT, checked, read, receipt, save


def main():
    machine = receipt()
    out = OUT/f"slot-audit-{os.environ['SLURM_JOB_ID']}"
    out.mkdir(exist_ok=False)
    cols = read(NORMAL/"columns.json")
    assert cols["extra"] == EXTRAS
    reference = read(ROOT/"experiments/repeatability/FREEZE.json")["input_sha256"]
    # An exact direct copy must match on every fit row, including this fixed subset.
    # Confirm every survivor against both entire fit prefixes.
    survivors = {j:set(range(32))-{j} for j in range(15)}
    for r in (1,2):
        path = NORMAL/f"train{r}_real.npy"
        checked(path,reference)
        fit = np.load(path,mmap_mode="r")[:196608,:32]
        sample = fit[::127]
        for j in survivors:
            survivors[j] = {k for k in survivors[j] if np.array_equal(sample[:,k],sample[:,j])
                            and np.array_equal(fit[:,k],fit[:,j])}
    result = {cols["targets"][j]:[cols["all"][k] for k in sorted(v)] for j,v in survivors.items()}
    save(out/"receipt.json",dict(**machine,fit_rows=393216,nonpadding_columns=32,
        exact_other_columns=result,known_added_copy_indices=[29,30,31],all_clear=not any(survivors.values())))
    assert not any(survivors.values()), "A direct numerical alias needs investigation before evaluation."


if __name__ == "__main__":
    main()
