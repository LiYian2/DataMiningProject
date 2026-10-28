# Git history and research checkpoints

## Local GitHub publication, 2026-10-28

The user authorized publication to the existing private repository
`https://github.com/LiYian2/DataMiningProject.git`. GitHub authentication stays on
the local workstation. `main` preserves the complete parent history; the separate
`catch-runtime` branch preserves all 24 CATCH commits through `26ca0ae`, including
upstream ancestry. The submodule URL now points to that repository so a recursive
clone can fetch the recorded gitlink without an extra bundle-import step.

The local publishing checkout is restored from verified complete bundles and
compared with dm1 before work. Pushes use explicit branches, without force.
Source transfers to dm1 use a Git bundle and a fast-forward after a clean-tree
check. Dataset, environments, checkpoints and bulk arrays remain excluded.
The historical upstream-plus-incremental-bundle recovery below is still valid
for old snapshots and is retained as a record of that earlier workflow.

## Diagnosis on 2026-10-17

Both dm and dm1 root repositories had an unborn `main`: no branch references,
no reflog commits, and no recoverable commit objects in `git fsck`. Their 32 loose
objects were consistent with previously staged files. Both CATCH repositories
retained the 23-commit official history through
`3647c69be5eb56649b072596cf89098e689e20c3`.

The available evidence therefore indicates that root commits had never been
created, rather than that the migration lost an existing root history. The old
README explicitly recorded initialization/staging without author configuration
or commits. This was a missed research workflow step. It does not mean that
previous experiments were rerun or that past commit dates can be reconstructed.

The original metadata and index were archived before changing anything. The first
root commit, `7892db198a20e302889a60743d9116052e01c74a`, records the actual previously
staged 24-file snapshot, with the current commit date. A following commit records
the accumulated experiments and present documentation. No old commit dates were
invented. dm was inspected read-only; new commits are made on dm1.

## CATCH compatibility history

The runtime branch `dm-runtime` now records the existing NumPy 2 and Slurm GPU
compatibility changes in commit `26ca0ae58905d133d53476fdd3f53172e8cdabf2`, descended
from the official revision. Committing did not alter the eight source files.
The root gitlink records that runtime commit; upstream `master` is preserved.

The runtime commit is local and is not present in the public upstream repository.
`patches/catch-runtime.bundle` carries it and its metadata, requiring the official
revision above. This avoids recording a submodule revision that can only be
recovered from one machine. The two readable `.patch` files remain available.

For a **fresh root clone** with an empty CATCH directory:

```sh
git submodule init
git clone https://github.com/decisionintelligence/CATCH.git CATCH
git -C CATCH fetch ../patches/catch-runtime.bundle refs/heads/dm-runtime
git submodule update --init --no-fetch
```

Ordinary `git submodule update --init` alone cannot fetch the local runtime commit
from public upstream. Import the included bundle first. The environment/data
preparer can then recognize the compatibility patches as already applied.

When changing CATCH later, commit on `dm-runtime`, regenerate the bundle from the
official revision through the new runtime branch, verify it with `git bundle
verify`, and stage both the bundle and CATCH pointer in the parent commit. Keep
the readable compatibility patches synchronized if their covered code changes.

## Subsequent experiment rounds

Commit a frozen implementation/configuration/protocol before submitting jobs.
After a completed milestone, commit the job ledger, conclusions and small evidence
summaries. Review the diff and perform necessary checks before committing; record
failures and stopping decisions along with positive results. Do not rewrite the
history merely to make unsuccessful experiments disappear.

Bulk arrays, datasets, weights, logs and `.venv` remain ignored. Their hashes and
locations are recorded in experiment manifests and the evidence-package inventory.
Existing A40 archives are immutable: this Git repair does not replace their
source snapshots or claim that today's commits existed when those jobs ran.

At the October17 recovery checkpoint, the remote repositories used the user's
existing local Git author settings, scoped to these two repositories, and the
root had no configured hosting remote. Since October28, publication is performed
from the local checkout described above. HPC still needs no hosting credentials.

## Portable backup and migration

The current backup directory is recorded in `results/git-recovery-latest.json`.
It includes the pre-commit metadata archive, complete `dm.bundle` and
`CATCH.bundle`, and the verification record. A local copy is kept under the
Codex workspace's `outputs/git-history/`. Full bundles can restore the source tree
without fetching the locally added runtime commit from GitHub:

```sh
git clone dm.bundle restored-dm
git clone CATCH.bundle restored-dm/CATCH
git -C restored-dm status --short
git -C restored-dm/CATCH status --short
```

Both status outputs should be empty. These bundles contain committed source and
history, not the separately stored data/results. Future migration should preserve
both repositories' `.git` directories or use current verified bundles, then
compare commit hashes and working-tree status on source and destination.
