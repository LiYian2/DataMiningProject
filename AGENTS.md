# Research workspace instructions

The user explicitly requires meaningful progress to be committed to Git.

- Inspect Git status and recent history when starting work. Preserve unrelated changes.
- Before a new experiment round, commit the frozen source, configuration and protocol. After a meaningful result or diagnosis, commit the job ledger, readable conclusions and relevant small evidence summaries.
- Do not finish a completed milestone with its source and documentation left uncommitted. Report the commit hash and any intentional remaining changes.
- Keep datasets, environments, neural checkpoints and bulk result arrays outside Git. Record their paths and integrity metadata in the experiment documentation.
- CATCH is a submodule with a local runtime branch. Commit changes inside CATCH first, refresh the portable runtime bundle described in `experiments/GIT_WORKFLOW.md`, then commit the parent pointer. Preserve upstream history.
- Repository migration must include Git metadata or verified bundles for both the parent and CATCH. Copying ordinary files alone does not preserve history.
- Keep code and documentation small and readable. Run checks appropriate to the change; Git/documentation work does not justify rerunning unchanged GPU experiments.
- Use dm1 and authorized compute allocations. Never train or run heavy analysis on the login node. Respect the latest user instructions about Slurm or the allocated container.

Current research status: `experiments/CONTINUATION.md`.
