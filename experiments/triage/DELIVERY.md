# Delivery and publication

Local publishing checkout:
`/home/leo/Documents/Codex/2026-10-11/wo/work/dm-publish`.
Authoritative compute checkout:dm1 `~/dm`; SSH uses the user's existing config.
GitHub: https://github.com/LiYian2/DataMiningProject (private).

The initial local publication restored the verified0d05c3e parent bundle with46
commits and the full26ca0ae CATCH history with24 commits. The source archive audit
found no large dataset/checkpoint blobs or known credential patterns. These are
bounded checks, not a blanket secret-scan guarantee. The empty GitHub repository
was populated by non-force pushes to main and catch-runtime. A real recursive
clone fetched the correct submodule commit and produced clean worktrees.

GitHub credentials remain local. HPC receives incremental Git bundles and
fast-forwards only after a clean-status check; no login/token setup there is
needed. Final publication and clone verification receipts are stored in the
local `outputs/catch-triage/` companion directory, avoiding self-referential
commit-hash claims in this document.

## Evidence

The four successful packages are `cpu-v2`, `catch-v1`, `diagnosis-v1` and
`stream128-v1`, under dm1 `~/dm/results/triage/` and local
`/home/leo/Documents/Codex/2026-10-11/wo/outputs/catch-triage/`.
Their93 declared output products were individually SHA256 checked after download.
The CPU-v1 serialization failure is retained on dm1; its status/traceback is also
kept in the small evidence folder. The successful retry requires byte identity
for all27 previously computed products. Old research archives were not replaced.

`drift-companion` is a lightweight local description of saved arrays, not model
execution. It records its own source/input/output hashes and all120 target-block
rows, and does not modify the completed primary packages. Figures were visually
inspected. No data, model weights or environments were committed to GitHub.

## Reproduction scope

The fresh raw-data training/inference entry point and source/data acquisition
instructions remain in `../completion/READER_GUIDE.md`; the historical complete
workflow and portable replay evidence are unchanged. This follow-up additionally
requires the saved, hash-bound assets listed in FREEZE.json/STREAM_FREEZE.json.
After restoring them, sbatch scripts run from the project root on allocated nodes.
Output directories deliberately refuse overwrite. CPU-v2 is a repair retry and
also checks its savedCPU-v1 products; do not delete that fixture before replay.

Main scripts:run_cpu.py,run_catch.py,diagnose.py,run_stream.py. Normal transforms,
checkpoints and metadata are frozen; actual attack labels are evaluation-only.
The stream screen saves both prediction records before parsing their labels.
Train4's initial confirmation and later development reuse are explicitly distinct.
Final reporting/peer review and a human member's own rerun remain course work.
