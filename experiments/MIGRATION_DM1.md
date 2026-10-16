# Migration to dm1

Target: aiaa3111_l02_011, ~/dm. Source dm / aiaa3111_l02_010 retained.
Code, both Git repositories, datasets, normal-data caches, results, logs, and all
checkpoints were copied. No missing or differing entries in the 2861-entry project
inventory; SHA256 verified for 2787 files including SWAT.csv. Other large files were
checked by size. No project symlink points to the old account.

Python 3.13.16 and uv 0.13.0 are installed under this account. The environment was
rebuilt from uv.lock with --offline --frozen --extra baselines. All 115 package
versions match the source. Dependency compatibility, scientific/CATCH imports,
tiny CPU FFT, and 2213 CATCH source-file snapshot hashes passed. GPU execution
has not been tested during migration. Slurm sbatch --test-only passed; no training
jobs were submitted.

Use explicit uv path in noninteractive shells:

```sh
cd ~/dm
~/.local/bin/uv sync --frozen --extra baselines
```

Historical result metadata, logs and job IDs retain their original account paths
and identities. Treat those as historical provenance, not new dm1 jobs. The copied
next_round_jobs.json includes old-account scheduler state; recheck dm1 before
continuing. The pending no-RevIN diagnostic-v2 was not submitted during migration.
Its current provenance snapshot is .cache/provenance/norevin-diagnostic-dm1-datasetdir.json and passes
on dm1 even with git unavailable in PATH. Use the dm1 absolute snapshot path when
submitting. Keep old failed experiments and successful reproduction results.

The main-thread automation and SSH configuration were not changed by migration.

Dataset layout update: CATCH/dataset is now a physical directory copied from the
root dataset directory. Both directories remain for their existing entry points.
Copy verification and SWAT.csv SHA256 passed. Preserve the original provenance
snapshot as historical evidence; use the current snapshot above for new jobs.
