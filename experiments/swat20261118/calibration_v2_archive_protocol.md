# V2 calibration small-original archive

This independent read-only consumer runs only after the native final package, outer complete job and downstream controller acceptance all succeed. It changes no producer, result or controller source and does not submit work. Its sources must be committed before use.

```sh
.venv/bin/python -B -m experiments.swat20261118.calibration_v2_archive \
  --package-dir results/swat20261118/calibration-v2 \
  --control-dir results/swat20261118/calibration-v2-post-control \
  --expected-package-sha OBSERVED_FINAL_PACKAGE_SHA > fresh-local-capture.tar.gz
```

The existing `calibration_archive` performs the original three-level acceptance and captures the six-fit package, completed jobs, submissions and controller originals. The v2 layer independently verifies its captured bytes while composing a single archive and additionally selects the old package freeze/commands, the five real failed native attempts and their small outputs from the v2 model-freeze lineage. The previous successful freeze wrapper/submission is included. All required predecessor descriptors must agree between the model freeze and final artifact list; the final recovery audit must identify three numerical failures, two recorder failures and six fresh fits. The five failed outer jobs/submissions are already included by the base archive.

Pickled scalers, full `scaler_parameters.json`, checkpoints, RNG states and bulk arrays remain remote with SHA/size/path metadata. They are not read again by this archive; the final controller/audit's completed verification is the stated basis. Small copied originals are read once per capture and matched with their recorded hashes. The base inventory is preserved as `base_archive_inventory.json`; the combined `archive_inventory.json` covers all copied bytes and identifies the archive source. Terminal wrapper logs without native artifact hashes retain their capture SHA as archival observations. Root-owned retirement/cancellation records stay in their existing separate evidence directories and are not treated as numerical failures or completed fits.

The tar is streamed over the existing authorized SSH connection to a fresh local temporary file. Local acceptance checks every member against the combined inventory before committing only small originals, a concise interpretation and their final evidence hash manifest. Preserve the producer's original PNG/PDF and CSV inputs; no chart regeneration or scientific recomputation occurs during capture.
