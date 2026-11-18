# Calibration downstream controller launch

The unique downstream-only controller started on the allocated container at 2026-11-18 13:15:18 UTC, PID1521728, from committed source d53c43b. Its first accepted status is WAIT_FITS: zero of six complete, five RUNNING and label4021 PENDING. stderr was empty. All six fits had already been submitted by the root scheduler; this launch does not submit fits or alter queue capacity.

`immutable/` preserves launch intent, launch receipt, source/freeze contract and the 17-task downstream plan. `observed/` contains explicitly timed copies of live status/journal/stderr and a prior read-only fit metadata snapshot. Their archived bytes are immutable observations; the remote live files will continue changing. The final controller/package acceptance will be archived separately after every predecessor completes.

Remote control directory: `/hpc2ssd/JH_DATA/spooler/wchen330/DataMiningProject-redesign-20261118/results/swat20261118/calibration-v1-post-control`. Its status and journal are the sole ongoing watcher for this module. No test values or attack performance were inspected during launch.
