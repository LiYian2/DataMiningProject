# Normal pilot Monte Carlo draw selection

All ten MC diagnostics and corresponding job receipts completed successfully. The frozen `campaign mc-select` selected **8 draws for all project cells**. Training and prediction retain model-example cap32; no execution wrapper or scientific core was changed.

Each diagnostic uses all 432 fixed normal validation windows, comparing draws 0–7 with draws 8–15 and their 16-draw union. The predeclared rule selects 16 globally if any cell has disjoint-eight q99 decision flips greater than 0.005 or score relative RMS difference greater than 0.05. All ten cells remain below both thresholds. The validation q99 is a diagnostic quantity, not an independently calibrated alarm threshold.

| Cell | Disjoint-eight q99 flips | Max eight-vs-sixteen flips | Relative score RMS difference | Recommended draws |
|---|---:|---:|---:|---:|
| access-controller-hidden | 0.00018084491 | 9.9464699e-05 | 0.0061426376 | 8 |
| access-controller-visible | 1.8084491e-05 | 1.8084491e-05 | 0.00027341055 | 8 |
| access-copy-hidden | 0.0002983941 | 0.00015371817 | 0.0065528921 | 8 |
| access-copy-visible | 2.7126736e-05 | 1.8084491e-05 | 0.00026202468 | 8 |
| main-B-frequency | 0.00015371817 | 9.9464699e-05 | 0.0055892155 | 8 |
| main-B-shared | 9.9464699e-05 | 5.4253472e-05 | 0.0052343814 | 8 |
| main-controller-frequency | 9.9464699e-05 | 8.1380208e-05 | 0.0050445991 | 8 |
| main-controller-shared | 0.00016276042 | 0.00010850694 | 0.0042212173 | 8 |
| main-copy-frequency | 0.00016276042 | 8.1380208e-05 | 0.0058390761 | 8 |
| main-copy-shared | 0.00011754919 | 8.1380208e-05 | 0.00539875 | 8 |

The checkpoint, data-manifest, and MC-source hashes were checked against the selected U8000 normal pilot fits before draw selection. `MANIFEST.json` inventories 31 exact-byte artifacts: ten diagnostics, ten submission ledgers, ten successful job receipts, and `selection/draws.json`. All transferred SHA256 values were verified locally, and existing evidence was not overwritten.

The ten diagnostics were submitted on the existing two container GPU queues (tsp IDs 21–25 on each queue), using two CPU threads per worker and unchanged S3 capacity. Source commit: `c1e9c6b3c0220d2f4b0864d11ae5a4ec58ad6ce4`. Timing fields describe these co-scheduled diagnostics; they are not isolated latency measurements.

No attack predictions were read. The 30 formal fits remain for the root to submit after committing this selection evidence.
