# U8000 normal pilot budget selection

All ten normal pilot fits, fit status files, and job receipts completed successfully at U8000. The frozen `campaign budget-select --updates 8000` selected the predeclared maximum of 8000 updates; it did not establish convergence of every cell.

The four access cells satisfy the last-1000-update plateau rule. The six ordinary cells still improve by 1.66%–2.41%, above the fixed 1% threshold. This residual nonconvergence must remain visible in reporting.

| Cell | Best update | Best validation MSE | Last 1000 relative improvement | Plateau |
|---|---:|---:|---:|---|
| main-controller-frequency | 7800 | 0.003701923434 | 1.8744% | False |
| main-controller-shared | 7800 | 0.003689938748 | 2.2505% | False |
| main-copy-frequency | 7800 | 0.003704244348 | 2.1459% | False |
| main-copy-shared | 7800 | 0.003690001662 | 2.4090% | False |
| main-B-frequency | 7800 | 0.003692271249 | 1.6642% | False |
| main-B-shared | 7800 | 0.003708610476 | 1.8303% | False |
| access-controller-visible | 400 | 0.03988985954 | 0.0000% | True |
| access-controller-hidden | 5600 | 1.146072888 | 0.0000% | True |
| access-copy-visible | 400 | 0.03990091274 | 0.0000% | True |
| access-copy-hidden | 5600 | 1.144962382 | 0.0000% | True |

All candidates use seed 9001, L256, training batch32, and the original cap32 validation execution. Selection uses only normal validation MSE. No attack predictions were read.

The source and data hashes in all ten fit contracts matched the remote files before selection. `MANIFEST.json` inventories 53 exact-byte remote artifacts: ten fit/history/status triples, ten submission ledgers, ten successful job receipts, and the U8000 submission/selection files. Each transferred SHA256 was verified locally; existing evidence was not overwritten.

Selection ran from source commit `c1e9c6b3c0220d2f4b0864d11ae5a4ec58ad6ce4`. Scientific core, campaign, and MC code remained frozen. Neural checkpoints and bulk arrays remain remote. The 30 formal fits were not submitted by this selection task.
