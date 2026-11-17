# Normal baseline latency, Slurm 13989780

Completed on `gpu3-9`, Intel Xeon Platinum 8358P, with two CPU threads. An A40 was allocated only to select the same host as the neural benchmark; all baseline operations stayed on CPU. Source: `3264ad4a8cf760a2f6f9757e04ff7fc2fac16160`.

The existing PCA3/IF9/LOO1 fits each received five warmups and the same fifty train1/train2 validation windows. One request starts with a cached physical-unit 256-point window and includes original scaling/view creation, point scoring, last-256 report maximum, and available trailing-64 target ranks. No models were retrained; no calibration or attack labels were used.

| Candidate | Median request ms | p95 request ms |
|---|---:|---:|
| iforest-B-2021 | 21.743618 | 22.135381 |
| iforest-B-3021 | 21.862214 | 22.156363 |
| iforest-B-4021 | 21.935867 | 22.250136 |
| iforest-controller-2021 | 21.907340 | 22.333328 |
| iforest-controller-3021 | 21.865244 | 22.188808 |
| iforest-controller-4021 | 21.780747 | 21.905491 |
| iforest-copy-2021 | 21.856055 | 22.383656 |
| iforest-copy-3021 | 22.159386 | 22.381536 |
| iforest-copy-4021 | 21.940409 | 22.359465 |
| loo-B-0 | 0.132081 | 0.137981 |
| pca-B-0 | 0.360542 | 0.377691 |
| pca-controller-0 | 0.352027 | 0.372588 |
| pca-copy-0 | 0.377794 | 0.394551 |

The durable job took 23.52 s; setup outside timed requests took 9.28 s. Process peak RSS was 879,336 KiB. All numerical thread pools reported two threads; Isolation Forest retained its default sequential scoring context. This is a shared-host measurement, not an exclusive-host guarantee.

All 28 result hashes were independently checked: the top receipt and table plus thirteen candidate receipts and thirteen measurement CSVs. All 650 measured requests used the declared shared window identities. Raw measurement CSVs remain remote; this directory contains only small receipts and summaries.

LOO totals include the additional fit-RMS normalization and second stable target ordering; PCA has one target ordering; Isolation Forest has no target-residual ranking. The batching convention does not impose a native history requirement or detection delay on these point models. Historical LOO training time was not recorded and remains unavailable.
