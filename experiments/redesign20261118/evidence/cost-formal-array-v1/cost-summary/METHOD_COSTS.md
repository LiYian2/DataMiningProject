# Normal validation processing costs

All measurements use one cached raw 256-point window, two CPU threads, five warmups and fifty measured windows. Neural cells use the normal-selected seed2021 checkpoint and 8 draws; access cells evaluate all fifteen target views. Median and p95 describe request variation across these windows, not training-seed uncertainty.

| Method / input / seed | Processor | Median ms | p95 ms | Peak allocated MiB |
|---|---|---:|---:|---:|
| main-B-frequency-2021 | NVIDIA A40 | 22.660 | 35.698 | 36.28 |
| main-B-shared-2021 | NVIDIA A40 | 22.803 | 38.984 | 36.29 |
| main-controller-frequency-2021 | NVIDIA A40 | 22.052 | 37.701 | 36.83 |
| main-controller-shared-2021 | NVIDIA A40 | 23.265 | 38.909 | 36.84 |
| main-copy-frequency-2021 | NVIDIA A40 | 22.299 | 39.846 | 36.83 |
| main-copy-shared-2021 | NVIDIA A40 | 23.008 | 38.182 | 36.84 |
| access-controller-visible-2021 | NVIDIA A40 | 39.591 | 53.220 | 88.37 |
| access-controller-hidden-2021 | NVIDIA A40 | 39.078 | 54.364 | 88.37 |
| access-copy-visible-2021 | NVIDIA A40 | 39.150 | 52.804 | 88.37 |
| access-copy-hidden-2021 | NVIDIA A40 | 39.232 | 53.701 | 88.37 |
| iforest-B-2021 | CPU | 21.744 | 22.135 | NA |
| iforest-B-3021 | CPU | 21.862 | 22.156 | NA |
| iforest-B-4021 | CPU | 21.936 | 22.250 | NA |
| iforest-controller-2021 | CPU | 21.907 | 22.333 | NA |
| iforest-controller-3021 | CPU | 21.865 | 22.189 | NA |
| iforest-controller-4021 | CPU | 21.781 | 21.905 | NA |
| iforest-copy-2021 | CPU | 21.856 | 22.384 | NA |
| iforest-copy-3021 | CPU | 22.159 | 22.382 | NA |
| iforest-copy-4021 | CPU | 21.940 | 22.359 | NA |
| loo-B-0 | CPU | 0.132 | 0.138 | NA |
| pca-B-0 | CPU | 0.361 | 0.378 | NA |
| pca-controller-0 | CPU | 0.352 | 0.373 | NA |
| pca-copy-0 | CPU | 0.378 | 0.395 | NA |

The CSV retains every measured identity, hardware host/driver, parameter count, request size, reserved as well as allocated GPU memory, and receipt hashes. CPU peak GPU memory is not applicable. Input slots count model positions: each hidden-access view has 32 slots comprising 31 observed fields and one query slot. Baseline native scores use the current observation; batching them into a window here does not impose a history requirement or change their evaluation clock. IF has no target ranking. LOO total includes its additional fit-RMS ordering, whose separate time remains in the baseline receipt.

The main measurement includes scaling, inference, neural transfer to host, scores and applicable report/rank work. Neural models use TIME; baselines retain their native scores. CSV reading, timestamp joining, model loading, artifact writes and network/operator delays are excluded. The separately instrumented stage profile is not added to the uninstrumented total. These costs do not change the primary scheduling-clock availability or measure full service latency. Concurrent training durations and baseline fit costs have different scopes and remain in their separate tables.
