# Data and implementation preparation — 18 November 2026

The full pinned HAI/HAIEnd data were downloaded and SHA256-verified on the
authorized two-A40 container. Preparation v2 and the independent normal-data
checks completed successfully. The prepared manifest SHA256 is
`f603b177523bb82ee710fe97a395cd6c595a5f7f40265b6c0eab295fb50efe3f`.
Its bulk arrays are under remote `results/redesign20261118/prepared-v2/`;
small manifests, events and normal diagnostics are retained in `evidence/`.

| Record | Complete aligned rows | fit | validation | calibration |
|---|---:|---:|---:|---:|
| train1 | 280799 | 168479 | 54113 | 54113 |
| train2 | 291599 | 174959 | 56273 | 56273 |
| train3 | 125999 | — | — | — |
| train4 | 197999 | — | — | — |
| test1 | 53999 | — | — | — |
| test2 | 230399 | — | — | — |

Every record has one continuous aligned segment. No fit source field has zero
variance. The event ledger retains52 events,13 with direct monitored-target
labels; official controller scopes place all52 in P1, six also in other processes.
These metadata do not establish any detection or localization result.

R6 normal diagnostics demonstrate a material representation limitation. Pooling
the frozen stride-L/4 fit/validation window lists across train1/2, the heater
command is constant in6129/7081 windows at L256,2581/3535 at L512, and30/876 at
L2048. Whole-window off/on levels both become zero after RevIN. This is a
description of the predeclared inputs, not a rule for selecting L or fields.
The fixed normal Ridge descriptive check predicts added temperature well
(validation R² .960/.936), heater state moderately (.777/.816), and pressure
poorly (−.010/.055); neither it nor these values changes the frozen field list.

Preparation v1 failed after array construction while serializing NumPy integer
event-support counts to JSON. Commit993bee5 converts those bounds to native
integers and adds ledger serialization to the analytic test. v1 is preserved;
v2 reruns preparation into a fresh directory. This fix changes serialization,
not the data split, field choice, population or model procedure.

Official SWaT preparation independently verified SWAT.csv SHA256
`a8bad2c5f770dbd04e7ad44f58f565caf1c4fe1a68ab62d2d8625adb4d4cdceb`,
944919 rows and51 channels. Score2021 and label2021 fits are the first live GPU
tasks. Their released models have386727232 and230106816 trainable parameters,
respectively; no reduced configuration substitutes for either profile.
