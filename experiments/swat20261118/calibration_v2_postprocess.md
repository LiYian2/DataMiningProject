# V2 downstream execution and archive

The original v1 controller remains stopped with its failure evidence. Root owns all six v2 fit submissions. Start exactly one new administrative controller in the allocated container after all six submissions exist:

```sh
.venv/bin/python -B -m experiments.swat20261118.calibration_v2_post \
  --package-dir results/swat20261118/calibration-v2 \
  --control-dir results/swat20261118/calibration-v2-post-control
```

`--plan` is read-only. The source/contract and each submission intent persist; the same lock prevents simultaneous controllers. It never submits fits, changes capacity, automatically retries or overwrites outputs. It inherits the existing durable checked_submit and native+outer success gates. It waits for six selected v2 fits, submits CPU model freeze, six normal GPU calibrations alternating0/1, CPU threshold freeze, six GPU evaluations alternating0/1, CPU summary, independent audit and final assembly. The17 downstream identities all end `-v2`; the24 successful pipeline wrappers include six fits and the initial v2 freeze. All compute wrappers remain two-thread direct children. A failed stage stops and preserves evidence.

True v2 consumers are `experiments.swat20261118.calibration_v2_summary {summarize,complete}` and `experiments.swat20261118.audit_calibration_v2` (no positional `calibration` argument). Summary delegates all original metric/table/figure calculations and preserves raw negative/null values. Its source receipt includes the real v2 wrapper. The report explicitly records the implementation restart, three prior numerical failures, two prior recorder failures and fresh initialization. The independent audit verifies the cross-version provenance before saved arrays, then uses unchanged independent arithmetic. The final assembler requires the exact recovery verification fields, exact audit CLI and completed outer audit before collecting/assembling results. No old audit or summary source is modified.

Completion requires the final v2 package receipt plus its successful outer assembly job and `completion_acceptance.json`. The latter binds23 selected-fit/downstream wrappers plus the initial freeze, submissions, both native/outer descriptors for all five preserved predecessor failures, source identities and the previous freeze. A restart verifies those artifacts instead of resubmitting. The retired v1 stable attempts and unstarted label cancellation are separately accounted by the root's administrative evidence, not admitted as successful models or numerical failures.

The v2 archive remains a read-only operation after final acceptance. The shared archive consumer excludes pickled scalers, full scaler parameter JSON, arrays, checkpoints and RNG payloads and records their remote identities. A v2 extension additionally copies the authenticated small predecessor originals from the model-freeze lineage. Preserve original plots/CSV/JSON/log bytes; independently verify the copied SHA and inspect the figures. No archive step recomputes a scientific result. Root performs final shared synchronization/push; this agent owns only calibration source/evidence paths.
