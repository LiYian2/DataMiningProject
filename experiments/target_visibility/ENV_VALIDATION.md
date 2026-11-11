# Target visibility preflight — 2026-11-11

Warm reuse `existing-local@532da155`; no dependency or environment change. Independent fresh agent `visibility_env_v2` executed the exact COMPUTE_ENV command from outside the project directory at source commit `fcc58d2`, exit 0:

```text
WITNESS target visibility fixtures PASSED 11 groups on NVIDIA GeForce RTX 4060 Laptop GPU
```

Receipt: `evidence/doc-witness-v2.json`; only fixture seeds 999/1000, no formal data. Includes exact own-target invariance, identical initial state and paired training RNG consumption, native evaluation bridge, graph isolation, finite loss gradients, CPU tolerance, and fixed-fit target / native context statistics. This is environment and implementation validation, not a scientific result.

The first fresh-agent execution failed in a CUDA advanced-index broadcast assignment. Its error and original freeze remain in evidence. Replacing that assignment by `torch.where` with an explicit target mask passed v2; scientific treatment and all thresholds stayed unchanged.

Fixture profile (`evidence/profile-v1.json`) used 70 optimizer updates per arm (20 warmup, 50 timed), no formal seeds. Visible: 0.009181 s/update; hidden: 0.010520 s/update. Peak allocated tensor memory was 97,232,384 and 98,868,736 bytes; this excludes driver/cache/desktop memory. The full 18-fit × 200-epoch upper bound is about 567 seconds of profile update time, excluding formal finite-gradient checks, validation, setup and evaluation. The 2,700-second training budget and 240-second per-fit budget remain active; this estimate is sufficient to proceed, not a guarantee of plateau.

Independent source review also caught an audit accounting edge case: a legitimate cooperative wall cap can leave at most one partial epoch after the last validation row. The audit now permits this bounded difference only for wall-stop fits; it never marks them as plateau. This audit-only repair is frozen before formal data, with prior freeze archived as `evidence/FREEZE_neural_v2.json`. Task model/runtime/checks and the successful environment witness are unchanged; no environment rebuild is warranted.

Formal matrix remains 3 conditions × 2 arms × 3 paired seeds, maximum 18 fits. No automatic follow-up run or scientific-gate relaxation.
