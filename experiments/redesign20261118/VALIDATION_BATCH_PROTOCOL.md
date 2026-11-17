# Normal-only validation batching investigation

This is a separate measurement harness. No frozen model, training, inference,
checkpoint, pilot history, resume contract, or scheduler state is changed.
Production tests/submissions follow root source freeze and authorization.

The three hypotheses are: (1) many small model forwards/launches dominate access
validation, so grouping more access examples should reduce runtime; (2) per-sample
CPU Gumbel generation/assembly may limit that gain because it remains fixed;
(3) batch-dependent floating-point changes may affect sampled predictions or
rank/selection decisions. Full normal data comparison distinguishes these
possibilities. A speedup is not assumed from low allocated GPU memory alone.

## Fixed work and experiment

Training physical-window batch remains **32**. The original `train.validate`
function continues to form batches of at most **32 physical windows**, aggregate
per-record MSE in the original order, and average the two records equally.
Only its called predictor's actual model-example cap changes: 32,128,512.
Each access window has fifteen target views, so an outer batch has at most
480 model examples **per draw**. Cap512 already covers all of them. Ordinary
validation has only32 examples and therefore needs no execution change.
A physical-window batch of1 in a request-latency benchmark has at most15 access
examples; a model-example cap does not imply multiple physical requests.

All full nonoverlap-plus-tail normal validation windows, original timestamp/view
identities and eight fixed draws are retained. No sample truncation, new draw
stream, precomputed replacement mask, precision change, or model update is
introduced. Model/gradient tensors and Python/NumPy/Torch CPU/CUDA RNG states
must be exactly unchanged before and after warmup and every measured pass.
The global predictor/sampler hooks are restored even if a pass fails.

The initial `benchmark` defaults to validation-only at the selected and terminal
checkpoints, deduplicated if they coincide. It uses the original predictor and
collects its existing returned arrays for comparisons. Optional prediction scope
adds the unchanged per-draw FREQ/JOINT wrapper on the same validation windows.
One full pass per setting follows one first-outer-batch, one-draw kernel warmup;
repeats are explicit. Timers cover original validation, including input assembly
and a small common returned-array collector, but exclude model loading, source
hashes, warmup, comparisons, output concatenation/serialization and state hashes.
GPU synchronization, peak allocated/reserved memory, effective example count,
forward count and observed co-tenancy are recorded.

## Two eligibility decisions, frozen before outcomes

For every saved component, the fixed float32 comparison is
`abs(new-old) <= 1e-6 + 1e-5*abs(old)`. Each record MSE and the equal-record mean
must satisfy `abs(new-old) <= 1e-8 + 1e-6*abs(old)`.
The current cap32 baseline must also agree with the original saved normal MSE
history under the latter tolerance. Bitwise identity is reported separately;
passing a tolerance is never described as bit-exact.

**Validation-only eligibility** requires all component/MSE comparisons, unchanged
model/gradients/RNG, and a later complete checkpoint-selection audit. Exact
trailing64 target-order and report-argmax differences are recorded but do not
block this eligibility: validation consumes neither ranking nor report maxima.

**Prediction eligibility** additionally requires unchanged full stable target
orders and R128/RL argmax indices on the tested full normal windows for every
applicable TIME/FREQ/JOINT component. If this stricter evidence fails, prediction
can remain at cap32 while a proven validation-only change is considered.

Selected/terminal agreement is **not** a proof that all saved checkpoints would
be selected identically. The separate `audit-selection` mode re-evaluates every
saved validation checkpoint, using its unchanged weights and eight fixed draws,
at the proposed cap. It compares per-record/mean MSE with the original immutable
cap32 history, then checks exactly the first minimum-MSE checkpoint and the
original last1000-update relative-improvement `< 0.01` plateau decision.
All four completed access-pilot cells at the relevant current pilot budget need
this audit before a common formal validation setting is approved. This mode
never fabricates original full score arrays, which were not saved in training.

A numerical failure, changed checkpoint/plateau choice, or modified source/data
receipt blocks adoption for that scope. Tolerances are not relaxed after results.
A missing/incomplete audit remains missing evidence. Timing and memory evidence
must show a worthwhile gain on the intended hardware; this harness makes no
automatic execution-policy choice and reads no attack labels or performance.

## Minimal prospective implementation

If normal evidence supports it, a **new versioned formal-training wrapper** may
substitute only the actual model-example cap in the predictor used by validation,
keeping `train.py` and the outer32 batching untouched. Ordinary validation stays
at its effective32. All original pilots continue/resume with their existing
contract. Formal fits begin fresh; the wrapper and its execution policy must be
added explicitly to the new source/fit contract. No original resume hash is
bypassed. A separate prediction-cap choice remains possible and must be recorded.

The small CPU self-test performs two paired toy training updates, inserts the
two validation caps between them, and verifies equal subsequent model/Adam
states with existing gradients and RNG unchanged. It also checks that a tiny
rank change can pass validation-only eligibility while failing prediction
eligibility. This supports the read-only validation mechanism; it is not a
substitute for the full normal GPU benchmark and checkpoint-choice audit.

Run `python -m experiments.redesign20261118.validation_batch_benchmark benchmark
--data-dir PREPARED --fit COMPLETED_PILOT --out NEW_DIR` after source freeze.
`debug_validation_batch.sbatch JOB_NAME PILOT_DIR NEW_DIR` prepares the same
one-A40, two-CPU-thread, under30min debug job; it does not submit itself. The
second mode is `audit-selection ... --batch-size 512`. Optional
`--scopes validation prediction` audits both consumers. No job is submitted by
this module or its self-test.
