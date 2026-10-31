# C3: bounded paired training-seed repetition, 2026-10-31

This round closes one explicit proposal/reviewer gap: how variable is the fixed
context × frequency interaction across training seeds? It does not reopen the
stopped detector candidates, choose new context, or provide fresh attack evidence.
The original one-seed study and all STOP decisions stay intact.

## Fixed scientific question

Reuse seed 2021's completed four cells. Add **3021 and 4021**, each with exactly
`frequency-real`, `frequency-copy`, `shared-real`, `shared-copy`. The three real
End columns remain DM-PWIT-03, DM-HT01-D, DM-TWIT-04; copy means only three copies
of already scaled targets 0:3 into slots 29:32. All cells retain R50/T15, 18 zero
slots, 2048-point windows, batch 32, 12 epochs, **1152 optimizer updates**, Adam
lr 1e-4 / mask lr 1e-5 and target MSE + .005 original contrastive loss. The stable
Gumbel pair [a, -a], strict blocked-edge attention and frequency/shared controls
are unchanged. No shorter training run substitutes for an unfinished cell.

The primary quantity is computed **separately for each observed test record**:

`I(seed) = [AP(frequency,real) - AP(frequency,copy)]
          - [AP(shared,real) - AP(shared,copy)]`.

TIME is the primary presentation. FREQUENCY and JOINT remain in every output;
their formulas and .05 joint weight are unchanged. Report every seed and the
mean, **sample SD (ddof=1)** and minimum/maximum over all three seeds, plus the
number positive/zero/negative. Three seeds describe training variability, not
statistical significance, population uncertainty or three independent datasets.
Do not pool the two records to conceal opposite interactions. Do not add seeds
because of the observed direction.

Also retain all raw AP/ROC/F1, normal FPR, false-alarm episodes/hour, event hits,
internal coverage, normal-period tables and all localization outputs. Whole-event
localization follows the original comparator: all 13 partially direct-target
eligible events (4 + 9) remain the denominator; missed events fail joint metrics.
This is neither first-alarm localization nor causal root truth. Offline windows
do not establish online latency. The separate triage study addresses those limits.

## Data, selection and randomness

Reuse the immutable normal cache `results/evidence_paths/factorial-normal-data-v1`:
fit train1/2 [0,196608), validation [198656,231424), calibration [233472,266240).
No scalers are refit. Checkpoint selection remains minimum mean validation MSE
over both normal records; every cell completes 12 epochs. Each score threshold
remains pooled normal calibration q99 with strict `>` alarms. Train3 is normal
development; train4 is not accessed. The two attacks are the **already observed**
53248/229376-point prefixes. Reuse their exact cached C3 inputs and original 8-row
warmup. Labels are used only after predictions of all four cells in a seed exist.

Within each new training seed, all four cells have equal initial state, identical
epoch permutations (`default_rng(seed + epoch)`), and matching dropout/Gumbel RNG
states (`seed + epoch*100000 + step`). Across training seeds the initial digest
must differ. A fresh 2021 initialization must reproduce the old initial digest.
`trained_mask.initial_model()` hard-codes 2021, so the new explicit constructor
sets the requested seed before constructing CATCH, hashes its pre-control state,
then installs the unchanged control and strict attention. It never calls that
hard-coded initializer. A four-cell forward/backward preflight verifies finite
gradients, zero blocked attention, shared-mask equality, T15-only loss and matched
RNG consumption before training. Actual training records all 1152 pre/post-forward
RNG hashes; these and all epoch-order hashes must match within a seed.

**Evaluation randomness is fixed at 2021 for every training seed**, including
validation checkpoint selection, calibration, train3 and synthetic probes:
normal `2021 + record*100000 + absolute_start//2048`, probe
`2021 + 300000 + window`, attacks `2021 + record*1000000 + window`.
This repeats the old evaluation convention and isolates training variation.
Changing only a CLI seed would otherwise produce a false repetition: the old
initializer and evaluator contain literal 2021 values, and normal evaluation
shares a global seed with training. The adapter explicitly binds and restores
the relevant globals, records all bindings, and corrects only the legacy seed
metadata fields to describe the actually fixed evaluation RNG. Original code
files, old outputs and their frozen hashes remain unchanged.

## Integrity and bounded execution

Before submission, run the standard-library-only `freeze.py` on dm1 to bind the
new source/protocol, the imported old source inventory, original 2021 evidence,
normal cache, cached attack inputs and label bytes. Commit the resulting
`FREEZE.json` together with this source before queueing work. Hashing is allowed
on the login node; fitting/inference/evaluation are not. Every job checks the
freeze, records its Git HEAD and saves a source snapshot. Derived new checkpoints
are frozen before evaluation. Require exact selected-checkpoint validation1
replay, immutable model state, all original preprocessing assertions and exact
three-seed input/initialization/order checks. Any mismatch stops the round.

The old single-cell elapsed time was about 343 s on A40. Four fits plus evaluation
would approach a 30-minute allocation under slower I/O. Therefore predeclare
**four debug GPU jobs of at most 20 minutes**: each seed has a frequency pair and
a shared pair. Run at most two GPU jobs concurrently. Each job internally allows
1100 s, leaving time for failure-state saving before the 1200 s Slurm limit.
After all four succeed, one debug GPU job of at most 10 minutes evaluates both
new seeds and creates the three-seed summaries. There is no automatic resubmission,
extra fit, hyperparameter rescue or budget increase. Failed/incomplete cells stay
visible with partial products and traceback; no three-seed claim if any cell fails.

All new products are under `results/repeatability/`, with exclusive creation.
Never overwrite old or new failed directories. Runtime seed metadata repair is
logged separately; no metric or array is modified to improve a result. Full NPY,
checkpoint and failure-state files stay outside Git; small ledgers/tables can be
committed after inspection. A successful result only bounds this fixed C3 setup;
it cannot resurrect a universal frequency-benefit or deployment claim.

## Commands after source/input freeze and commit

From `~/dm`, submit only once and record returned job IDs. The launcher must check
the queue first and arrange at most two concurrent GPU jobs; the scripts do not
submit other jobs.

```sh
.venv/bin/python -B experiments/repeatability/freeze.py
sbatch experiments/repeatability/train.sbatch 3021 frequency
sbatch experiments/repeatability/train.sbatch 3021 shared
# Submit the 4021 pair after the preceding pair completes (or use dependencies).
sbatch experiments/repeatability/train.sbatch 4021 frequency
sbatch experiments/repeatability/train.sbatch 4021 shared
# Only after all four jobs are COMPLETED and their audits pass:
sbatch experiments/repeatability/evaluate.sbatch
```

The source-only small check is `python experiments/repeatability/check_design.py`.
It uses AST and tiny numerical tables; it constructs no neural model and opens no
dataset. It checks the binding design, RNG/order schedule and signed interaction
summary algebra, including sample SD. Actual model/RNG correctness is a required
compute-node preflight, not something a source-only check proves.
