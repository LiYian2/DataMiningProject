# New context × frequency relationship: one matched 2×2, 2026-10-17

The preceding normal-only Ridge study found useful target prediction information
in the fixed three-channel End combination: TIT01 MSE fell across five periods,
while the real-context model's train3 alarm rate rose. Thus prediction benefit
does not establish a useful detector. This study asks whether frequency-specific
CATCH relationships change the value of this new context relative to calculated
copies. It is a bounded completion of the proposal's interaction question, not
a context subset search or a claim that the three channels are independent sensors.

The user supplied an8-CPU A40 container reached through dm1 then docker, with a
shared filesystem. Run these stages through the parent's tsp queue there. The
information-path pilot has priority. Do not train on the dm1 login node; do not
change old Slurm results, source freezes or reference training. Measure resource
use before increasing concurrency. This script submits no work itself.

## Frozen four cells

| CLI `--cell` | New slots29:32 | Relationship mask |
|---|---|---|
| frequency-real | DM-PWIT-03, DM-HT01-D, DM-TWIT-04 | Frequency-specific |
| frequency-copy | Copies of the first3 already-scaled targets | Frequency-specific |
| shared-real | Same3 End variables | Shared across frequency patches |
| shared-copy | Same3 target copies | Shared across frequency patches |

All cells keep50 input slots, the original29 observations in0:29, and18 zero slots
in32:50. The first15 targets remain the only reconstruction/scoring/localization
targets. `copy` means only3 calculated copies, **not** the historical21-copy mode.
Copies contain the target's measured signal and therefore carry no independent
readout. A target perturbation must update the corresponding copy simultaneously.
The real End observations stay fixed under these synthetic measurement interventions;
that is a diagnostic intervention assumption, not a physically simulated attack.

Use the original stable Gumbel pair[a,−a], original `trained_mask_model` frequency
and shared implementations, and strict blocked-edge attention. The shared mode
averages logits across patches and uses the same sampled mask for each patch;
the existing implementation draws equal numbers of Gumbels for paired controls.
This contrasts frequency-specific relationships with shared relationships, not
with channel independence or the original finite-sentinel implementation.

## Data preparation and source freeze

Before queueing any stage, the launcher writes `FACTORIAL_FREEZE.json` in this
directory: a JSON object mapping `context_factorial.py` and `FACTORIAL_PROTOCOL.md`
to their SHA256 digests. Optional further entries use filenames relative to this
directory. Every stage verifies this prospective freeze. The two files themselves
and imported local implementation files are copied and hashed in each output.
No third-party virtual-environment source tree is copied.

Run `--prepare` once to produce a new
`results/evidence_paths/factorial-normal-data-v1` cache. It checks the raw normal
train1/2/3 files against the historical relations manifest, pairs HAI/End by exact
timestamps, and requires uninterrupted1-Hz ordering. Train4 and attacks are never
opened. Original scaled29 columns are copied from the relations normal cache with
exact equality assertions; the old50-channel scaler is not refit or replaced.

Fit a new3-column StandardScaler on End train1 and train2 rows[0,196608), pooled
393216 samples, and transform all three normal records with those fixed values.
Save its pickle, numeric statistics, column order, source hashes and cache hashes.
This intentionally follows the neural reference fit rows; the earlier Ridge
context pilot used a2048-row exclusion for its stale-input control, so its absolute
numbers are not a fully matched neural baseline.

Cache arrays have50 columns: original29 +3 scaled End values +18 zeros. `copy`
is generated from that cache by replacing only29:32 with0:3. All four cells' base
values, timestamps and target units never change. Each later stage requires the
same prepared source inventory and exact cache hashes.

## Training budget and preflight

Run `--preflight` once after preparation, before all training cells. On identical
two-window batches and initialization it requires finite forward/backward in all
four cells, strict-zero blocked attention, matching forward RNG consumption,
shared-mask equality across patches, full15-target-only reconstruction loss,
exactly3 copied slots with synchronized perturbations, matching parameter/gradient
counts and initial digest equal to the historical seed2021 CATCH initialization.
No optimizer update occurs during preflight. Its results and failure states remain
separate from actual training.

Each cell uses seed2021,386726720 total parameters, original12 epochs and1152
updates, batch32, window2048, training stride128, normal train1/2 fit[0,196608).
Every epoch uses `default_rng(2021+epoch)` for the same training-window order;
training dropout and Gumbels use `2021+epoch*100000+step`. Main Adam lr1e−4 and
mask-generator Adam lr1e−5 update every batch. The loss is full15-target MSE plus
.005 times the original all50-token contrastive term. Contrastive learning still
depends on context content; this is the retained CATCH objective, not a claim to
isolate only an information-theoretic quantity.

Validation uses train1/2[198656,231424), calibration[233472,266240), leaving2048
points between adjacent roles. Train3's complete2048-point-window prefix is normal
development data. Checkpoint selection minimizes the mean of the two normal
validation MSEs; no early stopping or attack criterion changes the12-epoch budget.
Best epoch at the budget boundary does not establish convergence.

Each cell writes its own
`results/evidence_paths/factorial-{frequency/shared}-{real/copy}-2021-v1` output.
`exist_ok=False` applies to every stage: existing successful/failed output is never
overwritten. Save the full configuration, initial digest, training windows/epoch
orders, checkpoint, epoch history, resource profile at update20, peak memory,
timing, sources and selected-checkpoint hash. Failures retain model, optimizer,
batch, pre-forward RNG and traceback, and must stop that invalid computation.

Example commands, executed inside the allocated container after source freeze:

```sh
cd /hpc2hdd/home/aiaa3111_l02_011/dm
.venv/bin/python experiments/evidence_paths/context_factorial.py --prepare
.venv/bin/python experiments/evidence_paths/context_factorial.py --preflight
.venv/bin/python experiments/evidence_paths/context_factorial.py --cell frequency-real
.venv/bin/python experiments/evidence_paths/context_factorial.py --cell frequency-copy
.venv/bin/python experiments/evidence_paths/context_factorial.py --cell shared-real
.venv/bin/python experiments/evidence_paths/context_factorial.py --cell shared-copy
```

The parent handles queue dependencies and tsp slots; the example is not a request
to run all commands concurrently. No three-seed expansion is part of this round.

## Normal evaluation and240 diagnostic inputs per cell

Use common normal inference RNG `2021+record*100000+absolute_start//2048`, preserving
default parameter requires_grad flags, with eval/inference_mode and no optimizer.
Save all five normal-period residuals and time/frequency/joint scores from the
unchanged `relations.train_catch.energies` function. Frequency scoring uses its
existing256-point/stride32 rule; joint=time+.05×frequency, with no weight search.
Each score's threshold is its pooled calibration1+2 q99; alarms use strict `>`.
Report per-period MSE/mean score, normal FPR, contiguous alarm episodes per hour,
and per-target residual MSE, mean bias and variance. Reload the selected checkpoint
and require exact validation1 replay. Hash model parameters/buffers before and
after evaluation and require unchanged state/no gradients.

Use the same8 evenly spaced train3 windows as the previous relations evaluation,
all15 targets, both signs:240 dependent inputs per cell. Add±3 scaled units in
the central128 points, report time-score total/preexisting/new coverage and
Hit@1/3 plus joint detection/retrieval. Update only the relevant3 copy slots from
their targets, including the perturbed target when it is among the first3.
Save valve-range excursions without clipping. These are controlled probes, not
independent attack events or certified physical trajectories. The remainder of
the50-token input stays unchanged.

## Prospective observed-attack evaluation, separate implementation

After all four cells and normal thresholds complete, one later script will freeze
all four checkpoints, input/scaler definitions, thresholds and score forms before
any attack prediction. Evaluate all four cells × time/frequency/joint on the same
already-observed test1 prefix53248 and test2 prefix229376. Prepare the three real
End channels by exact timestamp pairing and this new fit-only extra scaler; reuse
the old scaled29 inputs. Copy inputs continue to copy0:3 into29:32. No attack
labels enter transforms or model/scoring selection. Save every residual and score
before parsing labels. Use fixed inference RNG2021+record*1000000+window.

Preserve the previous8-point common warmup exclusion, no point adjustment and each
candidate's original q99 threshold. Report all AP, normal FPR, false-alarm episodes
per normal hour, event hits and macro/median internal coverage. Rank channels over
complete events; report all13 partially direct-target-eligible events with misses
counted as failures for joint Hit@1/3/5 and joint Recall@k. Keep the limitations:
no complete causal root truth and no causal online latency from offline windows.

For each record and each fixed score form, calculate the raw signed contrast
`real − copy` separately for frequency and shared masks, then the interaction
`(frequency-real − frequency-copy) − (shared-real − shared-copy)`. Report this for
AP and operational metrics, indicating that lower FPR is preferable while higher
coverage/AP is preferable. An AP-only positive interaction with harmful FPR is
not a usable-detector win. All12 model/score candidates are reported; no score,
subset, threshold, copy construction or weighting is chosen from their attacks.

This is a one-seed exploratory interaction estimate; no statistical significance
or cross-seed reproducibility follows. Both attack records were previously seen.
The CPU normal-information result motivated the fixed3-channel test; it did not
select channels on attack labels or prove independent sensor provenance. If the
interaction is negligible or harmful, retain that result and stop the proposed
frequency-benefit claim within this setup, rather than launch a subset/mask grid.
