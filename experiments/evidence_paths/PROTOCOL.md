# A40 information-path study — frozen scope, 2026-10-17

The user supplied an 8-CPU A40 container reached with `ssh dm1`, then `ssh docker`.
It shares dm1's filesystem. This explicit allocation supersedes the previous
Slurm-only scheduling rule for this round. Use tsp inside the container, inspect
its queue before submission, preserve old results and never run training on dm1's
login node. Cgroup quota is eight CPUs and 104857600000 memory bytes. Start one
GPU job, measure it, then choose concurrency. No train4 or new datasets.

## Reference uncertainty, scheduled first

Repeat the existing strict-mask, stable-sampler, 50-token CATCH `existing` control
with seeds 2021,3021,4021, all on A40. The first run also measures resource demand.
Use the unchanged 386726720-parameter backbone, first15 fixed targets, existing29
observations and21 zero slots, same fit/validation/calibration periods/scaler as
relations, 12 epochs, batch32, stride128, 1152 updates. Adam/main1e-4/mask1e-5;
target MSE + .005 contrastive loss. No early stopping or budget selection by attacks.
Each seed controls initialization, training order and training dropout/Gumbels.
Use a common evaluation RNG schedule2021 to isolate learned-checkpoint uncertainty
from sampling noise. Save initialization, every epoch order, selected checkpoint,
history, normal residuals, thresholds and existing 240 partial-shift probes.

2021 initial-state digest must equal the historical A800 reference. Hardware may
change floating-point training; the new A40 reference is not an exact replay claim.
The historical reference and failures remain untouched. All three seeds reported,
including normal nonconvergence if best epoch reaches the budget boundary.

After checkpoints/normal thresholds are frozen, one separate observed-attack pass
will report time/frequency/joint scores, event coverage and cross-seed ranking
Jaccard on the same eligible events. Existing attacks are exploratory, never a
fresh test set. No model selection or rescue from these attack results.

## Information-path mechanism pilot (implementation freeze follows)

Test target-content visibility and target-specific statistics return as separate
paths. A target hidden after normalization can still return through its own mean
and scale; excluding that return restores response by construction, not by itself
useful detection. A matched 2x2 pilot must use the same selected-target training
loss in every arm. Hide one whole target channel before FFT, keep other targets
and existing context; do not hide all targets and accidentally create identical
queries. The target's fixed scale is the already fit-only global scaler (mean0,
scale1 in model units). Other channels retain their own RevIN. Match parameters,
initialization, per-example target selection, batches and optimization budget.
Include a simple target-excluding Ridge comparator and full normal-transfer costs.

This is a focused factorial mechanism study, not a model/hyperparameter grid.
Masked reconstruction, RevIN invariance and statistical ensembles have direct
prior art. The contribution sought is the causal-path audit and practical tradeoff,
not a first claim for masking. Freeze details before starting the pilot.
