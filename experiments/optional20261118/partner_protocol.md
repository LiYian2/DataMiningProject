# Optional §12: learned cross-frequency partner matrix

This is a separate appendix experiment after the completed main campaign. It
implements the November18 §12 row: **same partner / different partners / no
reliable partner × frequency / shared × five independent paired repeats = 30
new small neural fits**. It does not change any main/enhancement artifact, score,
choice, denominator, model, or old result. Source and this protocol must be
committed before the formal freeze; root schedules actual remote work afterward.

## Existing evidence is related, not this matrix

`relation_followup/PARTNER_PROTOCOL.md` has three-repeat CPU graph-selection
controls for fixed/switching partners, including shared top-two and dense union.
`relation_gpu/PARTNER_PROTOCOL.md` has one switching replicate with three
privileged fixed graphs. `relation_ground_truth/PROTOCOL.md` has three repeats
and six arms, without this three-condition learned frequency/shared factorial.
Their values do not fill any of these 30 identities. The four-band Gaussian law
is adapted transparently; no historical checkpoint is reused.

## Fixed task and data

One independent example is an entire periodic128-point, four-channel record.
Target0 is visible at input; all four channels are reconstructed in every arm.
Four positive-frequency bands4..11,20..27,36..43,52..59 have equal expected power.
Circular complex Gaussian latent coefficients plus independent complex noise
SD0.2 give expected time variance1 in every channel and condition. Signs are
+,-,+,-. Hermitian completion gives real records. Same uses partner1 in all
bands. Different permutes channels1/2 in the last two bands, including their
measurement noise. None uses independent latent draws in all channels. Target0
and independent nuisance channel3 are exactly identical across conditions;
other channels have the same marginal law, not identical realized spectra.

Replicates1..5 have data seeds811101/822202/833303/844404/855505 and model
seeds521/1521/2521/3521/4521. Five repeats change both generated observations and
initialization. Fit/validation/calibration/test offsets are110M/120M/130M/140M;
counts1024/256/2048/2048. Every role is independent. Condition/arm never enters
paired Gumbel/dropout/order seeds. Sampler values pair exactly; float32 outputs
under batch reordering are checked numerically (fixture rtol1e-6/atol1e-7), not
claimed byte-identical. Five data/model replicates, paired conditions,
forms and corruptions are not independent extra datasets. Fixture999 is excluded.
Normal-fit per-channel mean/population SD is the sole external scaler. There is
no padding, clipping, missing-target gate or anomaly-informed preprocessing.

## Thirty small fits and normal-only choices

Import the existing frozen `redesign20261118/model.py`, `inference.py` and
`sampling_diagnostics.py`; do not modify them. Small profile: L128/C4,
d_model8/cf_dim16/FF32, one transformer layer, two heads/head_dim8, dropout0.1,
full FFT, patch8/stride4 (31 overlapping patches), regular_lambda0.5,
temperature0.07, ordinary visible access, non-affine window RevIN. Strict
attention and shared-mask semantics, canonical paired sampling and the complete
active parameter topology stay as declared by `ModelConfig.receipt()`.
Shared allows any neighbor union and retains patch-dependent attention. There is
no artificial one-partner budget and no requirement that shared should lose.

Objective: all-four-channel TIME MSE +0.005 DCL. Frequency loss weight0, as in
the study model; this is not a claim of official CATCH optimizer reproduction.
Synchronous Adam, current gradients for disjoint backbone1e-4/mask1e-5 groups,
constant learning rates, batch64, exactly1280 updates (80 complete fit passes).
Every64 updates validate all256 normal validation records with eight stateless
paired mask draws. Best is minimum all-channel validation TIME MSE; exact ties
choose the earliest update. Terminal is a separate sensitivity. No early stop,
AP-based rescue, extra seed, extended training or performance acceptance gate.
Save initialization/order digests,20 validation points, first/last gradient and
strict/shared audits, best/terminal checkpoints, and normal calibration mask
profiles. The cap does not establish convergence.

All30 native fits AND their outer job wrappers must finish successfully before
`model_freeze.json` is written. That freeze authenticates every best/terminal
checkpoint and six-cell pairing within each replicate. Only then run normal
calibration. Each choice/form uses its own q95 (`linear`, strict `>`), on the
2048 normal calibration records. All30 calibration native/outer jobs,180 neural
thresholds and15 normal baseline cells must be authenticated by
`test_freeze.json` before formal test generation. The two checkpoint choices
remain distinct even if they contain the same selected update.

## Fixed evaluation and diagnostics

Primary score is target0 **TIME**, averaged over128 points and eight residual
squared draws. FREQ and JOINT are secondary and each has its own normal q95.
FREQ is per-draw complex-modulus FFT error on local patch32/stride1 with geometric
coverage. JOINT is float64 TIME+0.05FREQ, computed from the whole-record means
of stored float32 components. The score includes MC prediction
variance; normal mean-error/variance decomposition is saved.

Primary transformations rotate all target0 coefficients, including noise, by
90° in either the first two or last two bands. Both families are mandatory.
Secondary transforms are45° in the same two band groups and target amplitude×2.
Three benign controls are common90° rotation, jointly flipping target and its
correct partner per band, and flipping independent channel3. For none,
component_flip flips only target: it still preserves that independent joint law.
Whole-record phase transformations preserve each channel's magnitude spectrum
(to a fixed1e-5 float32 FFT absolute tolerance); amplitude×2 explicitly does not.
These are not local splices. No local-boundary or industrial onset claim is made.
In none, target-only phase transformations are normal in joint distribution;
nominal transformation labels cannot create information that is absent.

A seed-fixed permutation (data seed +150M role) selects nested positive indices,
independent of values/scores. Primary is102/2048=4.98046875% transformed records;
50% (1024/2048) is separately labeled sensitivity. Clean backgrounds are paired
across variants, checkpoint choices and models. Scores for the maximum positive
subset are retained once; smaller prevalence reuses its fixed prefix. Benign
FPR and newly alarming fraction use all2048 paired clean/benign records. Report
unadjusted whole-record AP, recall and FPR at q95; no point adjustment, report
clock, event localization or onset interpretation.

Normal-only classical diagnostics are fitted once per replicate/condition
(15 cells, stored with the frequency arm): dense per-band complex ridge over all
three other channels (penalty0.01), target log-band-power deviation, privileged
signed partner discrepancy. Each uses its own normal q95 and fit residual/power
scale. Dense ridge may retain the union of both partners. Privileged relation is
explicitly unavailable in none: keep NA rows, never impute success/failure.
These different diagnostic scores are not additional neural arms. No true edges
enter either learned neural model or dense ridge. No baseline is required to
fail for the construction to be accepted.

Keep all2250 metric rows (1800 neural +450 baseline),675 benign rows,1500 paired
AP contrasts (900 frequency−shared +600 cross-condition differences),600 normal
history rows,60 calibration/choice rows and raw score NPZs. Summary independently recomputes every AP with sklearn,
all operating counts from those saved vectors and every q95 from normal scores.
Tables retain five
replicate values, mean and sample SD; no significance test or causal/recovered-
graph claim. Best/terminal, positive/negative/null effects and all difficulties
remain. Primary figures show best/TIME/low-prevalence only; all forms and choices
remain in CSV. Normal masks are descriptive probabilities, not physical edges.

## Execution, resources and receipts

Use the remote shared worktree/environment, one assigned GPU per compute task,
two CPU threads. **Never execute neural work on an HPC login node.** Use the
existing durable `experiments.redesign20261118.job` wrapper and dedicated tsp
queues; `secondary_control.checked_submit` can submit the frozen `commands.json`
argv. `partner_run` must be the wrapper's direct child and receive its identical
`--job-name`; no shell layer. Slurm execution, if used later, must preserve
scheduler `CUDA_VISIBLE_DEVICES` through `job --gpu slurm`; do not set manual
physical indices inside Slurm. Queue capacities are not changed by this module.
The command plan's GPU queue is a scheduling hint, not a scientific choice.
Queue the full-artifact hashing/metadata freezes on the CPU queue as well;
login nodes are for submission and bounded read-only inspection.

1. Commit all seven `partner*` source/protocol files. Run local normal fixture
   checks and CPU smoke, retaining its explicitly excluded receipt. Source changes
   after smoke require appropriate rechecks, not unapproved formal tuning.
2. On remote, freeze a fresh package, for example:
   `python -B -m experiments.optional20261118.partner_run freeze --main-receipt results/redesign20261118/main-package-receipt.json --out results/optional20261118/partner-v1`.
   This fully authenticates the final-main semantics and all main artifacts,
   pins the exact main receipt and committed dependency bytes, and emits91
   compute commands (30 fits +30 calibrations +30 evaluations +1 summary).
3. Submit only the30 fit commands via two-thread wrappers. After ALL native and
   wrapper statuses are COMPLETED/exit0, run `freeze-models --freeze <P>/freeze.json`.
4. Submit the30 calibration commands; verify every native/outer completion,
   then run `freeze-tests --freeze <P>/freeze.json`.
5. Submit the30 evaluation commands. After complete, submit `summarize` on the
   CPU queue with two threads. Its raw-value CSVs generate PNG/PDF figures; visual
   QA is a separate human/agent action, not claimed by a file-exists check.
6. After the summary wrapper completes, run `complete --freeze <P>/freeze.json`.
   It reauthenticates main artifacts, every native/outer/input/output SHA and
   creates `package_receipt.json` with scope `complete_optional_partner_package`.
   The main final receipt/report are never rewritten.

Formal stage inputs, source/checkpoint/calibration hashes and wrapper identity
are rechecked before reading consumed artifacts. Main artifacts are fully hashed
at the new freeze and final assembly, while each intermediate job pins the
already-authenticated main receipt identity; those jobs consume no main arrays.
Hash caching is limited to one invocation and inode/size/mtime/ctime identity.
A stage with complete, verified output may be reused. RUNNING, FAILED, missing,
foreign or partially written evidence is never silently accepted/overwritten.
Preserve failed attempts; diagnosis/new paths require root coordination.

Costs are30×1280=38400 optimizer updates and2,457,600 fit examples, plus normal
validation, both checkpoint calibrations and saved test scoring. Local smoke is
six cells×4 updates and never a GPU ETA or scientific pilot. Normal smoke/check
outputs live under fresh `/tmp` paths. Formal arrays/weights/raw score NPZs stay
outside Git; archive original small CSV/JSON/logs/plots, job/submission ledgers
and a hash manifest after completion. Human independent replay remains separate.
