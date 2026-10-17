# Visible normal state × explicit target identity — frozen pilot v1

2026-10-17. User-authorized bounded A40 round. This is a new normal-only interface
hypothesis, not a revision of the failed historical target-path/DC gates.

## Question and scope

Can a target-excluding CATCH predictor use visible channels' absolute operating
state and explicit target identity to reduce normal transfer error while retaining
sustained anomaly response? The prior hidden-fixed failure concentrated in window
means, while RevIN removed other-channel means and a hidden zero token supplied no
raw mask logits. These motivate this hypothesis; they did not establish a unique
cause. This round separates additional identity from making a zero query routable.

All four cells retain the old hidden/fixed target exclusion: the chosen target's
normalized values are zero; its output denormalization uses fixed mean 0 and scale
1 in fit-standardized units. Every cell has a shared learned nonzero mask token.
The first bit enables a 15×512 target residual embedding, initialized zero. The
second enables a shared bias-free Linear(2,512) mapping each visible original
channel's [window mean, log(1 + RevIN standard deviation)] into its token offset.
The selected target and padding channels 29:50 have zero state features. Add offsets
out of place to raw FFT patch tokens before both the mask generator and transformer;
each receives the same conditioned tokens exactly once. No statistics output head.

Cells: 00 shared token only; 10 + identity; 01 + visible state; 11 + both. All
instantiate identical 9,216 added parameters and identical initial state: shared
512-vector normal(std=.02), zero residual embedding, default Linear initialization.
Nominal total 386,735,936. Disabled branches multiply by zero; their gradients are
zero. Effective conditional capacity differs. Identity-off is not identity-free:
existing positions, missing-channel structure and index-specific paths remain.
New00 differs from historical hidden-fixed; the latter is only an external
reference. Exclusion concerns this channel's direct content, not every physical
descendant, feedback measurement or derived copy. No causal localization claim.

## Fixed data, training and inference

Reuse existing normal-data-2021 arrays/scaler, original 29 inputs padded to 50 and
15 targets. Train1/2 fit [0,196608), validation [198656,231424), calibration
[233472,266240); normal train3 [0,124928). Window2048, stride128, batch32. Exactly
12 epochs / 1152 updates, seed2021; same saved window and cyclic target order,
per-forward RNG seed and optimizer across cells. Selected-target MSE + .005 DC;
Adam 1e-4 main parameters (including adapter), 1e-5 mask; no clipping (infinite
norm is checked for finiteness). Select checkpoint by mean validation1/2 MSE.
Stable Gumbel mask sampler and strict blocked-edge attention are unchanged.

Inference uses 15 target-excluding views per 2048-point window, time residual mean
square across15 targets. Each cell's threshold is pooled calibration1/2 q99 with
strict >; no retuning. Save five normal periods, per-channel errors and all680 fixed
digital cases. The600 coordinate cases (15 targets×4 backgrounds×2 signs×5 shapes)
define promotion metrics; the80 coordinated cases remain separately reported.
Use paired clean/modified RNG and existing case definitions/amplitude3; no grid.
New coverage counts modified alarms absent from clean background, over the whole
interval. Interior starts132 points after onset; post132 is the following132.
Hit rates and unit residual response cannot replace internal coverage.

Normal train3 and atlas were observed in earlier development; this prospective
freeze does not make them untouched test data. Read no attack recordings/labels
and no train4. Historical results remain immutable. No channel deletion or
attack-selected fusion. One seed/four backgrounds cannot establish population
uncertainty; cases are dependent, so no case-as-independent significance tests.

## Required integrity checks

Before fits: identical nominal parameters, state digest and RNG consumption;
finite forward/backward; blocked attention mass0; identical conditioned inputs to
mask and transformer; zero selected/padding state; ID on/off initial actual forward
exact at matched state setting; shared token and enabled branches have gradients,
disabled branches have zero gradient. Actual target shifts and arbitrary waveform
replacement preserve complete outputs, complex frequency and DC loss exactly under
paired RNG. Check learned ID can influence the output with a temporary nonzero
residual, then restore state exactly. Evaluation leaves parameters/gradient flags
unchanged. After training repeat arbitrary target replacement for all15 choices
and require exact checkpoint validation replay. A failure stops dependent work,
retains traceback, frozen source and any available model/optimizer/batch/RNG state.

## Prospective promotion gate: only cell11

All conditions must pass. Other cells explain effects; they cannot replace11 as
the candidate after outcomes are seen. These are compute allocation rules, not
significance tests or industrial deployment standards.

1. All integrity checks above and complete finite training/evaluation.
2. Validation1, validation2 and train3 each: FPR≤2% and MSE≤0.90×new00.
3. Step512 and ramp512 each: mean new coverage AND interior132 new coverage
   at least20 percentage points above new00.
4. Each long shape's two coverage metrics no more than5pp below matched-scaler
   LOO29 Ridge. Improvement from a weak00 alone does not establish practical value.
5. Mean new coverage over step8/step128/sine128 loses no more than10pp relative
   to both new00 and LOO29. Each long shape post132 new coverage≤5%.

If all pass, freeze a separate limited repeat-seed stage before further work;
this is not automatic authorization to use attack data. Otherwise stop this
candidate without threshold, epoch, amplitude, window or channel rescue. If00 is
already strong, lack of incremental11 gain still fails the stated hypothesis.
Report resource cost and historical hidden-fixed/LOO references regardless.

## Fixed analysis and budget

Report all periods/cells, shape, target/background/sign strata and coordinated
cases. Factor contrasts: ID at state0/1 =10−00,11−01; state at ID0/1 =01−00,11−10;
interaction=11−10−01+00. Give MSE differences/ratios and coverage/FPR differences
in percentage points. Include complete learning curves and selected epoch;
budget-boundary selection does not establish convergence.

Using saved residuals only, decompose full-window MSE into mean-error² and centered
error², and the former into global bias² + variance of window means, all targets
and periods. State should primarily improve mean errors if the proposed explanation
holds; an AC-only change cannot be described as recovered absolute operating state.
If11 lowers MSE but fails FPR, one00/11 score×frozen-threshold cross table is allowed
as diagnosis, never a replacement detector. No new fit or forward for this analysis.

Use allocated dm1→docker A40 with8 CPUs. tsp capacity3, GPU task2slots/4threads,
CPU analysis1slot/4threads; one GPU fit at a time based on previous saturated use.
One preflight + four fits/evaluations + saved-array analysis; anticipated30–60min
compute within a1–2h round. Do not submit duplicates; stop failure chains. Freeze
and commit source/config/protocol before preflight, then commit results and ledger.
Source/data SHA256 inventory is FREEZE.json; old immutable dependencies are copied
per output. Large arrays/checkpoints remain outside Git. No new heartbeat or chat.

This tests a specific implementation, not the first use of masking, identity tokens
or normalization statistics. Any novelty claim must remain narrower than that.
