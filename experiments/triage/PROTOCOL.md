# From alarms to useful inspection: frozen follow-up, 2026-10-28

The user authorized experiments with clear scientific value and publication to
the specified private GitHub repository. This round prospectively tests whether
the previous localization improvement survives removal of the known-event
aggregation interval and transfer to an untouched normal record. It does not
revive any failed candidate or claim a new architecture. Source and this protocol
must be committed before new data are parsed or any experiment is submitted.

## Questions and scope

1. Does the frozen LOO fit-RMS attribution advantage survive an alarm-time readout?
2. How much of detection becomes sustained, correctly directed inspection on
   actual HAI attacks, and how complementary are CATCH and LOO?
3. Does the same fixed pipeline transfer to train4 without calibration changes?

The positive candidate is the already tested LOO **fit-RMS readout**, compared
with raw residual energy and the existing GLRT. A pooled-calibration RMS readout
is an explicit additional control, also applied to CATCH. Readouts never change
detector scores, thresholds or alarm vectors. This new prospective candidate
choice does not rewrite the earlier GLRT candidate or its gates.

Existing test1/test2 and train3 are development data. Their new summaries are
exploratory. Train4 is a previously unread normal record, not a new attack set or
a new plant. Use the entire complete-window prefix, with no period selection.
Use HAI's 29 base columns and zero-pad the other 21 slots. End data are not needed
by either frozen reference; no new paired-view information claim is made.

Train4 is pinned to official dataset commit
`2a814cebc9a66b06c9e5cd545e2d72e65d383737`, file
`hai-23.05/hai-train4.csv`, 114494940 bytes, SHA256
`56658c83657d42a65db982b864362e0d0ffeb96d1f7b357d5e76e3a5c522d940`.
These are LFS metadata, obtained before reading values. Check all timestamps at
one-second spacing and original 86-feature schema. Use the existing fit scaler,
no centering on train4 and no target deletion. Keep the excluded incomplete tail
count. A schema failure stops the new-record lane; do not repair it from outcomes.

## Fixed models and operating points

- LOO29: saved 435-parameter predictor, original mean15 squared residual score,
  strict score > 0.6765190008313298. Reuse fit geometry from next19.
- CATCH: original R50 full-T15 reference, strict attention, same 2048 window,
  base29+21zero and saved threshold for time scores. Actual-attack replay uses
  all three saved training seeds (2021/3021/4021). New train4 inference uses the
  fixed seed2021 checkpoint SHA256
  `95b1788749f0bedad60d0f4d97ad275a21d6917bc85a88a63ea16f054c2a8f7d`.
  No optimizer, new weights, mask intervention, score switch or seed selection.
- Fit-RMS and GLRT use the exact existing geometry. The separate calibration-RMS
  control divides each target energy by its pooled calibration1/2 mean energy.
  Require finite positive scales; no floor search or dropped channels.

## Readout without event boundaries

At every timestamp compute each contribution's trailing **64-sample mean**,
including the current sample. Rank with stable ties in original target order.
The number is a fixed approximately one-minute inspection context, not optimized
against outcomes. Prefix means use available samples. Labels and synthetic
boundaries never enter this readout. No alarm merging changes point predictions.

Use event boundaries only to evaluate the first alarm within an event and the
fraction of event points simultaneously alarmed and correctly localized. Report
top1/3/5, joint first-alarm retrieval, and joint point coverage, with **all eligible
events** as the denominator. Also retain the old whole-event-mean readout as an
oracle-interval diagnostic. No detected-only headline. For paired interventions
report both targets in top2, using all120 cases; zero-dose nominal targets cannot
be counted correct. Context-only changes have no T15 source label and receive
recommendation distributions rather than fabricated causal accuracy.

False-alarm burden: point FPR, contiguous alarm episodes/hour, and episodes merged
across at most60 intervening normal non-alarm points. Merge within each normal run
only; never across attacks or record boundaries. Merging is a descriptive review
workload measure, not a new detector. Show the top1/3 inspection burden as 1/3
times the merged episode rate, without claiming measured human inspection time.

CATCH remains an offline 2048-sample reconstructor. A trailing readout does not
make its scores causal; the earliest score availability is the containing window
end. Do not describe first hit index as deployment latency. LOO uses contemporary
measurements; neither method proves physical causal root sources.

## Three bounded evaluations

CPU lane: replay the five saved LOO normal periods exactly; recheck stored time
scores against squared residuals for all three CATCH references. Evaluate all52
observed attacks (14+38), with the existing13 partial direct-target eligibilities
unchanged. Reconstruct label intervals exactly. Compare fixed detection overlap
without inventing a fused detector. Save per-event rows, normal burden, localization
denominators and individual events, not just pooled averages.

Recompute the prior832 train3 stress cases on their complete input windows to
obtain the previously unavailable pre-event context. Require exact equality with
all saved event-plus-tail LOO residuals and scores, and the raw/RMS/GLRT historical
whole-event rankings. Keep the original600-single,120-pair,112-context counts.

Train4: select four complete windows using
`linspace(1, n_complete_windows-1, 4, dtype=int)`, with no value-dependent choice.
Repeat exactly the same832 lower-dose specifications, modifying only record and
background indices. Each case preserves the original fixed amplitudes, durations,
signs and float32 transformation. Keep all cases and realized support/RMS. These
are digital telemetry perturbations, not closed-loop physical attack simulations.
Fit geometry, model and threshold remain unchanged. Report by each of four
backgrounds and each target/family; do not count832 correlated cases as832
independent plant trials or manufacture seed uncertainty for deterministic LOO.

GPU lane: after CPU integrity succeeds, run one frozen CATCH inference job on
the same train4 normal prefix and832 perturbations. Replay two fixed historical
normal windows exactly before new inference. Use the original seed formula
2021 + record*100000 + absolute_start/2048 and paired clean/corrupt RNG; input
dependent masks may differ. Verify parameters/flags unchanged and all outputs
finite. The primary comparison is method-level, not a one-factor architecture
ablation. Save failure input and stop on a replay/numeric failure.

## Interpretation and stopping

This is a confirmation of a narrow readout claim, not a new detector-selection
competition. For a supported transfer statement require: exact integrity checks;
train4 LOO normal FPR <=2%; fit-RMS joint first-alarm Hit1 exceeding raw by at
least30/600 (5pp); fit-RMS joint point Hit1 coverage not lower than raw; and
nondecreased joint first-alarm counts in at least3/4 backgrounds. Always report
every condition and the stronger control, even if this fails. Do not change
thresholds, data, pooling, dose or readout length after observing train4.

Real attacks have only13 partially annotated eligible events and have already
been observed. No significance claim or causal localization guarantee follows
from a few successes. Train4 can confirm normal/background transfer only.

CPU job:4cores/8GiB/debug/10min, internal540s. GPU:oneA40/4cores/32GiB/debug/10min,
internal540s. No training or long GPU request. Immutable previous records remain.
Commit results, source/input/output hashes and actual receipts. Retain the
original proposal's reductions and the need for report/poster/human understanding.

Prior art: [Garg et al.](https://arxiv.org/abs/2109.11428) independently evaluate
models and scoring for detection/diagnosis; [LOVO/RBC](https://www.mdpi.com/1424-8220/25/7/2098)
addresses error smearing and variable identification. Neither target exclusion
nor residual normalization is claimed as our invention. Our contribution is
the controlled CATCH mechanism/telemetry evidence and its operational boundaries.
