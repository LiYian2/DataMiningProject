# Independent source audit: localization development stress

2026-10-19. **PASS for the bounded CPU execution.** No scientific or execution
blocker found. This review used source inspection, AST/shell parsing and small
synthetic inputs only; no real arrays, SSH, fitting, attacks, train4 or GPU.

Reviewed final files in `work/remote-files/experiments/next19/`:

| File | SHA-256 |
|---|---|
| `localization_stress.py` | `0bb1465b1e61cd67914f525e080f38efcebcdc41ff9b31a54c0c8c50b5e8c1b3` |
| `LOCALIZATION_STRESS_PROTOCOL.md` | `f7ab88f3fc47855f4d438406c8b294102e329e26c8ff76fb8bf8caa01855f2f4` |
| `localization_stress.sbatch` | `f947926a335a39054ae97ba79d52a9051afa8f1d012aa7d48a4885656b4682d1` |

## Contracts checked

- **Background selection and counts:** lines 49–82 select indices `[2,21,39,58]`
  deterministically from 49 eligible windows, excluding the old four and phase
  eight. All input prefixes and complete windows fit inside train3. There are
  480 signed single biases, 60 flatlines, 60 mean-replacement dropouts, 120 ring
  pairs and 112 context biases: 832 cases and 4160 readout rows. The primary
  denominator is always the complete 600 single-target cases, 40 per target.
- **Perturbations:** lines 85–102 apply the specified changes in float32, in the
  centered event only. Flatline holds the immediately preceding value; dropout
  uses standardized zero, explicitly described as mean replacement. Other
  channels, history/tail and padding remain unchanged. Ring pairs are column
  order, not asserted physical adjacency.
- **Frozen computation and closure:** the new freeze includes the prior sources,
  inputs and every prior manifest output (32–46, 275–295). Geometry and predictor
  are loaded, not refitted; loaded H must exactly match the predictor. Original
  normal residuals/scores, pooled q99 and table fields replay exactly using the
  historical 8192-row calls. All 600 prior coordinate rankings replay from
  saved event means and detector curves; the protocol accurately identifies
  this as saved-statistic replay, not another original-atlas forward.
- **Detection and attribution stay separate:** lines 318–354 compute one frozen
  residual score and detector for every readout, and check the full linear
  response `delta @ ([I;0]-B)`. Ranking uses event-mean contributions and stable
  original-order ties. Neither clean subtraction nor an attribution-specific
  threshold enters ranking or detection. The saved 132-point tail and array
  padding do not enter event metrics.
- **Zero dose and fixed denominators:** lines 153–212 retain a nominal rank for
  description but force single-target Hit@k and joint Hit@k false when no input
  changed. The original detector may still alarm on the clean background;
  retaining that raw detector hit is correct and does not count as successful
  localization. Both all-detected and nonzero-detected conditional denominators
  are explicitly reported; an empty conditional denominator remains undefined.
- **Baseline and internal coverage:** every case records baseline hit, any newly
  alarming point, event/background/new point coverage and descriptive joint-new
  retrieval (164–178). Single, paired and context summaries retain these fields.
  An any-point event hit cannot silently stand in for sustained coverage.
- **Pairs and context:** paired actual support, nominal support, Recall@2 and
  strict both-target retrieval are kept separate (179–188, 223–241). One or zero
  changed targets cannot count as locating two faults; missing actual support
  does not shrink the all-120 denominator. Nominal-both alone is descriptive,
  while joint nominal-both requires both nominal targets actually changed.
  Context cases have no T15 accuracy label; target recommendations are only a
  distribution of the target-limited interface's output.
- **Decision:** lines 242–260 implement exactly +30/600 over raw, noninferiority
  to RMS, at least 10 targets nonworse than raw, and no family loss over 5pp
  (-24/480 or -3/60), using integer counts. GLRT is the only candidate. The final
  field `observed_positive_joint_difference_over_rms` describes a count
  difference, not significance, practical advantage or method novelty. The
  protocol explicitly preserves this distinction and disallows promotion of a
  control or rescue via pair/context outcomes.
- **Execution:** fresh-only output; verification before and after; no automatic
  retry. The job is CPU4/8 GiB/5 minutes, Python deadline 240 seconds, shell TERM
  at 260 seconds and KILL 20 seconds later. CUDA is hidden. Hash/replay time is
  included. Source/protocol consistency and `bash -n` passed.

## Small synthetic checks actually performed

Executed the source's `specifications`, `intervene`, `ranking_rows` and
`single_summary` definitions extracted with AST, without importing the real
pipeline or reading data:

1. All 832 specifications and 600 primary cases, exact background selection and
   legal record bounds; one example of each of the five generators, including
   untouched-channel/history/tail assertions.
2. A zero-dose single event with a clean alarm: raw detector/baseline hit true,
   no new point alarm, all retrieval hits false and the denominator retained.
3. A one-point new alarm in an otherwise missed interval: coverage exactly
   `1/duration`, independently of the event hit; a missed but correctly ranked
   nonzero case contributes zero to joint metrics.
4. A three-case summary containing zero-dose, detected nonzero and missed
   nonzero cases: joint Hit@1=1/3, all-detected conditional Hit@1=1/2 and
   nonzero-detected conditional Hit@1=1. An all-missed conditional result is null.
5. Paired actual support of zero, one and two targets: all-case Recall@2 and
   strict joint-both behavior are correct; context-only changes leave T15 hit
   and joint-hit labels undefined.

All passed. These validate bookkeeping and numerical conventions, not expected
performance or the real-data replay, which remain runtime requirements.

## Limits and final pre-execution revision

This is prospective *generated stress on already observed train3*, not an unseen
normal/attack holdout. Event boundaries are supplied, and a frozen detector's
weak-anomaly misses may limit retrieval. A GLRT/RMS tie supplies no evidence for
the more complex readout; a one-case observed difference is not automatically
practically meaningful. No causal localization or novel algorithm claim follows
from passing this development gate.

The initial review identified that `last` was assigned only after `intervene`
returned, so an intervention assertion could preserve a previous case's input.
The final, independently read revision now assigns `last=dict(clean=clean,
case_id=case_id)` immediately before that call and adds `changed` after it
returns (326–328). This changes failure capture only; no generator, numerical
operation, metric or gate changed, so the synthetic checks remain applicable.
The final SHA above binds this revision. The parent reports the revised freeze
was committed as `a82e2d2` before submitting job `13200345`; scheduler completion
and actual numerical results are outside this source audit. If a failure occurs
earlier during input loading, use the status and saved NPZ's explicit case IDs
rather than assume every saved artifact represents the current case.
