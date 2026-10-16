# Frozen exploratory real-attack screen — 2026-10-15

Written before scoring these new candidates on real attacks. All candidates below
are reported; this is not an invitation to tune weights, thresholds or select a
favorable subset. HAI test1/test2 were already inspected by earlier research, so
this is explicitly exploratory, NOT a fresh attack confirmation or a new holdout.
Normal train4 remains reserved and is not read.

## Candidates and immutable sources

Evaluate all four trained finite-sentinel CATCH mask controls and the three matched
strict-mask controls once the latter finish successfully. Reuse the dependent model
once, since strict exclusion changes no all-open edge. No new training is performed.
Use each normal-validation-selected checkpoint and its existing q99 threshold.
The same 15 targets are scored; all neural models see the same six command contexts.

Include all five tracking-feature IF variants and the original 15-target PCA95%
model from the conditional pilot. Their original fit/calibration parameters and
thresholds are frozen. Noise-feature test realizations use independent fixed seeds
22021/22022 for test1/test2. IF provides a joint score and no invented residual ranks.
There are13 candidates total. Hash source checkpoints/models/configurations and
threshold tables before inference; compare with recorded checkpoint hashes.

## Matching and scores

Use the existing evaluated prefixes: test1=53248 and test2=229376 points. Both tails
contain no previously labeled attacks, as recorded before this phase. Do not choose
new boundaries. Verify feature column order, unique1Hz timestamps and source file
hashes. Retain original labels and test2's documented minute-precision limitation.

For CATCH, use time-domain mean squared residual over15targets, as in the normal
screen. Seed each inference window with2021+1000000*record+window, identically across
mask variants. There is no new frequency/joint score, score ensemble or threshold.
For PCA use the same residual score; IF uses negative score_samples. Save all scores
and available residuals before reading saved labels for metrics.

Report AP, ROC-AUC, plain precision/recall/F1, normal point FPR, false-alarm episodes
per normal hour (normal segments break at attack boundaries), all-event hit and
within-event coverage. Event intervals come from the saved label runs matched to
the manual; no point adjustment or manual duration overwrite. The labels include
both boundary samples: every run has one more point than the manual duration.

## Localization boundary

The eligibility audit matched all52events uniquely by record and start minute.
Only13events (4test1,9test2) directly name at least one of the15scored channels;
none has its entire named attack-target set covered. Eligible truth is ONLY the
exact named intersection. Four measured tags occur: PIT01,LIT01,TIT01,TIT03.
FT03Z converted proxies, attacked commands versus position feedback, and internal
function parameters are excluded from direct truth until separately verified.

For neural/PCA candidates, rank channels by mean squared residual across the whole
event, using stable target-column order for ties. Report Hit@1/3/5, Recall@k and
joint event-hit+retrieval over ALL13 eligible events, including misses. Also report
counts and per-event rows. These results measure retrieval of the eligible named
measurement subset, not complete attack localization or causal root-cause accuracy.
IF ranking fields remain absent. No hidden conditional-on-detected-only denominator.

## Interpretation and stopping

Synthetic evidence alone was limited by impossible valve amplitudes; this fixed
all-candidate comparison adds real-attack development evidence without label tuning.
Do not promote a model solely from this table or treat new seeds as fresh attacks.
After scoring, consolidate the bounded evidence and decide the next research step.
Any new architecture/coverage study needs a separate protocol, with train4 reserved
until the method and normal-validation policy are frozen.
