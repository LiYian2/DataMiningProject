# Attack-target eligibility contract — metadata only

Freeze this contract before ranking any new method on real attacks. Both attack
records have already been observed, so later new-method evaluation is exploratory.
This audit reads saved label boundaries and metadata, not new candidate scores.

`attack_catalog.csv` transcribes factual IDs, minute-resolution start times,
durations and named targets from the pinned official HAI manual v4 printed pp31–32
(PDF pages32–33), visually checked against both rendered pages. Preserve source
ambiguities in the notes rather than guessing corrections from detector outcomes.

Match each event to exactly one saved contiguous binary-label run by record and
feature-time start floored to a minute. Report duration differences and exact run
boundaries separately; do not rewrite labels to fit the manual. Test2 retains the
earlier alignment limitation: original row order and all-row minute equality were
verified, but sub-minute label order cannot be independently certified.

For the present15 scored targets, use the following distinct concepts:

1. **Direct named-target eligibility:** at least one manual event target is exactly
   a scored channel. Truth is only that intersection; also report the unmatched
   named targets and whether the entire named target set is covered. Do not count
   the unscored attacks as eligible localization successes. Detection still includes
   every event and every evaluated timestamp under its original protocol.
2. **Transformed-signal proxy:** e.g. FT03Z is a converted FT03 value. This is not an
   exact tag match; establish its conversion and appropriate affected-signal task
   separately before reporting proxy retrieval. Keep it out of direct eligibility.
3. **Actuator/loop/propagation proxy:** attacking D can change feedback Z and many
   physical measurements. These are plausible affected signals, not the attacked
   variable. Do not silently replace an attacked command by its feedback or equate
   a learned attention edge with a causal root cause.
4. **Internal parameter:** changing a function parameter is not identical to changing
   the measured OUT channel. Manual scenario IDs and event IDs contain documented
   mismatches; leave ambiguous internal events unresolved for root-cause evaluation.

When ranking later, fix candidates, aggregation and k before looking at results.
Report eligibility count/coverage, Hit@1/3/5 and Recall@k on the declared truth;
joint detection+retrieval uses ALL eligible events, with misses as failures. An
empty intersection is an exclusion with a reason, never a successful retrieval.
No post-hoc loop enlargement to make a detector correct. Three-seed Jaccard awaits
a viable model and frozen mapping. This document is not a completed localization
experiment and does not certify every semantic alias.

Official source:
https://github.com/icsdataset/hai/blob/2a814cebc9a66b06c9e5cd545e2d72e65d383737/hai_dataset_technical_details.pdf
Official graph metadata at the same revision is stored under graph_metadata with
SHA256. Digital graph files contain Python literal dictionaries despite .json;
the physical graph is JSON. Parse with json.loads or ast.literal_eval, never eval.
These graphs describe topology; they do not resolve every alias, unit or attack
parameter discrepancy, and controller graphs share boundary nodes across loops.
