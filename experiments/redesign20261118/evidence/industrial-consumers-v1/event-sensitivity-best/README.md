Separate loop retrieval and conservative minute-boundary metadata reports.

python -m experiments.redesign20261118.event_sensitivity   --package-receipt INFERENCE/package_receipt.json --out FRESH_DIR
The default is the normal-selected best catalog; --checkpoint-choice terminal
creates a separate predeclared sensitivity. No model runs, new triggers, empirical
thresholds, or label-array reads occur. Main52/direct13 metrics are unchanged.

Loop-only summaries retain all39 events without direct T labels. Unknown loops
(including HC/P2/P3) remain explicit failures in the all39 event denominator;
known-loop recall has its own explicitly labeled mapped-metadata denominator.
Top-k means the original top-k TARGET positions, mapped to known loops without
compressing away targets whose loop is unknown. This is not direct-variable or
causal-root-cause success.

For test2, first and final-positive label minutes define a deliberately broad
boundary envelope. Lower/upper timely flags are CONDITIONAL ON THE SAME SAVED
TRIGGER: lower iff start_minute+60s <= q < final_positive_minute; upper iff
start_minute <= q < final_positive_minute+60s. No alternative positive report is
searched. The final-positive minute uses end_exclusive-1ns, including exact :00
end boundaries correctly. No-trigger failures remain failures. Test1 retains its
exact-second label contract; test2 never independently certifies exact timing.


All source event rows, missing triggers and unavailable loop metadata are retained.
Three-seed summaries use sample SD (ddof=1), with no significance claim.
