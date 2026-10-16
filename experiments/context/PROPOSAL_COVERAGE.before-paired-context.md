# Proposal coverage audit — 2026-10-16

Source: `/home/leo/Documents/year4pj/dm/dm/proposal.tex`. This is a coverage audit,
not a claim that every promised item has been completed or should become a grid.
Previous coverage table retained as PROPOSAL_COVERAGE.before-mask-screen.md.

| Proposal item | Verified current status | Still required / explicit limit |
|---|---|---|
| Pinned SWaT score/label reproduction | Completed first-round reproduction | Keep published protocols separate from operational metrics |
| PCA reconstruction / Isolation Forest | Completed on SWaT/HAI; new15-target controls also complete | New-task tables are not directly comparable with86-channel tables |
| SWaT L/2,L,2L |1024/2048 valid;4096 failed and preserved | Failure is not a performance result; parameter count changes confound window length |
| CATCH full/CI/CD mechanism comparison | Four nominal masks trained; finite-sentinel semantics diagnosed; three strict controls retrained | HAI15-target249-update screen only, not converged or a full SWaT counterpart |
| HAI normal chronology / calibration | train1 fit/validation/calibration; train2/3 transfer and controlled perturbations | Broader normal training still needed; train4 remains uninspected |
| HAI/HAIEnd semantics, units, lags | Timestamp/copy/constant audit; six D/Z percent-unit pairs and bounded causal-lag audit | Full correspondence and controller-loop certification remain incomplete |
| Fixed targets, real/duplicate/noise context | CPU matched15-dimensional pilot complete; frozen CATCH conditional-mean intervention complete | Trained neural target-only/context/control factorial remains incomplete |
| Frequency/shared/independent masks | Matched21-input masks and strict variants completed under one seed | No established advantage; normal-validation loss still improving; no frequency×context interaction claim |
| GDN time-domain relationship baseline | Not run | Requires bounded implementation and matching target/context evaluation |
| Soft control-loop prior | Linear physical/shuffled/generic controls complete; official graph metadata pinned and audited | Neural soft prior, loop-group validation and matched density controls not done |
| Physics-feature IF comparator | Five representations complete: target/raw command/physical tracking/shuffled tracking/noise; normal and real attack evaluation | Independent implementation; cited paper's precise recipe not yet verified; no stable gain |
| Time/frequency/joint localization | Fixed8-model×3-form evaluation COMPLETED13094592; exact replay preserved after layout correction | One-seed finite-budget models, no score-weight search; first failed attempt retained |
| Attack eligibility, Hit@k, joint detection/retrieval |52 events audited;13 partially covered direct-target events; all7CATCH+PCA ranks scored and replayed | No event has all named targets covered; not complete root-cause truth; loop-level truth unresolved |
| Counterfactual explanation / case review | Target/context perturbations, matched4-target synthetic subset, all13-event variability/background audit, chronological cases | Cross-seed ranking Jaccard and full offline replay remain |
| Three seeds | Not expanded for new families | Current candidates lack stable improvement; original SWaT seeds do not substitute |
| Offline HAI replay | Saved scores/residuals and two full-resolution case traces available | An executable replay interface and normal/detected/missed/false-alarm case coverage still needed |
| Final report/poster/reproducible submission | Evidence notes, protocols, failures, job registry and figures available | Final6–10-page report, poster, cross-member rerun and cohesive code package not completed |

**The proposal is not finished.** The bounded experiments establish useful limitations,
not a new broadly validated detector. Continue with a narrow scientific question,
record scope revisions, and do not turn every original promise into a costly grid.

Both real attack records are already observed. All new methods on them are
exploratory. Normal train3 was a frozen confirmation only for the earlier local
model family; after that it is development evidence. Train4 remains reserved,
and can confirm normal false-alarm transfer, not real-attack detection accuracy.

Current interpretation: [MASK_AND_ATTACK_RESULTS.md](MASK_AND_ATTACK_RESULTS.md).
All actual states and failed attempts: [jobs.json](jobs.json).
