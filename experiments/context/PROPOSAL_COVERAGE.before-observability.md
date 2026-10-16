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
| HAI normal chronology / calibration | Expanded train1+2 fit/validation/calibration with2048-point gaps; train3 development transfer | train4 remains uninspected; no fresh attack holdout |
| HAI/HAIEnd semantics, units, lags | Normal and attack exact timestamp pairing; six D/Z unit pairs;21 End outputs traced in official graphs;18/21 highly predictable from existing inputs | Reachability does not certify block functions/units or every35-point manual correspondence |
| Fixed targets, real/duplicate/noise context | Four50-token CATCH inputs plus normal-only pure-target control, same1152updates; all4 context candidates evaluated on observed attacks | One frequency-mask setting; complete context×mask interaction factorial not run; no stable End information gain |
| Frequency/shared/independent masks | Matched21-input masks and strict variants completed under one seed | No established advantage; normal-validation loss still improving; no frequency×context interaction claim |
| GDN time-domain relationship baseline | Modern adapted GDN completed with edgewise forward/gradient checks and frozen normal statistics; persistence and matched self-edge diagnosis included | Not exact official benchmark; horizons/parameter counts differ from CATCH; normal-only paired seed confirmation completed for2021/3021/4021 |
| Soft control-loop prior | Linear controls plus small neural self/cross extension: dense and exactly3edge sparse/physical/shuffled;10fits,3conditional branch seeds; strongprior fails transfer | CATCH-specific soft-loop implementation, certified loop groups and strength sensitivity remain undone; positive pair anchors are not a full loop partition |
| Physics-feature IF comparator | Five representations complete: target/raw command/physical tracking/shuffled tracking/noise; normal and real attack evaluation | Independent implementation; cited paper's precise recipe not yet verified; no stable gain |
| Time/frequency/joint localization | Earlier8×3 study retained; new20-candidate paired-context scoring complete,25exact normal replay checks | New attacks exploratory; score improvements do not establish relationship-learning gains |
| Attack eligibility, Hit@k, joint detection/retrieval |52 events audited;13 partially covered direct-target events; all7CATCH+PCA ranks scored and replayed | No event has all named targets covered; not complete root-cause truth; loop-level truth unresolved |
| Counterfactual explanation / case review | Target/context perturbations; all13-event earlier audit; new240-case checks; onset-only persistence mechanism; normal/detected/missed/false-alarm replay | Cross-seed real-attack ranking Jaccard remains; synthetic physical feasibility limits retained |
| Three seeds | GDN learned/self-edge diagnosis across2021/3021/4021; new small contextual branch also3initializations with fixedself2021, all10fits retained | The latter is conditional branch uncertainty, not end-to-end3seeds; CATCH and real-attack ranking uncertainty remain |
| Offline HAI replay | Runnable NumPy/pandas/Matplotlib CLI and four case classes complete; saved time scores exactly replayed | This is offline evidence replay, not an online latency simulator |
| Final report/poster/reproducible submission | Evidence notes, protocols, failures, job registry and figures available | Final6–10-page report, poster, cross-member rerun and cohesive code package not completed |

**The proposal is not finished.** The bounded experiments establish useful limitations,
not a new broadly validated detector. Continue with a narrow scientific question,
record scope revisions, and do not turn every original promise into a costly grid.

Both real attack records are already observed. All new methods on them are
exploratory. Normal train3 was a frozen confirmation only for the earlier local
model family; after that it is development evidence. Train4 remains reserved,
and can confirm normal false-alarm transfer, not real-attack detection accuracy.

Current paired-context interpretation: [../relations/RESULTS.md](../relations/RESULTS.md).
Historical mask/scoring interpretation: [MASK_AND_ATTACK_RESULTS.md](MASK_AND_ATTACK_RESULTS.md).
All actual states and failed attempts: [jobs.json](jobs.json).

New self/cross evidence: [../dynamics/RESULTS.md](../dynamics/RESULTS.md).
The strong neural pair prior did not produce a reliable detector; a shuffled control passed a weak gate but coverage varied18.69–77.65%. Same-rule self+PCA isolates ordinary fusion/localization tradeoffs.720duration and288range-valid semantic interventions permodel; no attacks/train4. Current source family is stopped without a parameter grid.
