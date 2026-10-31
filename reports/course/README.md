# Course report and poster working package

This directory contains an **AI-assisted, editable preparation draft** for AIAA3111 Group 23. It is not a completed student submission. The course notice prohibits directly submitting AI-generated work as the members' completed work; the team must verify, rewrite and approve the account, then disclose actual assistance and contributions.

- [Report.md](Report.md): scientific report source following the supplied course section order. The completed render has eight main-body pages, one disclosures/reference page and six appendix pages (15 total).
- [Report-draft.docx](Report-draft.docx) and [Report-draft.pdf](Report-draft.pdf): editable draft and checked rendering. All 15 pages were visually inspected; [QA receipt](Report-draft.qa.json) binds the source, DOCX and PDF hashes. This checks the artifact, not student approval.
- [POSTER_CONTENT.md](POSTER_CONTENT.md): panel copy, figure choices, a five-minute talk track and Q&A. This is content preparation, not a rendered poster.
- [build_report.py](build_report.py): template-preserving DOCX builder owned by the main task. It supports headings, plain-text equations, simple tables, whole-line image references, `<!-- members -->` and `<!-- pagebreak -->`.
- [evidence/overview-README.md](evidence/overview-README.md): source and scope of the overview figures. The report uses `overview-swat-report` and `overview-hai-report`; larger versions suit a poster or standalone viewing.

Project-wide narrative and collaboration updates: [GitHub issue #2](https://github.com/LiYian2/DataMiningProject/issues/2).

## Current drafting status

The report separates official SWaT score/label reproduction from common normal calibration; early 18/21 context redundancy from the later real3 set; C3 real−copy interactions from M6 real−zero effects; first-alarm from whole-event retrieval; and sample time from score availability. It does not combine distinct experimental stages into a new detector. It preserves failed conditions, partial annotations and reduced proposal scope.

The bounded scientific round is complete. `experiments/repeatability/` adds eight full fits for paired C3 seeds 3021/4021 to the historical 2021 four-cell result. Figure 3 and Appendix H use the actual [primary per-seed table](../../experiments/repeatability/evidence/evaluation-v1/summary/PRIMARY_TIME_each_seed.csv) and [summary](../../experiments/repeatability/evidence/evaluation-v1/summary/PRIMARY_TIME_summary.csv). TIME AP interactions average +0.000224692±0.001164996 on test1 and +0.000654359±0.000684123 on test2 (0–1 AP, sample SD); both have two positive/one negative seed. Test1 coverage interaction is positive in all three, mean +0.5188 percentage points, while its episode interaction is also positive (+0.5253/h, unfavorable). Complete per-arm and other-score outcomes remain in the summary directory. These are metric-specific training repetitions on observed records, not proof of zero effect or new confirmation.

The saved-output `experiments/inspection_cases/evidence/cpu-v2/` analysis is complete. All three CATCH reference seeds retain 34/52 detections and only 2/52 timely first scores. LOO fit-RMS readout gives joint Top1 3/13 at the positive sample, 2/13 at score reporting, and 1/13 before event end. This differs from the earlier LOO-own-alarm 7/13 result because the alarm schedules differ. No alarms, thresholds or models change. The first run's figure-API failure is retained; the corrected run reproduces 17 numerical files byte for byte, and all 25 manifest products passed SHA256 verification.

Figure 4 uses metadata-selected earliest eligible A102; Appendix Figure A1 retains longest eligible A233. Figure 5 uses all 54.61 hours of PCV02 in original units and all eight normal blocks. Compact figures are redrawn from the saved small CSVs without new inference. Keep all 52/13 denominators and late/missed events. These are explanations of observed data, not new confirmation or a new detector. Final main figures are SWaT, HAI information/relationships, C3 repetition, A102 and normal transfer. The broad workflow belongs in the poster or discussion material if space allows.

## Template and build

The supplied course template is `05. Report Template(1).docx`, SHA256 `e9bbc608969d0c0e405491af1383cbf430a779de6b8494d25f41699e9105d8c8`. Its audited contract is recorded in the local task's `work/course-draft-20261031/artifact.md`. The main body must be 6–10 pages **including figures and tables**; disclosures, references and appendix are outside that count. Preserve A4 geometry, original fonts and member-table pattern. Do not shrink text to force the page count.

Run from the repository root with `python-docx` available, using the actual local template path:

```sh
python reports/course/build_report.py \
  --template '/home/leo/Documents/year4pj/dm/dm/2026 AIAA3111 Course Project/05. Report Template(1).docx' \
  --source reports/course/Report.md \
  --out reports/course/Report-draft.docx
```

The builder verifies the template hash and unchanged preserve-only DOCX parts, but its receipt is **not** a visual or scientific acceptance test. The current C3-inclusive render has passed the recorded page inspection. After future edits, render the DOCX with the available document tools and inspect every page again. Reflow content and page breaks if needed; preserve caption readability and the official format. Computational completion does not remove the requirement for human review and approval.

## Human review and submission checklist

- [ ] Verify every headline number against the cited small table or protocol, including units, score type, seed set and denominator. Confirm that a mean/sample SD is computed only over the stated repetitions.
- [ ] Read the primary references and confirm that background claims are supported. Existing methods such as residual scaling, LOO and historical windows must not be claimed as inventions.
- [ ] Verify the completed C3 per-seed interactions and sample SD, including positive coverage and unfavorable episode interactions; retain all secondary outcomes and the case/readout boundaries.
- [ ] Check that the report explains the original proposal's extra-information and relationship question, and does not collapse the project into localization alone.
- [ ] Independently rerun an agreed complete workflow and record who ran it, source revision, environment, command, outputs and any discrepancy. Existing automated exact replay does not certify this step.
- [ ] Have all four members rewrite and review the argument in their own words, verify their actual roles, and complete truthful contribution/AIGC disclosures. No individual contribution is assigned by this draft.
- [ ] Render and inspect every page. Confirm 6–10 main pages, readable figures/captions, intact tables, no clipping or accidental blank pages, correct author IDs, and complete references.
- [ ] Build the actual poster from the reviewed content; rehearse a five-minute explanation and questions on false alarms, coverage, partial labels, timing, controls and scope reductions.
- [ ] Confirm the published source/evidence links and record the final reviewed Git revision. Keep datasets, credentials, environments, weights and bulk arrays out of the public source package.

## Evidence and interpretation boundaries

The report appendix is the main claim-to-path index. Start with `experiments/swat/README.md`, `experiments/triage/RESULTS.md`, `experiments/triage/STORY_AND_NEXT.md`, and each new frozen protocol. Historical proposal coverage documents are dated snapshots: their “train4 unread” or “soft prior undone” entries must not override later actual results.

The new draft does not overwrite official reproduction, failed runs, immutable archives or STOP decisions. It does not assert that all proposal work is complete or promise an A+ grade. The course deliverables and members' own understanding remain substantive work after computational results are available.
