> 2026-10-16 更新：本文件保留前阶段的推理过程；最新实测结果和当前判断见 [MASK_AND_ATTACK_RESULTS.md](MASK_AND_ATTACK_RESULTS.md)，逐项状态见 [PROPOSAL_COVERAGE.md](PROPOSAL_COVERAGE.md)。文中的“下一步”按其当时阶段理解。

# Proposal extension plan — reopened 2026-10-15

The user explicitly asked to continue substantive extensions toward a complete,
insightful research story. Completion of the first bounded experimental round did
not complete the proposal. All prior outcomes, including negative ones, are retained.

## Research question

When does additional controller context distinguish a legitimate operating-level
change from an inconsistent change, and when does that context become a shortcut
or a source of false alarms? Can frequency-dependent channel selection exploit
the useful information while preserving target sensitivity and reliable localization?

The bridge from existing evidence is specific: own-window centering makes a fixed
shift invisible to the reconstruction residual, whereas simply restoring absolute
level creates false positives. Test the discrepancy between observed level and the
level expected from controller context. For a fixed context predictor g, a target
shift c changes mean(x)-g(context) by c. A coordinated legitimate context change
may explain the new level. This algebra is a mechanism hypothesis, not a guarantee
of performance; attacked context may also explain away a real target anomaly.

Conditional prediction, graph priors, multivariate residuals and normalization
criticism already have prior art. The contribution would require controlled evidence
about information value versus copied/alarm-derived context, frequency dependence,
and failure under corrupted context. An extra score branch alone is not enough to
claim a novel method. No priority/first-in-literature claim is made.

## Sequence and bounded decisions

1. **Normal paired audit.** Verify actual timestamps and channels, manual mappings,
   numerical copies/affine transforms, constants and explicit alarm features using
   train1; validate without refitting on its later segment and independent train2.
   Only ordinary CPU Slurm; no attack files required.
2. **Conditional consistency pilot.** Freeze a physically defined boiler target set,
   since HAIEnd observes boiler-controller internals rather than all HAI processes.
   Compare global level, existing SCADA context, added internal context and equal-size
   duplicate/noise controls, plus simple PCA/IF where relevant. Fit only normal data.
   Evaluate untouched normal chronology and fixed target/context perturbations;
   distinguish partial-window and whole-window target shifts. Save failure cases.
   A linear baseline is a feasibility/control experiment, not claimed novelty.
3. **One main CATCH extension.** If context shows usable out-of-fit predictive value
   and target sensitivity, implement the minimal target-preserving context/DC branch.
   Keep target channels fixed for loss and scoring while context varies. Compare
   learned frequency-specific masks against shared-frequency and CI/CD controls
   under matched architecture/window/training updates. Report parameter/runtime
   differences. Do not train a large Cartesian grid before the pilot.
4. **Structure and explanation.** Use documented controller loops for one soft prior
   if justified; compare learned-only, shuffled groups and matched generic sparsity.
   Freeze attack-target mappings and exclusions before Hit@1/3/5 and Recall@k.
   Include detection misses in joint success. Test whether context perturbation
   changes the claimed explanation; attention pictures alone are insufficient.
5. **Limited confirmation and deliverables.** Only a useful stable main candidate
   receives three seeds with paired comparisons. Record negative results and actual
   compute cost. Assemble an offline replay and a runnable, readable research package.

## Evaluation status after the previous round

The previously frozen test2 result remains valid for those previously frozen models.
Both test1 and test2 have now been observed. NEW method scores on those recordings
must be labeled exploratory/development evidence, not newly held-out confirmation.
Normal train2 was not part of previous fitting/calibration; it is suitable for a
new normal-transfer/controlled-perturbation check. Synthetic perturbations do not
replace real attack validation. No model/threshold selection on real attack labels.
Before any later generalized performance claim, establish a genuinely independent
evaluation design. Do not silently add another dataset or reuse a consumed holdout.

## Primary references and overlap to acknowledge

- CATCH: https://arxiv.org/html/2410.12261v5 — frequency-dependent channel masks;
  the mechanism to extend and test, not our invention.
- Official HAI manual: https://github.com/icsdataset/hai/blob/2a814cebc9a66b06c9e5cd545e2d72e65d383737/hai_dataset_technical_details.pdf
  — paired views, boiler control loops, correspondence and existing alarm signals.
- GDN: https://ojs.aaai.org/index.php/AAAI/article/view/16523 — learned sensor
  relationships and expected-behavior prediction already exist.
- Noise or Signal?: https://arxiv.org/abs/2510.04667 — normalization pitfalls in
  forecasting; does not prove an industrial anomaly-detection contribution here.
- Proposal physics-feature baseline DOI10.3390/fi18060308 still needs full primary
  text verification before its exact feature recipe/performance is quoted.

Detailed project rubric is available in the earlier provided project materials
(work/research/7-02. Project_Assessment_Rubrics(2).txt). Its weights are peer20,
poster20,Q&A30,report20,code10. It rewards clear methods, fair evidence, interpretation
and a complete runnable workflow. It does not impose a SOTA requirement or guarantee
an A+ for architectural novelty. User prefers scientific substance, so the next
work emphasizes a falsifiable contribution and its boundaries.

## 2026-10-15 pilot decision

The linear pilot finds extra-context predictive value (9.17% train2 MSE reduction)
but higher normal FPR and no overall advantage over PCA in the fixed synthetic
checks. A context-only mismatch can assign almost all alarms to healthy targets.
Therefore a large neural context/mask grid is not yet justified. One frozen-checkpoint
conditional-mean experiment is submitted first (DC_PROTOCOL.md), with zero training
updates and matching dynamic residual controls. It can test whether conditional DC
information repairs the known shift invariance; it cannot establish learned
frequency-context novelty. Full proposed trained controls remain outstanding.

PCV02Z dominates conditional normal alarm error; all six valve pairs were audited.
A physically local command-following predictor is a reasonable next bounded control,
but normal range shift alone does not explain the error concentration. Do not claim
this cause is established or silently replace the linear pilot with a better fit.

See VALIDATION_BOUNDARIES.md: HAI23.05 has only test1/test2, both already inspected.
Reserve normal train3/train4 for later frozen false-alarm transfer; new train2-based
refinements are development work. A fresh real-attack holdout is not currently
available within this release. LOOP_MAPPING_NOTES.md records only documented links.

## Final decision from frozen normal train3 confirmation

All bounded jobs completed, including CATCH mean inference13078459, local-prior
controls13078878, frozen train3 confirmation13079054 and exact diagnosis13079294.
The current local physical model does NOT pass absolute reliability: train3FPR10.01%
(vs dense84.23%,generic66.26%,PCA.053%) and full-shift Hit@1 falls99.79%->3.96%.
Its87.18% new synthetic coverage cannot be substituted for localization success.
96.04% of its injected cases retain the clean-window top residual channel; all four
related models are dominated byPCV02Z background error and replay scores/ranks exactly.

Do not expand this family to three seeds or a neural grid as if it were a validated
improvement. The next independent task is the proposal's physically defined tracking-
feature IF control, alongside a train-only units/coverage/lag audit; then design one
matched CATCH structural/context experiment from that evidence. True/shuffled/generic
sparsity controls remain necessary. Current hard linear priors do not complete the
soft neural prior item. Normal train4 remains reserved; train3 is development evidence
for any later architecture. The proposal remains incomplete despite this bounded
pilot package being complete. See RESULTS_AND_NEXT_STEPS.md for the full interpretation.
