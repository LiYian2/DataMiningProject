# Predeclared cases: automated visual review

Root inspected all three authenticated PNGs at their original generated
resolution on 2026-11-18. This is an automated artifact review, not a human
teammate's independent replay. No producer, selection, threshold, result array
or rendered artifact was edited.

The original archive SHA256 is
`ba17a542254b8527e538caf34c522d8e720599d3ca8c6af3dfe43daa8f13b70f`.
All 19 original files, totaling 4,099,460 bytes, match `MANIFEST.json`.
The completed case receipt SHA256 is
`96f97386e8c3a45ac6b927d7c0119d769d3950c8067ff7a1c062f8d5d87c1cfc`.
The preceding analysis receipt has 3,245 authenticated artifacts, scope
`main_analysis_before_cases`, and SHA256
`8573e788ca6f900203027a4bb1c5a1c2927a7e6024eae97ddf1b1a0e4d6c7b8d`.

The titles, axis labels, legends, shaded full event extents and all panels are
readable without clipping or overlap. Observation t, release q and their lag
are separate. Each report panel keeps primary report-q95 and point-q99 replay
thresholds with distinct labels. Plots retain the full three-L context.

- `earliest_eligible.png`: test1 A102, P1_PIT01. The short full event is shaded;
  point-score peaks and their later release coordinates remain visible.
- `longest_eligible.png`: test2 A233, P1_LIT01. The entire long event and later
  context remain visible; the large target excursions do not hide timing panels.
- `normal_transition.png`: train3 heater switch at index 1898, P1_TIT01.
  The command panel shows the registered step. The plot preserves point-q99
  exceedances and a primary R128 report alarm before the switch, without a
  causal claim about the switch or a population false-alarm estimate.

The supplied PDF/SVG versions are original producer exports, authenticated by
hash; visual inspection used the PNGs. This supplemental review is not itself
an original producer output or a member of `MANIFEST.json`.
