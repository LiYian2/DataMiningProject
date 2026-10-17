# Review of the normal correspondence audit

2026-10-17. Read-only review of saved small tables/source under
`outputs/catch-completion/results/completion/semantics-v1` and the supplied
technical-manual text. No raw files, attacks, train4, model fitting or new lag
search were used.

**Conclusion:** the audit supports a concrete documentation conflict around
`DM-TIT02`, with the single predeclared `P1_TIT02` alternative much more
consistent with both the manual's description and normal observations. It also
correctly refuses affine/lag identification for ten constant correspondence
pairs. Neither finding certifies physical sensor identity or independent new
information. The original mappings and frozen experiments should remain intact.

## Integrity and scope

Source, metadata, freeze and raw-input-ledger hashes match the result manifest.
The tables contain35 original mappings,36 resolved candidates,612 lag rows
(36×17), and324 period rows (36×9). Each lag uses393184 fit pairs;442 fits are
identified, exactly26 candidates×17lags, with10 candidates unidentifiable.
All semantic-certification flags remain false. The raw-file hashes match the
existing normal-data contract; this review verifies ledger consistency, not a
new reading of those six raw files.

The fixed lag fit uses train1/2 prefixes only. Full train1/2 summaries include
those fit points; validation/calibration and train3 are reported separately.
All signals are already-used normal development data, not a fresh holdout.
The common8-point margins avoid unequal lag support and crossing role/record
boundaries. No detector threshold or scored channel selection changes here.

## DM-TIT02: strong support for an explicitly unresolved mapping correction

The pinned manual describes `P1_TIT02` as heating-water-tank temperature and
`P1_TIT03` as main-water-tank temperature. Its `DM-TIT02` row describes heating
water but prints the correspondence `(P1_TIT03)`. Both temperature units are
Celsius. This is a conflict within the manual itself: local layout-text lines
655/657 and1306/1307, corresponding to the frozen metadata's printed pages.
Source: [official pinned technical manual](https://github.com/icsdataset/hai/blob/2a814cebc9a66b06c9e5cd545e2d72e65d383737/hai_dataset_technical_details.pdf).

| Candidate | Zero-lag identity RMSE: train1 / train2 / train3 (°C) | Fixed fit slope / intercept | Fit-selected lag |
|---|---|---|---|
| Original `DM-TIT02 → P1_TIT03` | 7.95028 / 8.31963 / 7.78463 | 0.475939 / 10.87884 at lag0 | +8s |
| Predeclared `DM-TIT02 → P1_TIT02` | .00990391 / .00902504 / .00845933 | .9999747 / .0008736 at lag0 | 0s |

The alternative's validation1/2 identity RMSE is .0101570/.00887135°C and its
calibration1/2 RMSE is .0102354/.00761497°C. Thus the discrepancy between the two
candidate mappings is not confined to the fit rows. The alternative's train3
correlation is .999989, but this is supporting descriptive evidence, not proof
that it is an independent sensor or a literal copy. Only about7.4–8.5% of its
values are exactly equal across the three full-record summaries; the residual
disagreement is real. Quantization, acquisition timing or upstream copying are
possible explanations, not findings established by this audit.

For the original TIT03 mapping, fit affine RMSE decreases monotonically across
the entire−8…+8s grid, from .761811 to .748184°C. The selected+8 is therefore a
**boundary minimum**, not a resolved physical eight-second delay. Even after
that affine/lag fit, train3 error is .809708°C. There is no need to expand the lag
search to make a stronger mapping claim: the predeclared semantic alternative
already explains the observed conflict much more directly, while certification
should await authoritative clarification. Report “manual correspondence conflict
with a strongly supported alternative,” not “proven manual typo.”

## The ten constants are genuinely unidentifiable in the audited segments

The ten pairs are exactly constant in every one of their nine reported,
edge-trimmed segments; this is stronger than merely falling under the near-
constant cutoff. They are:

| Original IDs | HAI tags | Observed HAI / End value |
|---|---|---|
| M21 | P1_PIT01_HH | 524320 / 0 |
| M24, M25 | P1_PP01AD, P1_PP01AR | 0 / 0 |
| M26, M27 | P1_PP01BD, P1_PP01BR | 1 / 1 |
| M28, M29 | P1_PP02D, P1_PP02R | 1 / 1 |
| M30, M31 | P1_SOL01D, P1_SOL03D | 524320 / 0 |
| M32 | P1_STSP | 1 / 1 |

The seven equal constant pairs do not establish affine slope or lag, even though
identity error is zero. The three mismatched constant pairs expose a range/value
inconsistency: the anomalous524320 values are on the **HAI side**, while the End
side is0. Do not reverse this in presentation. They do not identify an offset
calibration, Boolean encoding, communication fault or alarm meaning. The audit
correctly leaves coefficients and selected lag undefined instead of fitting an
intercept and claiming success. The statements concern the audited normal
segments with their documented margins, not every possible operating state.

## Appropriate report claim

The promised35-row correspondence ledger is now complete as an **audit of
evidence and unresolved status**. It has not certified35 physical matches.
The `P1_B2016 → x1001_15_ASSIGN_OUT` fallback remains an unverified alias, and
GATEOPEN/range disagreements remain unresolved. These are useful results:
extra columns can be redundant, ambiguous or uninformative under observed
operating conditions, so column count is not a measure of independent diagnostic
information. This audit should motivate careful provenance language and future
external clarification; it does not justify changing frozen detector features
or treating current normal observations as a new evaluation set.
