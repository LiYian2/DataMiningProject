# Localization geometry and the phase CPU decision

Independent review, 2026-10-19. Read saved small tables, manifests and the
15-dimensional geometry under `outputs/catch-next19/`; no original data arrays,
large residual/prediction arrays, SSH, fitting or GPU. Relevant small-file hashes
match each manifest. The only additional calculation was small-matrix algebra
and a deterministic synthetic fixture.

**Conclusion:** localization passes its declared development entrance, but has
shown no incremental retrieval benefit over RMS scaling. An exact identity
explains why RMS is a necessary strong control; it does not make the current
loaded GLRT mathematically identical to RMS. One fixed, inexpensive new stress
evaluation can test whether the remaining differences matter. The frequency
candidate has a clear scientific **STOP**, with no control promoted in its place.

## Actual localization evidence

The saved `case_rankings.csv` reproduces these counts over all 600 coordinate
cases; 584 events are detected for every arm because the detector is unchanged.

| Readout | Hit@1, all cases | Joint detection-and-Hit@1 |
|---|---:|---:|
| raw | 509/600 | 501/600 |
| RMS | 586/600 | 581/600 |
| unwhitened signature | 592/600 | 581/600 |
| full inverse | 575/600 | 569/600 |
| GLRT, sole candidate | 586/600 | 581/600 |

GLRT and RMS have identical **per-case** Hit@1/3/5 and joint Hit@1/3/5 indicators
over all 600 coordinate cases, not just the same aggregate. Their joint Hit@1
counts by shape are ramp512=116, sine128=120, step128=115, step512=115,
step8=115, each out of 120. Relative to raw, the entire gain of 80 cases comes
from FCV02Z (+40), TIT02 (+36), TIT01 (+3) and TIT03 (+1); no other target gains.

This is **not identical ranking**: GLRT and RMS choose different top-1 variables
in 2/600 coordinate cases, both wrong; their top-3 sets differ in 67/600 and
top-5 sets in 255/600. Including all 80 coordinated cases, top-1 differs in
4/680. Whole-event ranking uses the known injected interval. These results do
not certify online localization or physical root causes, and all-target
coordinated support makes Recall@k intrinsically uninformative about ranking.

The saved checks contain 3411 exact checks, 1284 passing algebra checks and four
exact replay tables, all four also byte-identical. The largest reported algebra
error is 1.26e-13. The original threshold is 0.6765190008313298 and was not
changed. This review checked those saved certificates and small-file hashes;
it did not rerun historical inference from original arrays.

## Why matched GLRT can collapse to a scaled residual

Use the implementation's **row-vector convention**. Let `x` be the centered
29-vector, `T` the first 15 coordinates, `E=[I15;0]` the 29×15 selector, and `B`
the 29×15 collection of leave-one-variable-out Ridge coefficients. Then

\[
 e=xA,\quad A=E-B,\quad H=E^T A,\quad
 \Omega=(C+\lambda I)^{-1},\quad D=\operatorname{diag}(\Omega_{jj}:j\in T).
\]

The Ridge normal equations give
`B[-j,j] = -Omega[-j,j]/Omega[j,j]`, so

\[
 A=\Omega E D^{-1},\qquad H=\Omega_{TT}D^{-1}.
\]

A perturbation of target `j` has residual signature **row** `h_j=H[j,:]`.
Choose the *matched penalized geometry*

\[
 G_\lambda=A^T(C+\lambda I)A
 =D^{-1}\Omega_{TT}D^{-1}.
\]

It follows exactly that

\[
 G_\lambda^{-1}H^T=D,\qquad
 h_jG_\lambda^{-1}h_j^T=D_j,\qquad
 \frac{(eG_\lambda^{-1}h_j^T)^2}{h_jG_\lambda^{-1}h_j^T}
 =e_j^2D_j.
\]

For **unregularized OLS**, if `C` is positive definite and the fitted intercept
centers the residuals, `lambda=0`, `S=Cov_fit(e)=G_0`, and `S_jj=1/D_j`.
The statistic is therefore exactly `e_j²/mean_fit(e_j²)`: RMS scaling. This
is a conditional algebraic result; it does not assert that an unregularized
fit is identifiable on the current 29 channels, nor that OLS was refitted here.

For positive Ridge penalty,

\[
 G_\lambda=S+\lambda A^TA,\qquad
 D_j^{-1}=S_{jj}+\lambda\lVert A_{:,j}\rVert^2.
\]

Thus even the **matched** positive-Ridge statistic is a ridge-adjusted scaling,
not ordinary fit-RMS scaling. The real code instead deliberately uses
`G_iso=S+eta I`, with `eta=.01 trace(S)/15`. That geometry is not `G_lambda`.
There is no general exact reduction to RMS for this actual GLRT. Matched
penalized geometry is also not automatically the true residual noise covariance;
the identity is not an argument that the declared isotropic loading is a bug.

The source implements these conventions at `localization_pilot.py:111–169`
(geometry) and `172–178` (contributions). The already saved precision/H
certificate has maximum error 7.10e-14. Full inverse has a separate identity:
`e H^-1` is the residual from context-only Ridge prediction; it does not create
additional information. A context fault can be residual-equivalent to a target
combination, precluding a causal-source guarantee.

## Saved geometry: near-equal outcomes, unequal statistics

I reconstructed `A` only from saved `H` and the 14×15 context-signature matrix,
then formed `G_lambda = S + .001 A.T @ A`.

- `G_lambda = D^-1 H` has maximum absolute discrepancy **6.26e-15** with
  `D_j=1/(G_lambda)_jj`.
- `G_lambda^-1 H.T = D` has relative Frobenius discrepancy **2.95e-13**
  (absolute maximum 1.29e-10, with `D_j` as large as 417.87).
- `G_iso` differs from `G_lambda` by **1.5674%** in relative Frobenius norm.
  This small aggregate difference is not evidence of negligible directional
  effects. `H` has condition 17.50; `G_iso` has condition 411.43.
- The fitted `D_j * RMS_j²` ranges from **0.20375 to 0.99771**. In particular,
  the positive-Ridge matched statistic cannot be substituted for RMS without
  changing low-residual-variance channels.
- Express the actual GLRT as `(u L)_j²`, where `u_j=e_j/RMS_j` and
  `L=diag(RMS) G_iso^-1 H.T diag(denominator^-1/2)`. RMS corresponds to `L=I`.
  Actual `L` has diagonal entries **0.57183–0.99913**, maximum absolute
  off-diagonal entry **0.18595**, and off-diagonal Frobenius norm **0.44522**.
  The smallest diagonal is FT02Z. Current scores are not globally an
  insignificant numerical perturbation of RMS, despite identical hit indicators.

A separate six-variable/three-target synthetic check used seed 20261019,
`C=R R.T+diag(linspace(.3,1.4,6))` with standard-normal 6×6 `R`, and 40 normal
three-vector residuals. The matched identity holds to 2.23e-15 at lambda=0 and
1.78e-15 at lambda=.4. At lambda=0 it matches RMS to 2.67e-15; replacing matched
geometry with the declared isotropic 1% loading produces a nonzero difference
(maximum .14638). At lambda=.4, matched GLRT and RMS also differ. This verifies
both the identity and the limits of extrapolating it to the current statistic.

## Is another localization stress worthwhile?

**One bounded CPU confirmation is reasonable; another model/GPU round is not
required for this question.** Its purpose would be practical discrimination,
not proving inequivalence, which the algebra and saved rankings already show.
The current large coordinate-shift atlas has a high detection ceiling and
largely saturated target retrieval, so aggregate ties alone do not establish
equivalence under other failure forms.

Freeze the existing five readouts, matrices, detector, thresholds and event
aggregation unchanged. A small prospective stress should use predetermined
new normal-background locations and a practical target freeze/flatline operator
over **all 15 targets**, rather than select the two disagreements or channels
where GLRT looks favorable. Retain all detection misses and include the simple
RMS control as the principal incremental comparison. A separately fixed sparse
multi-target operator can probe rank-one misspecification if already in the next
protocol, but it cannot supply unique physical-source labels. Train3 remains
development; new generated cases are not a new real-data holdout.

What would change the recommendation is a predeclared, practically meaningful
**joint retrieval advantage over RMS**, without concentrated target/background
regressions. Merely reproducing a gain over raw cannot support a new
propagation-aware method claim. If RMS ties or beats GLRT again, retain the
simpler readout and report the geometry/control result; do not tune covariance
loading or choose a new readout after the fact. Direction matching and
reconstruction-based contribution have direct prior art, including the
[INL leave-one-variable-out fault diagnosis study](https://inldigitallibrary.inl.gov/sites/STI/STI/Sort_65397.pdf)
already examined in `next19-literature-opportunities.md`. The identity here is
an explanatory derivation, not a priority claim for a new theorem.

## Phase CPU result: preserve the STOP

All five original normal LOO arrays replayed exactly. All 512 interventions have
nonzero realized dose; all marginal-value certificates pass, with maximum
Fourier-magnitude discrepancy 1.64e-16 and score-invariance discrepancy
5.56e-16. The comparison is not failing because of a broken circular-shift
certificate. All 3072 case/arm rows remain in the saved tables.

| Arm | Train3 normal alarms / 61 | New alarms / 480 target shifts |
|---|---:|---:|
| time LOO | 24 | 108 |
| shared real | 29 | 92 |
| shared complex | 31 | 89 |
| frequency real | 22 | 64 |
| **frequency complex, candidate** | **23** | **61** |
| power diagnostic | 2 | 0 |

The candidate passes only **2 of 12** gates: the two validation-period FPR checks.
Train3 FPR is **37.70%**, above 10%; new-alarm gains against the four prediction
controls are **-47, -31, -28 and -3 of 480**, whereas +24 was required. Only
3/15 targets are nonworse than time LOO, and those three are all zero-success
ties. All four signed-shift checks fail (-14, -9, -9, -15 of 120; tolerance -6).
Candidate and time LOO have the **same** two clean-alarming probe backgrounds
(indices 34 and 59), so their 47-case deficit is not explained by different
clean-alarm ceilings. Existing pointwise q99 results are a different evaluation
unit and must not be compared directly with this window-q95 FPR.

The complex model does have lower normal mean reconstruction error than time
LOO on both validation periods and train3. That predictive improvement has not
translated into robust anomaly sensitivity under this contract. This is a useful
separation between predictability and detectability, not evidence that all phase
relations are useless. Frequency-specific capacity is much larger and unmatched,
and the candidate's mean per-point score increase is larger near the artificial
circular seam than away from it (approximately .025 versus .003 for ±16 and
.102–.104 versus .024–.025 for ±64). This does not mean that most total added
energy is at the seam; the near-seam interval is only 128/2048 samples.
A physical timing-fault claim
would require separate noncircular evidence even if the gate had passed.

Do not promote shared-real, another control or a retuned threshold. A separately
authorized frozen-CATCH diagnostic can answer its own question, but cannot
rescue this linear candidate. No additional frequency-model fit or parameter
search is supported by this CPU result.
