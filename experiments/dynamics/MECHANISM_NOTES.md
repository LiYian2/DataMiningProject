# What can this residual observe?

These elementary identities organize the experiments. They are not a claim of a
new theorem, a proof about every trained neural network, or a replacement for
normal/real-attack evaluation.

## A preserved self path does not automatically preserve anomaly evidence

Let y_t be a measured target, h_t its past and u_t contextual history. A corrected
forecast has residual r_t = y_t - s(h_t) - d(u_t). If an offset c is present in
both y_t and all samples of h_t, if s(h_t+c)=s(h_t)+c, and if u_t is unchanged,
then the residual is unchanged. An arbitrary well-trained contextual correction
cannot remove this invariance. Its prediction MSE can improve while sustained
anomaly coverage remains poor. The nonlinear GDN self model only approximately
has this property; the actual-forward duration experiment measures its response.

For exact last-value persistence, r_t=y_t-y_(t-1). A rectangular constant offset
of length L changes r_t only at onset and offset. Only the onset lies inside the
injected interval, giving1/L inside coverage when the onset exceeds threshold
and the original interval is quiet. Threshold/background conditions matter; this
is not a claim that every real event has1/L coverage.

Earlier nonaffine RevIN evidence is a different route to a similar blind spot:
subtracting each channel's window mean removes a whole-window translation from
the normalized inputs. Its assumptions differ from an autoregressive forecast.

## A conditional residual recovers a direction, not a culprit

A separate residual q_t=y_t-g(u_t) changes by c under a target-only offset when
u_t stays unchanged. This follows by construction in the current branch, which
never reads target histories. Such synthetic sensitivity alone cannot establish
physical realism, generalization or novelty. Normal regime shift, bad context
and indirect target-derived controller outputs remain practical failure modes.

For the ideal same-unit valve relation g(D)=D, r=Z-D. A position offset +c and a
command offset -c produce the same residual +c; with squared residuals, even the
sign information is discarded. A joint shift (Z+c,D+c) leaves this residual
unchanged. Without additional independent evidence, this consistency equation
cannot uniquely distinguish a faulty position sensor, a corrupted command,
tracking lag or a real actuator response. The current neural maps need not equal
identity, so the range-valid semantic probes test rather than assume the effect.

These are observational ambiguities, not proof of any specific attack mechanism.
Our paired injections are not full closed-loop simulations: other plant/controller
signals are fixed. All six documented D/Z pairs are included, including zero-margin
cases, and no graph attention weight is promoted to causal ground truth.

## Why keep three separate outcomes?

1. Normal prediction error tests conditional fit under the observed regimes.
2. Point and interior coverage test whether abnormal evidence persists after the
   predictor has seen the changed history; a single event hit cannot answer this.
3. Source/target stress and eligible-target ranking test whether an alarm supports
   the intended explanation, while preserving its unidentifiable alternatives.

A dual score can combine different sensitive directions but also inherit their
false alarms. Max fusion and a physical prior are established design patterns;
only controlled comparisons can justify their use here. The scientific opportunity
is a reproducible account of these boundaries on fixed targets and data, with a
useful operating tradeoff if one emerges, rather than a claim that modules alone
create novelty.
