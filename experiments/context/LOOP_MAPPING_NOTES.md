# Conservative starting point for structure/localization

Source: HAI technical manual v4,printed pp7-8 and pp12-13. This is a documented
mapping scaffold, not a validated graph prior or causal attribution ground truth.
The current extra21 End block outputs are NOT assigned to loops solely from their
1001/1002/1003/1020 numerical prefixes. Read official graph files first.

| Loop | Explicit command/measurement relationships | Caution |
|---|---|---|
| Pressure P1-PC | PCV01D,PCV02D actuate PIT01; corresponding valve feedback PCV01Z,PCV02Z | B2016 is an older setpoint name; current x1001_15 alias needs semantic verification |
| Level P1-LC | LCV01D acts on LIT01; LCV01Z is its valve feedback | FCV03D feed-forward from the flow loop is a documented cross-loop dependency |
| Flow P1-FC | FCV03D acts on FT03; FCV03Z valve feedback | Verify FT03/FT03Z scaling before connecting a scaled score target |
| Temperature P1-TC | FCV01D,FCV02D regulate TIT01, with FT02 cascade feedback; FCV01Z,FCV02Z feedback | Verify FT02/FT02Z scaling; cascade is not a collection of independent pairs |
| Cooling P1-CC | PP04SP,TIT03 govern PP04 cooling-pump control | The prose/block diagram and tabulated PP04SP description differ in wording; do not infer units from tag name alone |

All six valve D and Z signals are documented as position command/current position,
both in percent. This supports a command-tracking diagnostic. Instantaneous equality
is not guaranteed: actuator lag, saturation, deadband and sensing noise may matter.
Unknown links and documented cross-loop links must be exempt from an indiscriminate
cross-group penalty. A learned attention edge is not proof of physical causality.

Normal-only valve audit13078562 covers all six pairs. PCV02 fit command range is
12.0-13.92868%, later normal train2 range12.0-17.17402%; only0.00754% of train2
commands exceed the fit range. Train2 feedback-minus-command RMSE=.14874 percentage
points versus fit=.09528. Thus gross unseen command range alone does not establish
the cause of the8.06% conditional-detector FPR. Small fit feedback SD=.09558 makes
modest absolute errors large after standardization. A bounded local tracking prior
and normal coverage audit are justified next; neither has yet been validated as a
detector improvement. No lag or nonlinear-grid search was performed.
