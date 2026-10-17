# Review and runtime checks

The architecture/evaluation reviews preceded new outcomes. They recommended a
common learned nonzero target token in all cells, with zero-initialized residual
identity in the ID-on cells. This was adopted before source commit98f87ae and
preflight27. The initialized backbone/adapter digest is
`d5463e64c99cc4a7e50025d4ace001542292d014abddddc05c1e11a9c0855cbd` in every cell;
all have386,735,936 parameters. ID on/off initial actual outputs are identical
within each state setting, and every cell consumes the same random draws.

The failure-recording concern in the static architecture review was corrected
before the freeze: `failure_context` carries the actual probe phase, target
indices, original/replacement inputs and pre-forward RNG states. Failed probes
write `failure_probe.pt` alongside the model failure snapshot rather than being
misidentified as the last training batch. This corrects evidence capture; it
does not itself establish a scientific claim.

Preflight27 completed successfully. All cells passed finite forward/backward,
matching mask/Transformer conditioned inputs, zero blocked attention mass,
target value-replacement invariance and unchanged parameter-state checks.
Shared-token gradients were nonzero in every arm; ID/state gradients were
nonzero exactly when enabled and zero when disabled. Temporarily activating an
ID residual changed the actual output; its state was restored exactly afterward.

Preflight uses heterogeneous B2. Training uses B32 with changing selected targets;
the post-training value-replacement audit covers all15 choices in B15. This is
the runtime coverage actually implemented, not the larger optional preflight
matrix suggested by the reviewer. Completed per-cell manifests record the
post-training audit, frozen-source identity and exact validation checkpoint
replay. These checks support direct channel exclusion for this implementation,
not exclusion of every physical descendant or redundant source.

The independent story review (`reviews/state_identity-story-audit.md`, copied
after the scientific freeze) describes how either positive or negative outcomes
fit the broader industrial study. It did not inspect this round's results.
Later result interpretation must be based on the saved four-cell outputs.
