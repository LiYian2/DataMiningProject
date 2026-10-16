# Limited contextual-branch seed check after the frozen pilot

Pilot13120585 completed all four fits. Only shuffled+dual passed the declared
normal3FPR<=2% and sustained-coverage gate (1.4169% FPR; gains74.76/79.00pp at
128/512). Physical+cross instead had69.64% FPR, despite better normal validation
fit. This is a control beating the intended method, not grounds to market a
shuffled prior. The next bounded question is whether that ordering is reproducible
or just this small branch's initialization and empirical calibration.

Reuse completed seed2021. Add ONLY contextual seeds3021 and4021 for sparse,
physical and shuffled: six small fits,15360updates each. Keep the exact same
frozen self-onlyGDN2021 in every run to isolate variation in the added branch.
Within each seed the three branches share initialized parameters and batch order.
This is conditional initialization uncertainty, NOT three independent end-to-end
models, dataset uncertainty or a new attack confirmation.

No architecture/strength/topk/epochs/data/scaler/score/threshold rule changes from
PROTOCOL.md. Do not include dense in the additional seeds: it fails the gate and
is not needed to distinguish physical anchoring, shuffled anchoring and ordinary
sparsity. Preserve all3score forms plus the self/dual controls, every case, learning
curve, checkpoint and calibration. Use the same720target-shift and288valve-stress
cases, which are dependent synthetic examples, not new independently drawn tests.

One ordinary dm1A800job,20minute cap, sequential runs. No attacks/train4. Exact
self and new checkpoint replays and self-state hashes remain mandatory. A failure
aborts; keep the successful earlier seed and the failure directory. Source and
adapter hashes are retained; no existing directory is overwritten.

Report each seed, paired differences and sampleSD on the same data. Do not replace
the full table by the best seed. If the shuffled control remains preferable, it
still does not establish benefit from correct physical structure. If it is unstable,
do not keep searching permutations/seeds until a winner appears. Even a stable
synthetic score needs separate real-attack evidence and an account of calibration
and source-versus-target ambiguity. No additional candidate is authorized by a
positive synthetic result alone in this round.
