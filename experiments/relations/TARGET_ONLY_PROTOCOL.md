# Pure-target boundary control — normal-only addendum, 2026-10-16

The first four CATCH groups test incremental21 End outputs on top of29 existing
inputs, which already include14 controller/command signals. They cannot establish
the value of all context versus targets alone. After inspecting normal results,
add one control before inspecting this round's attack metrics:15 targets and35 zero
slots. This is a separate normal-only diagnostic, not an additional attack-table
candidate and not a full context×mask factorial.

Reuse the exact50-token initialization, stable sampler, strict frequency mask,
target-only loss plus the unchanged all-token contrastive term, fit/validation/
calibration splits, window order, paired RNG,12epochs and1152updates from the first
four groups. Select best normal-validation MSE under that fixed budget. Parameters
stay386726720; constant padding changes the contrastive inputs and is not token
removal. Preserve the original four groups and their20-candidate attack protocol.

First run the same finite forward/backward and blocked-attention checks, with an
explicit assertion that all35 context slots are zero. A small entry-point adapter
reuses train_catch.py instead of duplicating its training loop; record both adapter
and shared source. Report normal scores, all learning curves and the same240
partial-shift cases. No attacks, train4, extra seeds or hyperparameter search.
One ordinary A800 job,30-minute cap.
