# Descriptive availability audit

Declared after CPU computation but before inspecting its scientific outcome
tables, while the independent GPU comparator is queued/running. This is an
additional descriptive view, not an acceptance gate or a changed detector.

For each real event and fixed readout, the existing first alarm's sample index t
becomes available to the offline CATCH reconstructor no earlier than
`(t // 2048 + 1) * 2048 - 1`, ignoring compute and transport cost. The corresponding
LOO contemporary-input lower bound is t. Report this lower-bound delay from the
event start and whether it is still inside the event. Misses remain misses.

This does not simulate an online alarm system, suppress old alarms, infer event
onsets, estimate wall-clock response, or compensate for future information by
shifting labels. Rankings and their support remain exactly the earlier frozen
64-sample definition. The audit illustrates information availability; it cannot
legitimize an online latency claim for an offline detector.
