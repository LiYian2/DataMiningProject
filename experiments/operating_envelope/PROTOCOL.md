# Frozen operating-envelope audit

This is descriptive evaluation of saved seed-2021 TIME scores for offline CATCH
(2048-point reporting), the previously failed fixed-weight stream128 screen, and
LOO29. It is not a new detector or renewed promotion test. The old q99 thresholds,
model weights, all original results and STOP decisions remain unchanged. Other
normal-only calibration thresholds are diagnostic sensitivity points, not
deployment recommendations or a selected replacement threshold.

`protocol.json` specifies every budget, deadline and clock. At each method's
calibration alpha in {0.1%, 0.5%, 1%, 2%, 5%}, compute the **point-score** linear
quantile on the original calibration1/2 union. Use strict score > threshold.
All 15 thresholds are saved before opening labels. No validation/test/train3/4
values choose thresholds; the previously observed records remain development
data. Do not label equal nominal budgets as equal realized test false positives,
equal false-report budgets, or calibrated probability guarantees.

Both tests and normal train3/4 use the shared 1920-point warmup. Calibration and
validation use their original complete 32768-point supports without a new warmup.
All 52 events remain in every event denominator, including fully warmup A101.
The original 34/52 offline hit count uses a different support: the matched stream
comparison's count must be independently replayed rather than silently equated.

For a source sample t, q(t)=(floor(t/cadence)+1)*cadence-1. A timely hit requires
an above-threshold source sample inside the event **and** q(t) before its exclusive
end. An earlier false alarm, even if released during the event, does not count as
event evidence. By-deadline recall additionally requires q(t)-event_start <= d.
Misses stay failures; no detected-only delay average or point adjustment.

The clock ceiling replaces all valid event samples with hypothetical positives:
if the earliest possible q is outside the event, even perfect scores cannot
succeed under this reporting contract. This is conditional on the fixed report
grid, zero compute/transport cost, and audited event mapping; it is not a limit
of the architecture under all possible serving strategies. Perfect-positive
scores are a thought experiment, not an evaluated detector with zero burden.

On six separate all-normal periods report point FPR, positive reports/hour,
positive report fraction, runs of consecutive positive reports, and held alarm
state fraction. A report is positive if any newly released valid sample is
positive; the held state begins at q and ends at the next report or record end.
Never backdate state into the input window. Positive reports can repeatedly
belong to one episode; they are not independent alarms or measured human effort.
Zero state before the first valid report and the clipped final interval are
explicit finite-record conventions. No cross-record merging.

Retain AP and unadjusted F1 on the matched point support as secondary results.
Reimplement AP with full tie groups and verify against all six historical rows.
The code does not import the previous metrics, so agreement adds an independently
implemented check, not independent experimental data or a human member rerun.

Test2 seconds depend on the historical audited row-order alignment. At original
q99, also shift every test2 interval together by -59 and +59 s, leaving test1
unchanged. These are three fixed sensitivity scenarios, **not exhaustive bounds**
over all minute-precision timing uncertainty and not new labels or confirmations.
Do not select the most favorable scenario.

Inputs: 29 small files pinned in INPUTS.json to hashes already present in the
old freezes/manifests, plus the tracked 52-event eligibility table. No raw records,
weights, GPU forwards or optimizer are needed. New outputs refuse existing
directories. Fail on a changed hash, label reconstruction mismatch, nonfinite
valid score, wrong shape, invalid interval or failed historical anchor. Keep the
failure receipt; change source only with an explained repair and new commit.

Expected checks: metric boundary/clock oracle tests; original q99 values; all
52 labels; old detected/timely/coverage results; six AP/F1/FPR rows; six stream
normal FPRs; timely <= ceiling; immutable inputs. Run twice in separate output
directories and compare every deterministic CSV/JSON other than run metadata.

Budget: local CPU, one process, expected seconds to minutes, no HPC jobs. Stop
if new model execution or bulk raw-data acquisition becomes necessary. All three
methods are distinct inference contracts; their differences do not isolate one
architectural component. No across-seed uncertainty is claimed for this single
seed operational comparison. Report all budgets, all events and all normal periods.
