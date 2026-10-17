# Soft-loop family source audit

2026-10-17. Independent source/schema review; no SSH, queue change, model execution
or real-result analysis was performed for this audit.

**Verdict: ready for the numerical family freeze after the actual preflight passes.**
The runner implements four mandatory new fits and at most two additional generic
fits. A failed subprocess stops the family. Existing results and the execution
record are not reused or overwritten. The actual lambda must first be frozen with
the completed preflight evidence; source review is not a substitute for that check.

## Changes made before the new family freeze

Only the previously unfrozen `run_loop_family.py` and `loop_summary.py` were edited.
`loop_family.sbatch` did not need a change. Training, loss/helper, protocols and the
shared shell launcher remain byte-identical to `LOOP_PREFLIGHT_FREEZE.json`.

1. The runner previously checked only that the freeze file existed. It now verifies
   that its own code, the batch script, summary, trainer, helper, protocol and shell
   launcher are included in the source inventory; it checks every inventoried source
   and the frozen numerical strength/preflight manifest. The freeze file's hash is
   fixed at entry and rechecked before every action and at completion. See
   [run_loop_family.py:30](/home/leo/Documents/Codex/2026-10-11/wo/work/remote-files/experiments/completion/run_loop_family.py:30).

2. A failed child previously left its action marked RUNNING even though the family
   was FAILED. The action now records FAILED, the exception and return code before
   propagating failure. Later execution-record writes use atomic replacement;
   SIGTERM and Python interruptions stop without retry. Exclusive initial creation
   and a precheck of every result directory prevent duplicate/mixed execution. See
   [run_loop_family.py:45](/home/leo/Documents/Codex/2026-10-11/wo/work/remote-files/experiments/completion/run_loop_family.py:45).

3. The summary now checks its own frozen source and numerical evidence, anchors
   period boundaries to the saved prepared-data manifest, verifies every expected
   normal density window, and checks that each B1 window accounts for342 edges per
   frequency patch. It also checks the complete saved generic target/history/decision
   against the frozen controller. This prevents missing windows or altered analysis
   code from silently supporting a density-match claim. See
   [loop_summary.py:67](/home/leo/Documents/Codex/2026-10-11/wo/work/remote-files/experiments/completion/loop_summary.py:67),
   [loop_summary.py:175](/home/leo/Documents/Codex/2026-10-11/wo/work/remote-files/experiments/completion/loop_summary.py:175)
   and [loop_summary.py:291](/home/leo/Documents/Codex/2026-10-11/wo/work/remote-files/experiments/completion/loop_summary.py:291).

## Scheduling and preservation

The fixed order is reference **evaluation**, physical-main, shuffled-main,
physical-weak, then generic1. Generic2/3 run only while the saved controller returns
RUN; MATCHED or UNMATCHED ends matching. The range is literally1–3, and a residual
RUN after the third attempt is an execution failure. The summary runs only after
matching reaches a terminal state. Thus there are four, five or six new fits, never
a new reference fit or a fourth generic attempt. See
[run_loop_family.py:79](/home/leo/Documents/Codex/2026-10-11/wo/work/remote-files/experiments/completion/run_loop_family.py:79).

`subprocess.run(..., check=True)` is sequential; there is no background scheduling,
automatic retry or detection-metric selection. The frozen trainer's result-directory
creation also uses `exist_ok=False`, and it saves exceptions and failure inputs.
The runner preserves those outputs and checks COMPLETED status after each child.
Execution success is separate from scientific success: a correctly completed
experiment may produce scientific STOP, recorded in `family_execution.json`.

The batch script requests the ordinary `i64m1tga40u` partition, one GPU, four CPU
cores,32GB RAM and a one-hour limit. It executes the existing launcher inside the
allocation; no login-node training or nested submission occurs. Submit from the
project root with `logs/` already present. The shell sets strict failure handling;
the frozen launcher caps BLAS/OpenMP thread counts at four. See
[loop_family.sbatch:1](/home/leo/Documents/Codex/2026-10-11/wo/work/remote-files/experiments/completion/loop_family.sbatch:1).

No automatic resume is provided: a partially completed family requires inspection
and an explicitly recorded continuation plan. A hard SIGKILL or node loss cannot
guarantee a final Python journal write or a new in-flight checkpoint; existing
checkpoints/logs remain, and Slurm accounting must distinguish such interruption
from a scientific negative. The one-hour allocation is a limit, not a measured
guarantee that all six fits will finish; use the saved20-update profiles for timing.

## Producer–consumer schema correspondence

| Saved producer output | Summary expectation and interpretation |
|---|---|
| Preflight status, manifest, strength | Completed exact replay/output/RNG checks; unchanged initial state; fixed lambda and cache-manifest identity. No fitted outcome is used to set lambda. |
| `cell_config.json`, training/manifest | Cell and variant agree, seed2021,1152 updates,386726720 parameters; twelve96-update epochs; logged total loss agrees with target+.005DC+lambda×prior; selected epoch uses the original validation MSE. |
| Reference manifest | Uses `no_training`, selected-state hash and exact anchor replay; historical checkpoint identity/epoch come from the existing anchor manifest. It is not required to invent new-fit metadata. |
| `normal_scores.csv`, `channel_mse.csv` | Fifteen period×score rows and75 period×target rows; all five periods/three forms retained; TIME mean score agrees with target-mean MSE; period lengths match the saved data contract. |
| `long_probe_cases.csv` |480 cases×three forms=1440 rows per model; identical window/target/sign/length identifiers; all misses and bounds annotations retained. Aggregations retain240 cases per length,16 per target and30 per background. |
| `edge_density_windows.json` | Complete absolute-start grid for each normal period; pooled342 expected density for matching; fixed physical260 probability for cross-arm semantics comparison; per-patch/per-query densities retained. |
| `matching_after.json` | Recomputed solely from saved validation densities/strengths; complete history and decision agree, including early stop, cap and earlier-attempt tie break. Every attempted generic remains in all result tables. |

Producer evidence is in
[loop_train.py:147](/home/leo/Documents/Codex/2026-10-11/wo/work/remote-files/experiments/completion/loop_train.py:147),
[loop_train.py:165](/home/leo/Documents/Codex/2026-10-11/wo/work/remote-files/experiments/completion/loop_train.py:165),
[loop_train.py:234](/home/leo/Documents/Codex/2026-10-11/wo/work/remote-files/experiments/completion/loop_train.py:234),
[loop_train.py:305](/home/leo/Documents/Codex/2026-10-11/wo/work/remote-files/experiments/completion/loop_train.py:305)
and [context_factorial.py:277](/home/leo/Documents/Codex/2026-10-11/wo/work/remote-files/experiments/evidence_paths/context_factorial.py:277).

The gate remains exactly physical-main/TIME: implementation and density match,
three normal FPR limits, three reference-relative MSE limits, two lengths×three
coverage comparisons, and two post128 limits—16 checks. Coverage boundaries use
their underlying integer counts to implement inclusive5pp/5% limits without a
floating-point subtraction accident. Weak or frequency/joint outcomes cannot
replace the primary. An incomplete density comparison is not silently called a
negative result; a terminal invalid match prevents a semantic-superiority claim.

## Verification and remaining limits

- Python AST and shell syntax checks passed.
- Temporary stdlib runner fixtures simulated4/5/6-fit paths, a physical-fit failure
  followed by no later actions, preserved failure artifacts, existing-output rejection and duplicate-record
  rejection. The subprocess call was replaced with a small fixture; no child
  command or model ran.
- A temporary fabricated CSV/JSON fixture matching the actual producer schema
  exercised all joins,16 gates,7200 score-specific probe rows across the five core
  cells, density vectors, hashes and the full report. Removing one density window
  was rejected. This is a code check, not an experimental result.
- SHA256 checks confirm all reviewed frozen sources still match the preflight
  inventory. Real lambda, runtime and scientific outcomes remain to be checked
  from the actual jobs before any conclusion about the method.

Final new-source hashes for the owner’s family freeze:

```text
run_loop_family.py 1030546830f9230b3c0f0d0f55f9c50f963713d761f9e4ecf65072351feb9150
loop_summary.py    9344eff6cf4942b89466fbbe804c44025e8299238a381e77d19a60ad60e23885
loop_family.sbatch 376a270afd5e8144447357f3ac2117b1142d50619d99df3421b5ff35002bc40c
```
