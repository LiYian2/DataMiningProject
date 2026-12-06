# November 18 optional HAI round

This retrospective extension follows the completed 45-identity campaign. Main results and the final enhancement receipt predate selection of this round. HAI and the synthetic partner module are in scope. The two SWaT modules are deferred by the user.

| New HAI models in this module | Inputs | Mask | Fits |
|---|---|---|---:|
| RevIN off | B, controller | frequency | 6 |
| Channel independent | B | self only, DCL off | 3 |
| Fully connected | B, controller | all open, DCL off | 6 |
| Released operator reference | copy, controller | frequency | 6 |
| Wider HAIEnd with equal-width duplicates | wide, widecopy | frequency, shared | 12 |
| Mismatched normal context | three-field donor | frequency, shared | 6 |

All 39 fits retain L256, target count15, 8,000 backbone updates, batch32, three seeds 2021/3021/4021, and the main epoch order, optimizer rates and eight validation draws. Select best by minimum equal-run normal validation MSE every 200 updates and keep terminal independently. Store both weights, all 40 validation records, initial weight and order hashes. All post-training candidates and thresholds freeze before generating attack predictions. Reuse the original evaluator for AP, timing, normal burden, all52 events and eligible13 targets at both report periods. Display every seed, record and checkpoint and compute equal-record paired AP differences. RevIN-off retains fit-only scaling. CI/CD fix the attention mask and exclude DCL. Released uses per-patch Gumbels, the published finite additive mask, and accumulated prior mask gradients stepped before current backward according to the epoch loader batch count. Constant learning rates, common target objective and architecture are retained. Only the frequency-specific controller increment is tested.

Wide appends four raw fields to the original B+3. The two TWIT sensors appear in the boiler physical graph. The CIP-STEP1 and CIPH-STEP1 tags are sequence-state indicators for the cleaning and heated-cleaning processes, identified in the 1010/1004 control graphs. A recorded controller state may reflect its history; numerical independence from B is not assumed. Instantaneous computed error and deviation tags are excluded. Verify exact raw hashes and original HAIEnd row-index/time alignment, fit the four scalers exclusively on train1/2 fit segments, and retain constants. Widecopy appends the three original FCV commands plus LCV01D, PCV01D, PCV02D and PP04SP. Both 36-channel arms use the original canonical randomness for the first32 positions, plus independent streams for extra positions. Compare wide to B and width-matched duplicates, across both masks.

Donor windows preserve B and replace exactly the three synchronous added fields. A deterministic keyed draw over legal contiguous starts selects a normal window from the same run and split at least four window lengths away during fit, validation and calibration. For normal held-out or attack evaluation, odd-numbered runs use the frozen train1 fit bank and even-numbered runs use train2. Slot values come from one intact donor window. Report this combined change to synchrony and test context content.

Dedicated tsp single-GPU jobs share the existing four-slot/card ceilings across all optional modules. The old resource ledger remains an immutable snapshot. Current jobs and results use distinct names.
