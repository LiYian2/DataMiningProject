# Test2 timestamp representation addendum — before any model scoring

The original freeze remains unchanged. First confirmation job13072890 stopped at
the exact timestamp assertion, before any detector scores were computed. Preserve
that failure in results/hai/test2-confirmation-2021.

CPU job13073017 read ONLY the two timestamp columns. The fixed official files each
have230400 rows. Feature timestamps are unique, continuous1Hz, from
2022-08-17 00:00:01 through2022-08-19 16:00:00. Label timestamp strings have minute
precision. In every row, label_time == floor(feature_time, minute); mismatched
rows=0. Labels are chronologically nondecreasing. This is consistent with a timestamp
formatting precision difference and original row-order correspondence.

Use the original row order after asserting equal lengths and the above equality
for every row. Do not join duplicate minute timestamps, interpolate labels, shift
labels, merge minutes, or select an alignment using prediction performance. The
available label timestamps cannot independently certify sub-minute ordering; report
that residual provenance limitation. No claim of author-confirmed alignment is made.

This changes the schema validator only. All three models, source checkpoints,
scalers, inference RNG, normal-trained thresholds, metrics and complete2048-prefix
rule remain exactly as originally frozen. The original data hashes remain unchanged.
The retry writes to a new directory, results/hai/test2-confirmation-v2-2021, and saves
this addendum and the timestamp audit alongside the original freeze.
