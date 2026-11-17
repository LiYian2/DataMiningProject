# Admission decision after natural formal-access observation

Decision on2026-11-17 after21:07 UTC: change only the two dedicated GPU tsp
capacities from3 to4. Keep CPU capacity2, every running process, all scientific
settings and the existing thirty-fit FIFO task matrix. The next already-queued
copy-access fit on each card becomes eligible; no probe or additional fit is
created. The actual mutation receipt is recorded separately after execution.

The comparison holds two official fits per card. Historical S4 had two access
workers, whereas the present S3 had one. Study aggregate throughput increases
from2.1045 to3.6165 updates/s onG0 and1.8746 to3.2736 onG1. Same-profile official
aggregate throughput decreases from3.0569 to2.6925 iterations/s (score) and
1.7046 to1.5251 (label). The remaining access work is substantial and includes
expensive fifteen-view normal validation, so the measured study gain justifies
this execution choice while preserving official work in parallel.

The historical comparison uses fewer intervals, different seeds and different
epoch phases. It supports a resource decision, not a guaranteed total finish
time or a scientific treatment contrast. The equal-task progress proxy is not
a whole-package makespan. CPU samples retain their actual times and show spare
capacity; memory differences are not interpreted causally. Observe the newly
admitted formal jobs, then reassess only if actual performance or resource
pressure warrants it. Do not pause/restart4021 or alter training/validation
batching, numerical precision, budget, draws, checkpoint selection or thresholds.
