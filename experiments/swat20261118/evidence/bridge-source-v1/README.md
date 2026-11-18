CPU-only synthetic normal fixtures; no real data, real fit, test forward, or job submission.
Local torch2.12 ROCm was forced to CPU. Native released weights, both optimizer states,
best checkpoint, pending mask gradients and RNG match bitwise. Remote CUDA preflight
is separately required before scheduling the nine real fits. Package dependencies missing
locally were installed only in /tmp/catch-bridge-deps; the shared environment was not changed.
