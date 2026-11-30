# Research activity — November 29, 2026 (America/New_York)

Issue #10 completed as a controlled local weight-quantization experiment;
Issue #9 deferred. INT8 validated before INT4. Final FP16/INT8/INT4 GPU medians
including dequantization: 0.220672/0.547840/0.559104 ms. Packed memory decreases,
but runtime and allocated peaks increase. INT8 meets predeclared quality gates;
INT4 fails (11.6% output relative L2). Both implementations are numerically
consistent with their independently dequantized float64 references.

76 tests passed, including real GPU and Windows cleanup. The initial sandbox
access-denial failure is archived alongside the passing full rerun. Raw UTC
records are dated November 30. See [task record](../tasks/2026-11-29-weight-quantization.md)
and [measured table](../evidence/weight-quantization-2026-11-29/summary.md).

Next variable recommended: INT8 dequantization placement; not implemented.
No full-model, Jetson, historical six-hour or paid-service claim.

Review: [draft PR #11](https://github.com/FrankieC323/real-time-llm/pull/11).
