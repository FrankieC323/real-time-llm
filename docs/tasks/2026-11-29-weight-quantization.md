# Issue #10: controlled weight-only quantization

Review: [draft PR #11](https://github.com/FrankieC323/real-time-llm/pull/11).

Branch `feature/weight-quantization-v1`, stacked on draft PR #8. Issue #9 is
deferred. Session Nov 29 America/New_York; raw timestamps Nov 30 UTC.

Objective and controls: [protocol](../WEIGHT_QUANTIZATION_PROTOCOL.md). Only
weight width changes: FP16/INT8/INT4. Fixed GEMV A[1,4096] @ W[4096,4096], FP16
activation/output, seed 17, same original tensors, group size 128 along K per
column, FP32 symmetric maxabs scales, nearest-even rounding. INT4 is packed two
signed nibbles per byte. Identical 256-thread mapping materializes FP16 weights,
then identical preallocated torch.mm/cuBLAS. No graphs/fusion/tiling/tuning sweep.

INT8-only clean source [93e4814](https://github.com/FrankieC323/real-time-llm/commit/93e4814f761eb3476c644a7c985220d29a488d24)
passed full GPU/CPU dequantization equality and all accuracy gates BEFORE INT4
implementation. FP16/INT8 medians 0.213504/0.542720 ms. Initial INT4 source
[69ba3cf](https://github.com/FrankieC323/real-time-llm/commit/69ba3cf98fd5138b7a632e5f80e4ac1beb2c6715)
passed implementation but failed scientific quality. Both runs are retained,
not pooled into the final comparison.

Final clean source [641be36](https://github.com/FrankieC323/real-time-llm/commit/641be36c679c94d3b89d2ec95b9c3343fe2139b2).
RTX 3060 Laptop 6 GiB/capability 8.6, driver 566.07, Torch 2.6.0+cu126,
CUDA/NVRTC 12.6, Python 3.12.7. Ten warmups; 100 interleaved synchronized trials
per format, randomized order seed 18. TF32/reduced-precision reductions off.
Input and FP16/INT8 packed hashes match the successful prerequisite run.

Final table and setup/host-wall/diagnostic metrics:
[measured summary](../evidence/weight-quantization-2026-11-29/summary.md).
FP16/INT8/INT4 persistent bytes including all scales/header:
33,554,573 /17,301,664 /8,913,078 (1x/1.9394x/3.7646x compression).
Median GPU latency including all dequantization: 0.220672/0.547840/0.559104 ms.
Output relative L2 vs full float64 original-FP16 reference:
0.000202632/0.00637184/0.115774. All implementations passed, all outputs finite;
common scientific weight <=0.01/output <=0.02 gates pass FP16/INT8, FAIL INT4.
Settings were not changed to rescue it. INT4 latency ratios are not
accuracy-qualified speedups. Error percentiles/NaN/Inf counts are in raw data.

Quantized modes each retain 524,288 scale bytes and an additional 32 MiB dense
FP16 workspace. Activation/output each 8,192 bytes. Headers (CPU-only) are
141/160/182 bytes. Isolated peak Torch allocation: 67,125,248/84,426,752/76,038,144
bytes including library allocations. Reserved peaks: 69,206,016/85,983,232/90,177,536.
Device-wide live snapshots 215/231/235 MiB are NOT physical VRAM peaks; physical
per-process peak unknown. Allocator reserved memory is not useful weight storage.

Supported: smaller packed storage did not accelerate this materialize-FP16 path;
quantized latency is about 2.48x/2.53x FP16 and allocated peaks increased.
Dequant-only diagnostic medians 0.384000/0.363520 ms indicate substantial
materialization cost. Do not subtract separately timed medians or claim a
profiled bottleneck. No general model/Jetson/historical six-hour claim.
Model quality, fused inference, other inputs/seeds/shapes remain inconclusive.

CPU quantization/upload are single observations, not stable bandwidth estimates;
first FP16 upload may include lazy backend costs. Prepared-input GPU/host-wall
latency excludes setup/upload/D2H/verification, not full LLM application latency.
Unlocked whole-campaign telemetry: SM 1282–1725 MHz, memory 5500–6000 MHz,
55–59 C, sampled board power 15.04–31.99 W. Power limit/per-operation energy unknown.

Recommend ONE next variable: **INT8 dequantization placement**, materialized
FP16 versus on-the-fly GEMV, holding shape/seed/group/dtypes/gates fixed.
INT8 meets quality gates and materialization is costly. NOT implemented here.

Files: weight_quantization.py, kernels/dequantize.cu, native_cuda.py trusted
entry/binding support, store/worker/reports integration, quantization_reports.py,
bounded campaign script, tests, protocol/evidence/docs. Reuses bounded worker,
single-attempt 120s timeout, fencing/locks, credential isolation, resource stops.
No daemon, permanent host changes or paid APIs.

Validation: **76 tests passed in 35.573s**, including four actual GPU tests
(odd-size FP32/FP16 kernels, fixed INT8 and INT4 GEMV) and real Windows cleanup.
Command: set PYTHONPATH=src, RUN_CUDA_KERNEL_TESTS=1,
RUN_WEIGHT_QUANTIZATION_TESTS=1, then `.research-lab/venv-cuda/Scripts/python.exe
-m unittest discover -s tests -v`. Seven new CPU tests cover signed packing/odd
counts, zeros/extremes/group axis, saturation/ties, rejected payloads,
deterministic inputs and quality/nonfinite gates. CI stays CPU-only (four GPU
skips; Ubuntu also skips two Windows-only tests). First sandboxed suite had
75 passes/one tasklist access denial; complete rerun with process inspection
passed all 76. [Passing log](../evidence/weight-quantization-2026-11-29/tests.txt)
and failed log are retained.

CPU-only [CI run 46355494474](https://github.com/FrankieC323/real-time-llm/actions/runs/46355494474)
at 6c0001e passed: Windows 76 tests/4 GPU skips in 19.136s; Ubuntu 76 tests/
6 skips (GPU + Windows) in 6.863s. Both CLI smoke benchmarks passed. Archived
hashes and saved-output relative-error calculations were independently checked.
Test log path prefixes are normalized with original/normalized SHA manifests;
unmodified originals remain local. These final handoff additions change docs only.

Evidence directory: `docs/evidence/weight-quantization-2026-11-29/`: three raw
job exports with SHA manifests, exact activation/output/float64-reference NPYs,
headers and PTX with artifact-manifest.json. Content-addressed large original/
packed weights and scales remain locally at paths in raw evidence. SQLite
roots `.research-lab/weight-quantization-{int8,int4,final}` retain attempts,
task/daily reports. Source/input/PTX hashes and fixed RNG allow reproduction.
Next: review draft results, then decide whether to open the recommended INT8
placement experiment. Issue #9 deferred; no unresolved original-source dependency.
