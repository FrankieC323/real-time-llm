# Revised Issue #6 — native CUDA kernel research

Objective: implement and measure local CUDA matrix multiplication variants against
cuBLAS, progressing toward efficient embedded LLM inference. Historical Qwen code
is not required; the six-hour anecdote is not a benchmark denominator.

Branch: `feature/cuda-matmul-kernels-v1`, stacked on the baseline PR #7.

Implemented trusted CUDA C++ naive strided/coalesced kernels, shared-memory
8/16/32 tiles and a register-blocked 32x8-thread implementation. FP32 and FP16
storage use FP32 accumulation; BF16 and TF32-allowed are explicit library-policy
experiments. Compilation uses bundled NVRTC 12.6 through the NVIDIA Driver API;
no system nvcc was installed. A CuPy prototype lacked a detected toolkit root,
so it was not used. FP16 headers are local nvidia-cuda-runtime-cu12 12.6.77.

Only closed registry IDs and a fixed tracked .cu source can run. Inputs cannot
supply code, paths or commands. Existing queue/worker, timeouts and resource
guards are reused. Conservative size/calibration limits skip TDR-risk launches.
The bounded campaign temporarily prevents idle sleep when requested, restoring
the request on exit. No power plan, clock, TDR setting, paid service or main-branch
merge is changed. Numerical/inference results are separate from infrastructure.

Guide/methodology: `docs/CUDA_KERNELS.md`. Files: native_cuda.py, cuda_matmul.py,
kernels/matmul.cu, cuda_kernel_reports.py, CLI/store/report integration,
packaging data and the deterministic campaign/export scripts.

Validation observed: **67 tests passed in 22.638s** on local Windows/Python 3.12.7,
including real CUDA odd-size FP32/FP16 validation of all seven implementations,
precision/nonfinite gates, closed registry rejection and real Windows worker
cleanup. Exact output: `../evidence/cuda-kernels-2026-11-29/tests.txt`.
After adding PTX-retention metadata, all 6 focused CPU/GPU tests passed again in
5.246s before measurement. BF16 and
TF32-allowed smoke jobs also passed at n=128; development-tree timings are not
used as final results. CPU-only CI explicitly skips the two GPU tests.

Final clean-commit campaign, raw artifacts, actual performance/quality table,
ranked next hypotheses and CI links follow in the evidence update. No anticipated
result is presented as a measurement. Nsight was not found on PATH; register and
shared/local-memory attributes are static compiler/driver data, not profiler
occupancy or bandwidth measurements. Full-matrix references stop at 1024; larger
sampled/projection checks have explicit limitations. All model/Jetson inference
claims remain unmeasured.

## Measured clean-commit results

Source: 9536c8466c2e910d2dc050f91d76075ddee68521, all recorded working trees clean.
Hardware: RTX 3060 Laptop GPU, 6 GiB, compute capability 8.6; driver 566.07;
Python 3.12.7, Torch 2.6.0+cu126, NumPy 2.5.5, NVRTC 12.6. Seed 17 Gaussian
inputs; three warmups, ten shuffled-order steady trials. Completed 24 GPU jobs,
73 implementation/precision/size cases; all passed both precision-specific
reference gates. Ninety-five explicit skip entries cover unimplemented native
BF16/TF32 policies and conservative size/TDR guards; no skipped timing is invented.

Full timing/p95/GFLOP/s/quality/resource table:
[`../evidence/cuda-kernels-2026-11-29/summary.md`](../evidence/cuda-kernels-2026-11-29/summary.md).
Raw jobs, phases, errors, compiler logs and telemetry are in `raw-jobs.json.gz`
with compressed/uncompressed SHA256 manifests. Twelve exact PTX blobs and their
manifest are retained under `ptx/`; all native PTX had no MMA instruction. This
static fact does not identify which instructions cuBLAS selected at runtime.
Original local DB/reports: `.research-lab/cuda-kernels-final/`.

### Own implementations, FP32 n=1024

| Method | Event median (ms) | p95 (ms) | Registers/thread | Static shared bytes |
| --- | --- | --- | --- | --- |
| naive strided | 14.240256 | 15.688704 | 40 | 0 |
| naive coalesced | 3.402240 | 3.852288 | 40 | 0 |
| shared16 | 2.671104 | 2.924544 | 38 | 2048 |
| register32x8 | 1.095168 | 1.200096 | 47 | 8192 |
| cuBLAS | 0.495104 | 0.543680 | unprofiled | unprofiled |

Coalesced mapping improved the naive median 4.19x; register blocking improved
the strided baseline 13.0x. It still took 2.21x the cuBLAS interval. At FP32
n=4096, register-blocked median was 88.883ms versus cuBLAS 27.100ms. This does
not support a claim of beating optimized libraries on the larger tested sizes.
All native n=1024 FP32 outputs had relative error 5.72e-7 versus float64; cuBLAS
was 2.61e-7. At n=128 register blocking had a 1.69x event-interval advantage,
but tiny-shape enqueue gaps/launch overhead require graph/profiler follow-up
before interpreting this as a pure hardware-kernel improvement.

### Library precision tradeoffs, n=8000

| Policy | Event median (ms) | Ratio vs strict FP32 | Sampled relative error vs original FP32 inputs | A+B+C tensor bytes |
| --- | --- | --- | --- | --- |
| FP32, TF32 off | 222.134781 | 1.000 | 1.59488e-6 | 768000000 |
| FP16, FP32 accumulation policy | 57.152000 | 3.887 | 3.59053e-4 | 384000000 |
| BF16, FP32 accumulation policy | 49.920401 | 4.450 | 2.86794e-3 | 384000000 |
| FP32, TF32 allowed | 107.029423 | 2.075 | 2.93917e-4 | 768000000 |

Errors above are sampled-row norms, not certified full-matrix errors. All also
passed random-projection checks. Thresholds differ explicitly by policy; these
are quality/performance tradeoffs, not equal-precision speedups. FP16/BF16 halve
actual tensor storage; aggregate allocator peaks include validation buffers and
cannot be described as isolated per-kernel peaks. Lower precision was not always
faster at n=128. Nothing here measures downstream LLM accuracy or Jetson speed.

Maximum sampled GPU temperature was 66 C, board power 65.13 W and board memory
913 MiB. No thermal/power guard fired. CPU thermal/energy and isolated kernel
energy remain unknown. Source CI passed both Windows/Ubuntu:
https://github.com/FrankieC323/real-time-llm/actions/runs/46331419002 . The two
GPU tests are opt-in and skipped in CPU-only CI; they ran on the local GPU.
CI exact output: Windows ran 67 tests in 22.969s (2 GPU skips); Ubuntu ran 67 in
6.811s (2 GPU and 2 Windows-only skips). Both also passed the existing CPU CLI
smoke. The local full suite ran all 67, including the actual GPU tests.

## Ranked next hypotheses (untested)

1. Implement a Tensor-Core-oriented WMMA/CUTLASS candidate with the same precision
   and accuracy contract; native FP16 currently uses SIMT and remains far behind
   the same-dtype library. Profile actual instruction selection before attributing
   the library gap to a particular mechanism.
2. Investigate register/warp tiling and vectorized/asynchronous shared-memory
   loading from the best measured custom baseline. Bigger tiles did not reliably
   win; use profiler occupancy/transactions/spill data rather than random tuning.
3. For small/skinny inference shapes, compare graph-amortized GPU execution with
   real dispatch latency to separate enqueue effects from kernel computation.
4. Test representative prefill/decode GEMMs/GEMVs and quality-sensitive inference
   operations. The earlier pipeline evidence shows validation/serialization costs
   can dominate standalone GPU compute; preserve the required output/checking
   contract and measure application latency rather than only a benchmark score.

Addition/transpose/trace and conditioning-safe inverse remain separately scoped
optional work. Jetson board/RAM/JetPack/power mode must be verified before transfer.
The historical six-hour report is not required and is excluded from every ratio.
