# CUDA matrix-kernel research v1

Goal: learn which CUDA techniques help efficient numerical work and eventually
embedded LLM inference. The six-hour Qwen story is unverified context, never a
baseline or prerequisite. Desktop GEMM results do not establish LLM/Jetson gains.

## Implementations

The trusted source `src/research_lab/kernels/matmul.cu` implements complete dense
square `C=A@B` with checked edge tiles:

| Registry case | Organization | Controlled question |
| --- | --- | --- |
| naive-strided | 16x16 threads, neighboring lanes write different rows | How costly is strided lane mapping? |
| naive-coalesced | 16x16, neighboring lanes traverse columns | Does coalescing improve the naive implementation? |
| shared8/16/32 | cooperative coalesced loads into two shared tiles | What reuse/thread-block tradeoff helps? |
| register32x8 | 256 threads, 32x32 tile, four row accumulators/thread | Does register reuse outperform one-output/thread? |
| cuBLAS | preallocated torch.mm | Strong same-dtype library reference |

FP32 and FP16-storage native variants accumulate in FP32. FP16 writes rounded
FP16 output, matching the library's input/output dtype. Native FP16 is SIMT,
not an implementation of WMMA/Tensor Cores. Compiler PTX and driver-reported
register/shared/local-memory attributes are preserved; these are static resource
evidence, not measured occupancy/cache/bandwidth. Nsight tools were not found on PATH.

BF16 and TF32-allowed are library-only policy experiments, explicitly listed as
unimplemented native cases. FP16/BF16 reduced-precision reduction is disabled.
Strict FP32 forces TF32 off. TF32-allowed removes the driver disable override
and records the Torch policy, but actual Tensor Core execution is not profiled
or assumed. Low-precision gains are quality tradeoffs, not equal-precision gains.

## Timing and correctness

Fixed seed 17 Gaussian float32 inputs are shared across variants/policies, with
original hashes. Quantization is separately timed. Outputs and device inputs are
preallocated; argument binding and NVRTC compilation are outside measured launches.
Each method has a recorded full-size first call, three warmups and 3–20 steady
trials (campaign default 10), with seeded shuffled method order. Small-shape
calibration precedes the full-size first call, so it is not a pristine cold-JIT test.

Timings include CUDA-event stream intervals and synchronized host wall samples.
For very small operations, event intervals can include stream idle/CPU enqueue
gaps; these are not profiler-derived pure instruction durations. Median/p95 and
2*n^3 GFLOP/s are descriptive. Ratios >1 mean faster than the named measured
baseline. Same-dtype ratios require valid candidate and library results.
Cross-precision ratios are separately labeled, with matching source/hardware/input
identities and both quality gates. No confidence interval/general speedup is claimed.

Checks compare with float64 references for both rounded inputs and original
float32 inputs, including input/output quantization error. Thresholds: relative
error/residual ≤1e-4 FP32, 1e-3 FP16/TF32-allowed, 1e-2 BF16. These Gaussian-GEMM
criteria do not establish downstream model quality. Up to 1024, checks are full;
larger cases use 32 complete sampled rows and four float64 projection probes.
Full-matrix errors stay null for sampled checks. Nonfinite output or unacceptable
error invalidates ratios; no numerical repair substitutes for a failed kernel.

Post-compute transfer/conversion-to-float32, serialization and verification phases
are recorded separately. Low-precision postprocessing includes conversion, so do
not call it equal-byte transfer bandwidth. The earlier baseline PR provides a
complete prepared-array pipeline comparison; kernel-only gains do not replace it.

Actual tensor storage bytes are recorded per case. Torch peak allocated/reserved
VRAM includes all retained case buffers and validation temporaries together, not
isolated per-kernel peaks. Compile attributes expose shared memory/register costs.
Actual host/GPU telemetry and conservative RAM/VRAM guards reuse the worker suite.

## Windows setup and bounded execution

No system nvcc was installed. The tested path uses PyTorch 2.6.0+cu126's NVRTC
12.6 and the NVIDIA Driver API, with local CUDA 12.6 headers for half storage:

```powershell
python -m pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cu126
python -m pip install nvidia-cuda-runtime-cu12==12.6.77
python -m research_lab cuda-kernels --size 512 --dtype fp32 --repeat 10 --allow-gpu
python scripts/run-cuda-kernel-campaign.py --max-size 8000 --allow-gpu --keep-awake
```

The actual host is RTX 3060 Laptop, 6 GiB, compute capability 8.6, driver 566.07.
No CuPy, full compiler toolkit, paid API or generated-code execution is required.
A CuPy prototype was investigated but was not used in the final benchmark path.
CPU-only validation is `python -m unittest discover -s tests -v`; GPU tests are
explicitly skipped unless RUN_CUDA_KERNEL_TESTS=1. They validate odd-sized FP32
and FP16 native outputs on the real GPU. CPU scores are never presented as GPU data.

Only closed task/implementation IDs can dispatch compilation of the fixed repository
source. Payloads cannot supply code, command text, kernel paths or compiler options.
Jobs use the existing queue, fenced leases, attempts and subprocess timeouts (120s).
The campaign has a persisted 1200s deadline, dedupe/restart rules and pause/stop flags.
`--keep-awake` is a temporary Windows system-required request restored in finally;
it is not a permanent power-plan change or protection from deliberate sleep.

Naive kernels stop at 1024, shared8 at 2048 and other custom kernels at 4096.
A small-case event calibration with a 4x cubic-scaling margin additionally skips
predicted launches >0.75s to reduce Windows TDR risk. These limits can omit useful
experiments; skipped entries carry reasons, never fabricated timings. At 8000 the
current campaign measures library policies only. GPU temperature ≥80 C or sampled
power >75 W stops at checkpoints. No risky TDR disabling or clock/power modification.

This is a first research implementation. Hardware counters, broader input
distributions, conditioning/cancellation stress, rectangular/decode shapes,
WMMA/CUTLASS and actual Jetson/LLM validation remain follow-up work.

Method references: [CUDA events and synchronization](https://docs.pytorch.org/docs/stable/notes/cuda.html),
[NVIDIA NVRTC](https://docs.nvidia.com/cuda/nvrtc/index.html).
