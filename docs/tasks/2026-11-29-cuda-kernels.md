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
