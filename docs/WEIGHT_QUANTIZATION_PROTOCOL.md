# Controlled weight-only GEMV protocol v1 (Issue #10)

Issue #10 is the priority; Issue #9 is deferred. Draft work stacks on PR #8.

Fixed operation: FP16 A[1,4096] @ W[4096,4096] -> FP16 output on the local
RTX 3060 Laptop. NumPy PCG64 seed 17 draws A then W as standard-normal FP32,
then converts both to FP16. All treatments use identical original tensors.
No Qwen/historical runtime comparison, full-model or Jetson claim.

Only treatment: FP16 versus signed symmetric INT8 [-127,127], then INT4 [-7,7].
Groups contain 128 consecutive K values independently for each output column.
FP32 scale = maximum absolute original FP16 group value / positive code maximum.
Zero groups use scale 1. Round nearest ties-to-even, clip symmetrically; no zero
points or calibration. INT4 must pack consecutive row-major signed codes two
per byte (low nibble first, two's complement). GPU dequantization multiplies
FP32 scale by the signed code and rounds to FP16, then calls the identical
preallocated torch.mm/cuBLAS GEMV used by FP16. Blocks remain 256 threads.
This initial materialize-FP16 baseline is not fused packed inference.

INT8 implementation/quality checks and a measured fixed-shape run must pass
before implementing INT4. Never alter group settings/thresholds to rescue INT4.
Implementation: complete GPU dequantized weights must exactly equal CPU FP16
dequantization; output relative L2 versus full float64 reference of each
treatment's dequantized weights <=0.001. Common scientific quality criteria:
weight relative L2 <=0.01, output relative L2 <=0.02 versus full float64 GEMV
of the original FP16 weights. Also report comparison to FP16 cuBLAS output,
absolute-error percentiles, maximum, NaN/Inf counts. Quality failure is a
recorded negative result, separate from an implementation failure.

Ten warmups per treatment; 100 synchronized CUDA-event trials each, randomized
interleaving with seed 18. Every quantized timed operation includes unpacking,
FP16 materialization and cuBLAS. Record every trial and synchronized host wall;
events include possible enqueue gaps, not profiler-isolated kernel time. A
diagnostic dequant-only series runs AFTER primary timing; do not subtract
medians to claim pure GEMV duration. Setup CPU quantize+pack and GPU upload
are separate single observations; FP16 quantization is inapplicable/null.
Prepared-input inference excludes upload/D2H/setup/verification and is not
application/model end-to-end latency. No graphs, fusion, tuning or shape sweeps.

Persist packed bytes, FP32 scales, canonical JSON header separately, count all
file bytes (no fictitious zero-point storage). Report GPU persistent tensor
bytes separately from CPU-only header. Quantized modes additionally require
a 32 MiB dense FP16 workspace; report it and activation/output separately.
Measure isolated per-format Torch allocated/reserved peaks with other formats
released; nvidia-smi snapshots are device-wide live memory, NOT sampled peaks.
All formats coexist only during interleaved latency trials. Library workspace,
CUDA context and allocator caching limit attribution; retain raw counters.

Use the existing bounded worker, one attempt/120 seconds, lease fencing,
sanitized environment, GPU/CPU locks, idle/Ollama checks, memory preflight and
80 C /75 W telemetry stops. Temporary idle-sleep prevention is optional and
reverted. No driver/TDR/power-setting changes, paid APIs or model-generated code.
Persist SQLite, attempt/task/daily logs, input hashes, compiler source/PTX hashes,
driver/runtime and telemetry. Export compressed evidence plus SHA manifest.

Stage 1 clean source 93e4814: four CPU tests passed and the fixed local GPU run
completed with exact CPU/GPU INT8 dequantization and all accuracy gates passed.
Median FP16 0.213504 ms, INT8 0.542720 ms (including dequantization). Raw evidence
is in `.research-lab/weight-quantization-int8`. Only then was INT4 implemented.
INT4 CPU checks include signed nibble packing, odd counts, saturation, zeros,
group-axis extremes and deterministic inputs. Seven CPU tests passed; two GPU
tests require explicit local opt-in. Final GPU results are recorded separately.

Reproduce stage 1 (CPU-only CI installs no Torch):

```powershell
$env:PYTHONPATH='src'
.research-lab/venv-cuda/Scripts/python.exe scripts/run-weight-quantization.py --root .research-lab/new-int8 --stage int8 --allow-gpu --keep-awake
.research-lab/venv-cuda/Scripts/python.exe scripts/run-weight-quantization.py --root .research-lab/new-int4 --stage int4 --validated-int8-root .research-lab/new-int8 --allow-gpu --keep-awake
```

Requires the local Torch/CUDA environment documented in Windows setup, with
matching NVIDIA CUDA runtime headers for NVRTC. Roots must be new or completed
identical campaigns; incomplete/failed campaigns stop for inspection. INT4
runner requires successful persisted INT8 evidence. Stop/pause files are checked
before starting the single bounded task; its timeout and telemetry bound it
after launch. No permanent daemon or scheduler is enabled.
