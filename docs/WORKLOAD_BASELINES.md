# Reproducible local workload measurements

The research objective is CUDA numerical optimization toward efficient embedded
LLM inference. The six-hour Qwen figure is unverified context, not a prerequisite
or benchmark denominator. Unknown historical settings remain in
`docs/workloads/historical-qwen-3b.json`; development does not wait for them.

## Protocols

`dense-matmul-breakdown-f32-v2` computes the complete dense float32 `C=A@B`
(alpha=1, beta=0), with seeded standard-normal PCG64 inputs. CPU NumPy/BLAS and
CUDA PyTorch/cuBLAS receive identical inputs, verified by SHA256. One numerical
CPU thread is used and TF32 is disabled. Output is a complete float32 matrix;
NPY serialization is streamed to a SHA256 sink to measure serialization without
retaining large outputs. The raw trials preserve output digests/byte counts.

Every task records a first call separately, one complete-pipeline warmup, and
3–10 measured repeats. Stages are host input-copy/marshalling, output allocation,
H2D, preallocated compute, D2H, complete output serialization and correctness.
All host-output and GPU input/output buffers are allocated before transfer timing.
H2D/D2H measure blocking copy API wall time on those preallocated buffers, including
dispatch/synchronization rather than pure PCIe link time. The earlier v1 pass
used allocating Tensor.to()/cpu() calls inside its transfer stages and three
warmups. Its archived data stays v1 and is not pooled with v2. Payloads explicitly
name the protocol; queued old protocols are rejected by the updated runner.
CPU compute is BLAS API wall time; CUDA records both CUDA-event compute time and
synchronized host wall time. Events do not include transfers or allocations.
Prepared-array pipeline latency includes all declared stages, while RNG,
high-precision reference setup, backend/context initialization, queue wait and
worker startup are separately reported or explicitly excluded. It is not Qwen
inference latency. Do not directly equate CUDA-event time with full application
latency. Steady trials are consecutive per backend, not randomized cross-device
trials; results characterize this run, not universal GPU speedups.

At 128/512/1024 the reference is full float64 matmul, with absolute/relative
Frobenius error and maximum element error. Larger sizes use 32 seeded sampled
output rows, each with the **full dot product**, plus four seeded Rademacher
probes checking `C R` against `A(B R)` in blocked float64. Their full-matrix error
fields remain null: samples/probes do not certify every entry. Relative reference
error and projection residual must be finite and ≤1e-4. This precision-specific
acceptance threshold is a new baseline criterion, not an assertion about the
unknown historical workload. No singular-matrix inverse is attempted.

`controlled-qwen-numeric-fixture-v2` reads the exact bytes of
`fixtures/matmul-2x2-v1.json`, computes a complete product and emits complete
canonical numeric JSON. CPU, CUDA and local `qwen2.5:3b` use the **same matrices
and output requirement**. Qwen generates four numbers, never source code or
commands. The correct result is `[[12,-2],[7,30]]`, verified independently after
timing. First-request load and subsequent identical-prompt/cache-warm requests
are reported separately; these are not independent cold-load replications.

Fixture end-to-end stages include file parse/allocation, request marshalling,
HTTP round-trip/model generation, output parse and JSON serialization. Verification
is timed separately and included in an additional verified end-to-end measure.
Ollama load/prefill/decode/total durations are **nested server diagnostics**, not
extra additive wall stages. The raw request/response, tokens, model digest,
quantization, server version and in-flight VRAM residency are retained. CUDA
backend/context setup is separate; comparisons must use the declared boundaries.
Wrong model answers are preserved as correctness failures, with no valid speed
ratio against correct implementations. Numerical code never repairs model output.

## Run

Use a local virtual environment. This host used Python 3.12.7 and the official
PyTorch 2.6.0 CUDA 12.6 wheel because the installed driver is 566.07. Installation
reference: https://docs.pytorch.org/get-started/previous-versions/ . Torch remains
an optional dependency; CPU-only/offline CI does not install it or call Ollama.

```powershell
python -m research_lab workload --mode baseline --backend cpu --size 128
python -m research_lab workload --mode baseline --backend cuda --size 128 --allow-gpu
python -m research_lab workload --mode fixture --backend qwen --allow-gpu
python scripts/run-workload-campaign.py --max-size 8000 --allow-gpu
```

These enqueue **registered task kinds** into the existing queue and use its
fenced leases, heartbeat, subprocess timeout, task reports and attempt logs.
`--allow-gpu` asserts that unrelated GPU work has been stopped; no application is
silently killed. Actual idle/utilization/residency checks and a cooperating GPU
lock are additionally required. No arbitrary generated code or paid API is used.

The deterministic campaign ramps 128/512/1024/2048/4096/8000, CPU then CUDA, with
three steady repeats each; then runs the controlled fixture on CPU/CUDA/Qwen.
It persists queue IDs/deduplication and a 1200-second deadline under its root.
Completed jobs are reused on restart, failures are retained, and remaining time
must cover the next full 600-second numerical or 300-second fixture timeout.
Use a new root for intentional new runs. `pause` or `stop` in that root prevents
the next task. A failed numerical baseline stops the size ramp; a failed Qwen
answer is reported without discarding earlier correct measurements.

## Resource limits and telemetry

Before allocating arrays, a conservative host estimate (128 MiB + 64 bytes per
matrix element) must fit the requested cap and 2/3 of observed available RAM.
GPU allocation estimate (512 MiB + three float32 matrices) must fit 70% of observed
free VRAM. This host's numerical cap is 6 GiB. These are allocation preflights,
not OS-enforced RSS limits. Sizes above 8000 are rejected.

GPU temperature ≥80 C or measured power >75 W stops a task at the next checkpoint.
GPU temperature telemetry is required for GPU/model runs. The monitor samples
nominally every 0.5 seconds: driver, device, GPU memory/utilization, temperature,
power, SM/memory clocks and P-state, plus host RSS, process-lifetime peak RSS and
available RAM. Raw sample logs are atomically checkpointed under
`.research-lab/artifacts/telemetry/` even before task completion. Torch additionally
reports measured peak allocated/reserved VRAM; these exclude CUDA context and
other processes. Sampling adds overhead and may miss short-lived peaks.

GPU board energy is reported only when at least two actual power samples exist,
using trapezoidal integration. It includes board idle/other activity; it is not
total process energy. CPU temperature/energy and unsupported counters are null.
No power/clock setting is changed. A file lock and idle preflight cannot prevent
an unrelated application from starting GPU work later. Continuous CPU thermal
control and Jetson instrumentation are not implemented; numerical work is limited
to one host thread, explicit memory caps and per-task timeouts.

Next work implements and compares native CUDA kernels against cuBLAS; representative
LLM inference is a later validation stage. Jetson model/JetPack/power mode remain
unconfirmed. No historical speedup or 30-second target claim follows from these fixtures.

Long runs require an awake host. This session encountered Modern Standby and
preserved a lease-rejected late attempt. A bounded recovery temporarily used
SetThreadExecutionState(ES_CONTINUOUS | ES_SYSTEM_REQUIRED), clearing the request
in finally. It prevents idle sleep only; it does not alter the power plan or
prevent deliberate user sleep. API contract:
https://learn.microsoft.com/en-us/windows/win32/api/winbase/nf-winbase-setthreadexecutionstate .
The standard runner requires an awake host; no permanent service was installed.
