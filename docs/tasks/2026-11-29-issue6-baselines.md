# Issue #6 — reproducible local workload evidence

Issue: https://github.com/FrankieC323/real-time-llm/issues/6
Branch: `feature/qwen-workload-baselines`, stacked on draft PR #5.

Objective: reconstruct the original Qwen matrix workflow when its source is
available, and establish reproducible same-operation CPU/CUDA and end-to-end
measurements without conflating them with the historical six-hour report.

## Initial reconstruction request (superseded)

Repository source/history and Issue #6 contain no original Qwen code or prompts.
A source/model clarification was requested. `docs/workloads/historical-qwen-3b.json`
records the user-reported shape/time separately from all unknown settings. The
original workflow remains unreproduced; its bottleneck and comparable speedup
are unknown. The user clarified that reproduction is not required and must not
block development. Revised Issue #6 prioritizes cuBLAS baselines, custom CUDA
kernels, tiling/coalescing/thread organization and mixed precision toward embedded
LLM inference. The separate Qwen fixture remains exploratory evidence only.

## Decisions and implementation

- PR #5 methodology was corrected first in 0c17d74: versioned API-call protocol,
  replicated batches, separate preplanned candidate, preserved v1 evidence.
  All 47 Windows tests passed; CI passed:
  https://github.com/FrankieC323/real-time-llm/actions/runs/46324784727
- Registered `numerical_baseline` and `qwen_fixture` tasks reuse the existing
  worker, queue, leases, timeouts, deduplication and per-task/attempt reports.
- `workloads.py` defines same-semantics float32 baselines and full/sampled
  high-precision verification; a small SHA-addressed fixture defines complete
  input and output requirements. Unknown historical settings are never filled in.
- `telemetry.py` provides host RSS/peak/available memory and sampled GPU
  memory/utilization/temperature/power/clocks with checkpointed raw logs.
  Preflights, temperature/power stops and GPU/model residency checks bound runs.
- `workload_reports.py` derives reports only from actual queue results and
  refuses ratios for incompatible inputs/operations/provenance or wrong answers.
- The fixed campaign script ramps 128→512→1024→2048→4096→8000 under a persisted
  deadline, then measures the controlled fixture on CPU/CUDA/Qwen. No generated
  commands/code or paid service is dispatched.

## Local environment and validation

Windows 11; Python 3.12.7. Detected NVIDIA GeForce RTX 3060 **Laptop** GPU,
6144 MiB VRAM, driver 566.07. This is not an assumed desktop 12GB RTX or a Jetson.
Host reported 31.70 GiB RAM, with availability checked afresh before allocation.
Created a repository-local virtual environment using the existing NumPy and
official PyTorch 2.6.0+cu126. CUDA availability/device access were measured.
Downloaded local qwen2.5:3b (GGUF, 3.1B, Q4_K_M) for the **new controlled fixture**;
it is not claimed to be the historical model.

Full Windows suite: **60 tests passed in 16.430s**. Exact output:
[`../evidence/issue6-2026-11-29/tests.txt`](../evidence/issue6-2026-11-29/tests.txt).
Includes real Windows process cleanup/locking; offline recovery, methodology,
memory/thermal guards, wrong model answers, comparison rejection, and a real
bounded CPU workload subprocess. Development CUDA/fixture smoke also ran locally;
development-tree numbers are excluded from final performance conclusions.

### Allocation/transfer review and cross-platform test correction

The complete first clean campaign ran at c766706. Its v1 high-level `.to()`/`.cpu()`
transfer stages also included input/output allocation. Those actual results are
preserved in `../evidence/issue6-2026-11-29/preallocation-review-v1.json.gz` and its
SHA256 manifest; every result records a clean tree. They are not silently relabeled.

Active numerical/fixture timing protocols are v2. Host-output and all GPU buffers
are now allocated before H2D/D2H timing; transfers use blocking copies into those
preallocated buffers, including API dispatch/synchronization. The numerical v2
has one complete warmup (plus separately recorded first call and three steady
repeats) to bound the 8000-size replication cost. Payload/campaign protocol IDs
prevent old jobs from silently running a new protocol. V1/v2 are not pooled.

The initial Linux CI run failed an overly strong assertion comparing independently
sampled `/proc` RSS and getrusage peak RSS counters; Windows was matrix-cancelled:
https://github.com/FrankieC323/real-time-llm/actions/runs/46326040440 . Reported
counter values were retained, and the test now verifies both counters are measured
without imposing an ordering across APIs/snapshots. No memory values were changed
to make a test pass. Final local validation: **61 tests passed in 11.995s**, and
real CUDA v2 numerical/fixture smokes passed. The exact test-output link above is
updated to this final run. A fresh clean v2 campaign supplies the final breakdown.

## Final measured evidence

Accepted CPU/CUDA measurements cover 128/512/1024/2048/4096/8000 at clean commit
4a00295a7b60bfa73664b18da6b3ae2a291b8e4c. All passed the declared full/sampled
reference criteria, with identical float32 input hashes (seed 17), a separate first
call, one warmup and three steady trials. Full table, raw phase/error details and
equivalent-workload ratios: `../evidence/issue6-2026-11-29/summary.md` and `.json`.

At 8000, CPU compute wall median was 38.9713333s; CUDA event median 0.170194946s.
Prepared numerical pipelines were 39.8824508s CPU and 1.1361561s CUDA. The largest
GPU pipeline stages were verification (0.3421111s) and serialization (0.2880609s),
ahead of synchronized compute wall (0.1703083s). RNG/reference/backend setup are
outside these declared pipeline timings. No historical/LLM speedup follows.

At 8000, sampled relative errors were 3.31648e-7 CPU / 1.59488e-6 CUDA; projection
residuals 3.30115e-7 / 1.59764e-6. Full-matrix errors remain null. Sample maximum
absolute errors were 0.000156900 / 0.001455904. Torch peak allocated/reserved VRAM
was 801554432 / 807403520 bytes. Across accepted tasks, maximum sampled GPU
temperature was 64 C, power 49.87 W, board memory 2125 MiB, and worker peak RSS
1967939584 bytes. Worker RSS excludes the external Ollama server; CPU thermal and
energy counters remain unknown. All raw samples are retained.

The exploratory 2x2 fixture was exact on CPU/CUDA. Qwen returned [[4,10],[-2,22]]
instead of [[12,-2],[7,30]] on all four requests: relative error 0.56726245,
maximum absolute error 12. First verified application time: 2.902141s; warm median:
0.2204881s. Warm HTTP wall 0.219544s and server decode 0.180904s dominated. Its
failed-quality output has no valid equivalent-result speed ratio. It is not a
general model-quality result or the next research focus under revised Issue #6.

Modern Standby (Kernel-Power 506/507 at 2026-11-30 00:09:07–00:20:51 UTC) expired
one CPU job's lease. Fencing correctly rejected its late result; normal queue
recovery marked job 11 failed. It is preserved separately and excluded from
comparisons. One bounded 1200-second recovery pass used temporary idle-sleep
prevention and a 600-second lease; jobs 12–16 committed. The sleep request was
cleared in finally; no stale completion or job state was manually overwritten.

Raw jobs/telemetry/model outputs: `final-v2.json.gz` and SHA256 manifest in
`../evidence/issue6-2026-11-29/`. Separate artifacts preserve the rejected late
attempt, power events, recovery state and original v1 pass. Original local DB and
artifacts: `.research-lab/issue6-final-v2/`. All accepted results record a clean tree.
CI passed both platforms: https://github.com/FrankieC323/real-time-llm/actions/runs/46326905352
(Windows 61 tests in 35.050s; Ubuntu 61 in 6.964s, 2 Windows-only skips).

## Limitations and next tasks

Historical source/model/prompts are not research prerequisites. These baselines do not establish its
bottleneck or an improvement against six hours. Large outputs use sampled-row
and projection checks; their full-matrix error fields remain null. RSS is actual
process-lifetime peak; sampled GPU counters can miss transient peaks. CPU thermal
and energy instrumentation, hard RSS limits and Jetson validation remain absent.
No scheduling deployment, hardware power-mode change or generated execution.

Next: implement naive and optimized CUDA kernels on a separate feature branch,
compare with cuBLAS across sizes/precisions, and retain correctness gates. Later
test representative inference operations on the confirmed Jetson hardware.
