# Issue #6 — reproducible local workload evidence

Issue: https://github.com/FrankieC323/real-time-llm/issues/6
Branch: `feature/qwen-workload-baselines`, stacked on draft PR #5.

Objective: reconstruct the original Qwen matrix workflow when its source is
available, and establish reproducible same-operation CPU/CUDA and end-to-end
measurements without conflating them with the historical six-hour report.

## Reconstruction status

Repository source/history and Issue #6 contain no original Qwen code or prompts.
A source/model clarification was requested. `docs/workloads/historical-qwen-3b.json`
records the user-reported shape/time separately from all unknown settings. The
original workflow remains unreproduced; its bottleneck and comparable speedup
are unknown. The controlled fixture is newly specified and explicitly separate.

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

The bounded campaign will be run from the clean implementation commit. Its raw
jobs, telemetry, model responses, measured results and final CI links are recorded
in the follow-up evidence commit and draft PR. No benchmark values are fabricated
in advance.

## Limitations and next tasks

Original source/model/prompts/timing/accuracy definition remain required to finish
historical reconstruction. The new fixture and baselines cannot establish its
bottleneck or an improvement against six hours. Large outputs use sampled-row
and projection checks; their full-matrix error fields remain null. RSS is actual
process-lifetime peak; sampled GPU counters can miss transient peaks. CPU thermal
and energy instrumentation, hard RSS limits and Jetson validation remain absent.
No scheduling deployment, hardware power-mode change or generated execution.

Next: obtain the original workload; freeze its precise input/output contract and
adapter before claiming a comparable end-to-end result; use observed bottlenecks
and correctness failures to choose the next falsifiable experiment.
