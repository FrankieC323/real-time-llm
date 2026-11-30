# ChatGPT → Codex context handoff

Updated 2026-11-23. This is a hand-written, versioned transfer of the essential project discussions, **not** a synchronization or transcript merge. ChatGPT and Codex chat histories remain separate.

## Research objective
This project was assigned in research with Professor Alex Doboli at Stony Brook University. The user wants **faster, reliable LLM-related numerical computing on embedded hardware**, with a particular focus on matrices:
- multiplication, addition, trace, inverse, transpose and related operations;
- design for limited memory and compute, CUDA and alternate algorithms;
- optimize speed and memory while preserving numerical or downstream model accuracy;
- research fresh hypotheses, implement competing approaches, tune, benchmark, reject failures and repeat.

The motivating starting figure from the conversation: a Qwen 3B / CUDA / LLM-driven implementation was said to take **approximately six hours** for an 8000 x 8000 multiplication. Target **under 30 seconds**. This is a *user-reported context figure*, not a verified benchmark. The end-to-end execution path and what the LLM is actually doing were not demonstrated. The first technical milestone is a controlled decomposition of what costs six hours: reasoning/orchestration, parsing/generation, matrix arithmetic, memory and I/O. Do not claim that dense 8000x8000 GPU matmul itself inherently takes six hours.

The target device was originally called NVIDIA Jetson Nano; planning subsequently mentioned an Orin Nano 8GB Super. **Do not conflate the two.** Verify model and power mode before final hardware experiments. Desktop host discussed: Windows with RTX 3060.

## Research ideas to explore, not conclusions
1. Mathematical baselines: exact GEMM with established CUDA/BLAS kernels, tiled kernels, precision selection, memory locality. First compare like for like.
2. Operation-aware or structure-aware representations: block/sparse/low-rank methods and compression where the workload permits it.
3. HDC-inspired representations: assess whether they preserve the algebra and accuracy needed for actual matrix/LLM operations; compare with precise baselines.
4. Adaptive approximation / mixed precision: quantify tradeoffs on numerical error and end-to-end task accuracy.
5. Resource-aware scheduling and memory transfers on a constrained device.

These are *hypotheses*; require falsifiable criteria, accepted numerical tolerances and representative workloads. An approximate method must not silently replace an exact operation.

## Autonomous laboratory requirements from the discussion
- A director/orchestrator coordinating specialized research, implementation, optimization, validation, benchmarking, and reporting roles.
- Continuously operate **when the user's local Windows desktop is awake and running**; no cloud-hosting costs by default.
- Generate a report after *each task*, and a consolidated daily report with hypotheses/results, code changes, latency/accuracy/memory/energy against baselines, blockers and next steps.
- Continue without human involvement for bounded reversible work; ask only about consequential ambiguity, material change of research direction, spending, external access, irreversible/dangerous actions and scientifically unresolved requirements.
- Local-first Ollama for zero per-token API charge, with explicit opt-in for any paid model. Electricity still costs money; local GPU use must not bias benchmark results.
- Isolation: separate branches/worktrees, controlled runtime privileges, secrets management, timeouts, leases/retries, telemetry, test gates; no unfettered execution of LLM-generated commands.
- The ChatGPT daily report automation previously existed but reports were limited without a live task/benchmark feed. **Do not infer any automatic connection between locally stored results and ChatGPT.** Prefer GitHub artifacts and issue/PR summaries as the durable bridge.

## Current repository state (snapshot; re-check)
Repository: `FrankieC323/real-time-llm` (private)
- Default `main` currently has initial README only.
- Working branch `feature/research-harness-v1`, draft PR: https://github.com/FrankieC323/real-time-llm/pull/1
- Autonomous loop tracking issue: https://github.com/FrankieC323/real-time-llm/issues/2
- Python code under `src/research_lab/`, basic tests under `tests/`.
- Local Windows install in `docs/WINDOWS_LOCAL_SETUP.md`.
- Local research proposal and second-pass reviewer (Ollama), simple persistent queue, CPU/optional CUDA microbenchmark, daily/task reporting scripts.
- Verified GitHub Actions CI passed on recent feature-branch push. **No measured Jetson/LLM accuracy or energy results are documented.**
- **Not yet built:** independent code-writing and experiment-design loop, reliable recovery/retries, full telemetry, isolated agent execution, event-driven notifications, and live Windows/Jetson deployment.

## Suggested engineering sequence
**Phase 0 — Audit:** inspect code and CI; reproduce unit tests; verify local Python/Ollama and hardware specs; identify exact matrix/LLM workload and baseline data format.
**Phase 1 — Durable worker:** queue leases, watchdog/timeout, concurrency control, crash recovery, run budgets, resource monitoring and structured task artifacts.
**Phase 2 — Isolated implementation agent:** worktree-only code edits with subprocess sandbox, tests and draft PR workflow; explicit permissions for destructive/privileged work.
**Phase 3 — Experimental pipeline:** reproducible kernel vs full-LLM workloads; accuracy criteria, telemetry, results DB, fair baseline comparison, device-specific validation.
**Phase 4 — Evidence-driven director:** ranked hypothesis backlog and no-repeat policy; propose/implement/test/review/replan cycle with independent validation.
**Phase 5 — Reporting:** task-completion GitHub summaries and daily report linking commits, data artifacts and unresolved choices; optionally automate delivery from repository.

All phases are proposals, not completed work. The user wants engineering to proceed without unnecessary approvals once bounded safety gates are in place.

## Working split between chat contexts
- **ChatGPT / Real Time LLM project:** research direction, literature analysis, scientific tradeoffs, review of reported results.
- **Codex using this repo:** code changes, local testing, controlled benchmark runs, PRs and experiment artifacts.
- **GitHub:** durable context, branches, PRs, issues, measured results and decisions connecting the two.

## First Codex task request
Read `AGENTS.md`, this file, `docs/ROADMAP.md`, `docs/WINDOWS_LOCAL_SETUP.md`, GitHub PR #1 and issue #2. Audit the current implementation. Then **plan and implement a bounded local worker reliability upgrade** (task leases/crash recovery, timeouts, logging, explicit concurrency and GPU exclusion policy), with tests and an isolated PR branch. Do not add cloud hosting or paid API dependencies, do not enable unrestricted model-generated command execution, and do not claim 24/7 deployment until validated on the user's actual Windows machine. Report exact tests and any remaining limitations.

## Worker reliability milestone (2026-11-23)

- Implemented in branch `feature/worker-reliability-v1`.
- The SQLite queue now closes connections explicitly, supports atomic lease claims, expired-lease recovery, bounded retries, deduplication, and per-task timeout fields.
- Task execution uses an isolated subprocess; default task timeout is 300 seconds and the worker enforces concurrency 1.
- CUDA benchmarks are blocked unless `RESEARCH_GPU_EXCLUSIVE=1`, and the worker still does not execute model-generated shell commands or modify Git.
- Verification: `python -m unittest discover -s tests -v` passed all 13 tests on Python 3.12.7.
- Local end-to-end validation: a CPU 128x128 float32 benchmark completed through the queue and subprocess worker. The measured median was approximately 0.000337 seconds with relative float64 reference error approximately 1.943e-7.
- This is only a standalone CPU kernel microbenchmark. CUDA, Ollama coexistence, Windows scheduling, Jetson, memory and energy remain unvalidated.

## PR review corrections (2026-11-23)

- Added claim-specific lease tokens and lease-owner checks for finish, retry and heartbeat renewal.
- Added stale-worker tests with two workers reclaiming the same job.
- Added atomic active-deduplication migration and a partial unique SQLite index.
- Added concurrent enqueue tests and cross-process GPU resource locking.
- Added Windows `taskkill /T /F` cleanup and POSIX process-group cleanup for timed-out subprocesses.
- Full suite result after corrections: 19 tests passed.

## Final review corrections (2026-11-23)

- `Store.retry()` now performs one `BEGIN IMMEDIATE` transaction with atomic, lease-fenced queued/failed updates; stale workers cannot alter a reclaimed job.
- Added a concurrent retry/reclaim regression test and real Windows resource-lock and process-tree integration tests.
- Windows task termination now requires a successful `taskkill /T /F` result and verifies the parent exits; failed or stalled cleanup falls back to direct process termination.

Validated 2026-11-29 on Windows/Python 3.12.7: 24 tests passed, including real
cross-process lock contention, process-tree termination, retry/reclaim and
write-lock expiry regression tests. The corrected cleanup test checks tasklist's
exit status and descendant death before pipe collection; all 24 tests passed in
9.207s outside the restricted process sandbox, against this PR's isolated source.
See `docs/tasks/2026-11-29-pr3-corrections.md`.

## Autonomous director v1 (2026-11-29)

Issue #4 is implemented on `feature/autonomous-director-v1`, stacked on draft
PR #3 (`feature/worker-reliability-v1`). See `docs/DIRECTOR.md` for invocation,
schema, controls and limits. The director is opt-in, not a scheduled service.

- Local Ollama generates schema-constrained proposals; a separate fresh reviewer
  conversation must explicitly approve them. Both can use the same model weights.
- The existing worker runs only registered CPU float32 matmul/einsum experiments
  at 128/512/1024 with paired baselines and float64 correctness reference.
- SQLite persists immutable campaign budgets, baseline definitions, global
  experiment identities, queue links, reviews, evaluations and transition history.
  Queue reservation and state linking are one write transaction.
- Recovery reuses durable jobs/results; failed/rejected identities cannot be
  retried by rewording or reseeding. New implementations need new registry IDs.
- Runtime/attempt/cycle/idle/no-progress limits, one-thread numerical subprocesses,
  cooperating process locks and between-task pause/stop flags bound campaigns.
  Workspace caps are conservative estimates, not hard RSS or thermal limits.
- Ollama requests now share the GPU lock with cooperating CUDA benchmarks. The
  director does not schedule CUDA, call paid APIs, execute generated code, edit
  Git, merge PRs or install scheduled startup.
- Reports contain raw samples, error, provenance, source hashes and explicit nulls
  for unmeasured memory/energy/clocks/power/LLM accuracy. Observed extrema are not
  confidence intervals; missing evidence is inconclusive.

Live local qwen2.5:7b smoke on clean commit ddddcf2: reviewed 512x512 and 128x128
einsum experiments were measured and evaluated; the first was inconclusive
(0.931x median ratio, observed range overlapped the target), the second falsified
the 5% speedup claim (0.711x). The campaign stopped at its two-cycle cap. Initial
exploratory malformed proposals and review rejections were recorded safely.
After an additional CI-discovered second-boundary bug, PR #3 correction 30494bb
preserves full lease timestamp precision; a deterministic clock test prevents
regression. The isolated worker suite passed 25 tests; the final combined local
Windows suite passed 45 tests. The initial 44-test Ubuntu/Windows CI passed, and
the final precision correction is separately validated in the task record. Draft PR #5:
https://github.com/FrankieC323/real-time-llm/pull/5. Detailed validation and evidence are maintained in
`docs/tasks/2026-11-29-director-v1.md`. This does not validate continuous desktop
operation, Windows scheduling, CUDA/Jetson or end-to-end Qwen inference.

## PR #5 methodology correction

V1 einsum timings include optimize/path-selection overhead despite the archived
"kernel only" label. Interpret those trials as API-call latency only. Definitions
and raw v1 evidence are preserved. Active v2 uses new baseline/candidate IDs,
three batches with three warmups/method, seeded/alternating order, and optionally
an explicitly preplanned einsum path. New campaigns are required across protocol
versions. See `docs/tasks/2026-11-29-pr5-methodology.md`; 47 Windows tests passed.

## Issue #6 measurement foundation

`feature/qwen-workload-baselines` adds registered worker tasks for controlled
same-semantics CPU/CUDA float32 matmul breakdowns and a small local Qwen numeric
fixture. See `docs/WORKLOAD_BASELINES.md` and the Issue #6 task record. User-confirmed
revised objective: optimize CUDA matrix operations toward efficient embedded LLM
inference. Historical Qwen source is not required and must not block research;
the six-hour anecdote is never a speedup denominator. Local hardware
is an RTX 3060 Laptop GPU with 6 GiB VRAM and 31.70 GiB host RAM, not a verified
Jetson. Optional local PyTorch 2.6.0+cu126 and qwen2.5:3b support the new fixtures.
The harness records raw phases, numerical errors, actual resource counters and
unknowns separately. Large-size verification is sampled, not full-element proof.

Clean 4a00295 baseline evidence covers CPU/CUDA 128 through 8000, with 61 local
tests and Windows/Ubuntu CI passing. At 8000, CUDA event median was 0.170195s and
declared transfer/serialization/verification-inclusive pipeline 1.136156s. The
evidence archive includes a Modern Standby/lease-rejected attempt and bounded
awake recovery. Next feature implements naive/tiled/coalesced CUDA kernels and
explicitly labeled mixed-precision comparisons against cuBLAS. No Jetson or LLM
inference acceleration claim follows from standalone GEMM.

## Revised Issue #6: native CUDA research

User explicitly superseded historical reproduction: CUDA optimization toward
small/embedded LLM inference is the objective; unavailable Qwen code is not a
prerequisite. PR #7 preserves measured CPU/cuBLAS baselines. Draft PR #8 on
`feature/cuda-matmul-kernels-v1` adds trusted native CUDA naive/coalesced/shared
tile/register-block implementations and precision-gated comparisons.

Clean source 9536c84 produced 24 local GPU jobs/73 measured cases spanning
128/512/1024/2048/4096/8000 and FP32/FP16/BF16/TF32-allowed policies. Custom
kernels have conservative TDR limits (8000 library-only). All measured cases
passed their declared full/sampled reference gates. At FP32 n=1024, register
blocking was 13.0x faster than our strided naive implementation but still took
1.095ms versus cuBLAS 0.495ms. At n=8000, library FP16/BF16 were 3.89x/4.45x
strict FP32 with explicitly larger errors; this is a precision tradeoff, not
an LLM/Jetson claim. See `docs/tasks/2026-11-29-cuda-kernels.md` and raw evidence.
67 local tests included real odd-size CUDA validation; source CI passed Windows
and Ubuntu with GPU tests explicitly skipped there. No unrestricted code or
paid APIs enabled. Next: profiling and Tensor-Core-oriented kernels, then
representative inference shapes/quality on confirmed hardware.

## Issue #10: controlled weight quantization takes priority

Issue #9 is deferred. The fixed 1x4096 @ 4096x4096 GEMV compares only FP16,
INT8 then packed INT4, with FP16 activations/output and group size 128. Both
quantized formats materialize FP16 then use identical cuBLAS; no graphs/fusion/
tiling/tuning. INT8 source 93e4814 passed GPU correctness and quality before
INT4 implementation. Final clean measured source 641be36: FP16/INT8/INT4 medians
0.220672/0.547840/0.559104 ms including dequantization. INT8 quality passed;
INT4 output error 11.6% fails the fixed 2% gate. Smaller persistent weights did
not accelerate this path or reduce allocated peaks. All 76 local tests passed,
including real GPU and Windows cleanup tests. See docs/tasks/2026-11-29-weight-quantization.md
and its raw evidence/manifests. Recommend only INT8 dequantization placement
(materialized versus on-the-fly) as the next variable; not implemented yet.
Broader profiling/graphs/shape sweeps remain deferred; no model/Jetson speed claim.
