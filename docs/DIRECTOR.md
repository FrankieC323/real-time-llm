# Autonomous research director v1

The director is an opt-in bounded local campaign. It generates experiment data
with Ollama, requests a skeptical review in a separate fresh conversation, queues
approved registered experiments through the existing worker, evaluates recorded
measurements, and feeds that evidence to the next planner call. The same model
weights may serve both conversations; this is role separation, not independent
scientific replication. Nothing is installed into Task Scheduler by this command.

## Run locally

From the repository root, using your installed Python environment:

```powershell
$env:OLLAMA_MODEL = 'qwen2.5:7b' # select an already downloaded local model
python -m research_lab director --campaign matmul-v2 --max-hypotheses 3 --runtime-seconds 900
```

Run the same command to resume after interruption. The database, campaign ID and
limits must match. Limits and baseline definitions cannot be changed in place;
use a new campaign ID for new limits. Stopped campaigns stay stopped. The wall
deadline includes time spent offline or paused. No paid backend is dispatched,
even if RESEARCH_LLM_BACKEND is set to openai. The endpoint is fixed at
127.0.0.1:11434; keep OLLAMA_HOST loopback-only.

`--db` and `--artifacts` are global options placed before `director`:

```powershell
python -m research_lab --db .research-lab/campaign.sqlite3 --artifacts .research-lab/evidence director --campaign trial
```

## State and recovery

SQLite stores campaigns, immutable baseline definitions, hypotheses, queue links,
reviews, evaluations and an append-only transition log. Enqueue, budget reservation
and the state link share one SQLite write transaction. The existing worker handles
lease fencing, heartbeat, bounded retries and process timeouts. An interrupted
director consumes already committed results instead of repeating measurements.
Expired in-flight experiments can be recovered within their existing attempt cap.
A planner/reviewer interrupted after its single attempt becomes a recorded failure.

States are proposed → reviewed → queued → running → completed/failed/inconclusive.
Reviewer rejection is recorded separately. A completed measurement can falsify a
hypothesis; completed never means that the scientific claim succeeded. Planner
errors and duplicate rejections consume hypothesis cycles and no-progress budget.
History, measured verdicts, novelty and proposed priority guide subsequent choices.
The v2 registry provides nine identities: three methods across three matrix sizes.
Rewording, priority changes, seeds and repeated campaigns do not bypass the global
identity check. A genuinely different implementation requires a new registry ID.

## Registry and evidence

V2 permits CPU float32 dense matmul at 128, 512 or 1024, with NumPy matmul,
einsum(optimize=True), or an explicitly preplanned einsum path. Comparisons use
the immutable numpy-matmul-f32-v2 baseline with identical inputs, seed and precision.
There are three batches, each with three warmups per method and the requested
repeat count. Starting order is seeded per batch and alternates within each batch.
Correctness uses a float64 reference. Timing measures **API-call latency**, including
output allocation, dispatch and per-call path selection for optimize=True.
Preplanned-path creation is measured separately; path validation/dispatch still
remain in its API-call latency. Neither candidate measures pure GEMM kernel time.

V1 definitions, raw evidence and measured samples are preserved unchanged. The
v1 timing label was misleading: its optimize=True measurements include planning.
Interpret its verdicts only within those measured API calls, never as general
algorithmic conclusions. V1 campaigns cannot resume under v2; use a new campaign
ID. Old evidence is not silently reclassified or pooled with replicated v2 trials.
The planner must supply an explicit error tolerance (1e-8 through 1e-4), speedup
target, falsification criterion, uncertainty, source, priority and resource request.
Exact schema: `EXAMPLE` in `src/research_lab/experiments.py`. Unsupported commands,
extra keys, implementations, dependencies, sizes or missing criteria are rejected.

Reports retain raw timing samples and relative errors. Evaluation reports the
median speedup and a conservative range using observed timing extrema. This is
not a confidence interval. Overlap with the target, missing provenance, invalid
samples or a failed baseline correctness check produce inconclusive results.
Candidate error beyond tolerance or an observed range wholly below target falsifies
the claim. A supported result needs further replication before generalization.

Evidence includes commit SHA, dirty-tree status, source digest, CPU identity,
Python/NumPy/BLAS versions, precision, distribution, warmups, repeats and seed.
Unknown driver/runtime, clocks, power mode, peak memory, energy and model accuracy
are null. These measurements do not validate the historical six-hour workload,
the 8000×8000 target, CUDA, Jetson, transfers or end-to-end Qwen inference.

## Budgets and controls

- At most one proposal per cycle, and 1–20 cycles per campaign (default 3).
- One active director per database; registered CPU measurements serialize across
  cooperating processes. Do not launch an unrelated generic worker on this DB
  during a director campaign: its manually queued jobs have separate policies.
- Planner/reviewer: one attempt, 120-second outer subprocess timeout, 110-second
  HTTP timeout. Experiment: two attempts, each 5–120 seconds. Worst-case attempt
  seconds are reserved durably before queueing; reservation is never refunded.
- Default 900-second wall deadline and reservation cap; maximum configurable 3600.
- Numerical children receive one BLAS/OpenMP thread and a small environment
  allowlist without API credentials or cloud-backend configuration.
- Conservative numerical workspace estimate (64 MiB plus 96 bytes per matrix
  element) must fit the campaign allocation budget, default 256 MiB. This is not
  an OS-enforced RSS cap. NumPy runtime/library memory and Ollama server/model
  memory are outside that estimate. No thermal/energy cap or telemetry is claimed.
- Ollama uses bounded context/output and keep_alive=0. Its requests share the GPU
  lock with cooperating CUDA benchmarks. Unrelated GPU processes and independent
  Ollama clients are outside this lock; v1 schedules CPU experiments only.
- Default stop conditions: 3 consecutive results without support, 60 seconds idle,
  exhausted cycles/runtime, missing local Ollama or invalid proposals exhausting
  those limits. `--steps` bounds one invocation (default 30).

Create `director.pause` beside the SQLite database to pause between tasks; remove
it to resume. `director.stop` permanently stops the campaign on the next step.
These are between-task controls, not immediate process cancellation. Ctrl+C stops
the invocation; leases and timeouts bound recovery. No unrestricted code, shell
commands, Git edits or paid API calls are generated by the director.

Artifacts are database-backed: `tasks/task-N.md`, per-attempt `attempts/task-N-TOKEN.json`, `hypotheses/ID.md`,
`director/CAMPAIGN.md`, and a previous-UTC-day `daily/YYYY-MM-DD.md`. They can be
regenerated after restart. They are local files, not automatic ChatGPT messages.
