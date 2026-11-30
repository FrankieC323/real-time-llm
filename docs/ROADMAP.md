# Real Time LLM research automation roadmap

## Implemented in current feature branch
- SQLite task queue with atomic claim and recorded outcome.
- Crash-recovery leases, bounded retries and deduplication in the SQLite queue.
- Per-task subprocess execution timeout and single-concurrency worker policy.
- Explicit GPU benchmark exclusion gate.
- Lease tokens prevent stale workers from finishing or retrying reclaimed jobs.
- Partial unique active-dedupe index plus atomic SQLite claim migration removes concurrent duplicate races.
- Cross-process file lock serializes CUDA benchmarks; still verify Ollama/GPU activity externally.
- Task subprocesses use process groups and Windows taskkill `/T /F` for descendant cleanup.
- CPU matmul benchmark and optional CUDA path; float64 accuracy reference.
- Task reports and UTC daily summaries.
- Local Ollama hypothesis/review backend as default, with no paid API fallback.
- Optional opt-in OpenAI Agents SDK alternative.
- Windows PowerShell worker restart script and scheduled logon/daily task setup.
- Unit tests and GitHub CI.
- Measured desktop CPU/cuBLAS baselines and trusted native CUDA matrix kernels;
  see `docs/WORKLOAD_BASELINES.md`, `docs/CUDA_KERNELS.md` and evidence/task records.
- FP32/FP16 custom kernels and BF16/TF32-allowed library policies with explicit
  error gates; no historical, Jetson or inference speedup denominator.
- Opt-in local research director: persistent hypotheses, independent review calls,
  registered paired CPU experiments, evidence evaluation, budgets and restart recovery.
  See [DIRECTOR.md](DIRECTOR.md). No unrestricted code execution.

## Not yet implemented
- Actual deployment on the user's Windows desktop and Jetson.
- Code-writing agents or autonomous merging.
- Sandboxed coding agents, OS-enforced memory/thermal limits and paid API spend quotas.
- GitHub event ingestion, automatic per-task notifications, and remote synchronization of local report artifacts.
- Jetson 8GB hardware instrumentation: memory, temperature, power and energy.
- True end-to-end Qwen accuracy and latency evaluation.
- Research memory graph, broader experiment registry and statistically powered replication.
- Windows Task Scheduler scripts have not yet been exercised on a Windows system.

## Protocol
Agents may research, test, review and draft proposed changes, but protected main
must not be modified without validated tests and policy gates. Do not equate a
microbenchmark with end-to-end LLM performance. Never claim unmeasured metrics.
Use an isolated worker without privileged host access before enabling coding agents.
A proposal is not experimental evidence.

## Windows
See [WINDOWS_LOCAL_SETUP.md](WINDOWS_LOCAL_SETUP.md).

## Generic CLI
```bash
pip install -e .
python -m unittest discover -s tests -v
python -m research_lab benchmark --size 128 --repeat 3
python -m research_lab enqueue --kind benchmark
python -m research_lab worker --max-tasks 1
python -m research_lab report
```

Research jobs default to locally running Ollama. To opt in to a paid API,
explicitly choose `RESEARCH_LLM_BACKEND=openai`, install `.[agents]`,
and securely provide `OPENAI_API_KEY`. Never commit credentials.

## Current research priority: Issue #10

Controlled FP16/INT8/INT4 weight-only fixed GEMV experiment completed on the local
RTX 3060 Laptop; see [task evidence](tasks/2026-11-29-weight-quantization.md).
Issue #9 is deferred. INT8 passes fixed quality gates; INT4 fails quality despite
correct packing/dequantization. Both materialize-FP16 quantized paths are slower
than FP16 and require a dense workspace. Next proposed single variable is INT8
dequantization placement; no next experiment or broad tuning implemented.
