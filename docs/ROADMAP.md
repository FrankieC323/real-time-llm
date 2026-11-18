# Real Time LLM research automation roadmap

## Implemented in initial harness
- SQLite task queue with atomic claim and recorded outcome.
- CPU matmul benchmark and optional CUDA path; float64 accuracy reference.
- Job completion reports and UTC daily summaries.
- Optional independent proposal/review research agents.
- Unit tests and CI.

## Not yet implemented
- A persistent server deployment (local worker can poll existing queue).
- Agent-created experiment jobs, code-writing or autonomous merging.
- Isolated Git worktrees, sandboxed coding agents, API spend quotas, task timeouts.
- Lease-based crash recovery, retry policy and job deduplication.
- GitHub event ingestion and automatic per-task notifications.
- Jetson 8GB hardware instrumentation: memory, temperature, power and energy.
- True end-to-end Qwen accuracy and latency evaluation.
- Research memory graph and automatic evidence-based next hypothesis selection.

## Protocol
Agents may research, test, review and draft proposed changes, but protected main
must not be modified without validated tests and policy gates. Do not equate a
microbenchmark with end-to-end LLM performance. Never claim unmeasured metrics.
Use an isolated worker without privileged host access before enabling coding agents.

## Run
```bash
pip install -e .
python -m unittest discover -s tests -v
python -m research_lab benchmark --size 128 --repeat 3
python -m research_lab enqueue --kind benchmark --payload '{"size":128,"repeat":3}'
python -m research_lab worker --max-tasks 1
python -m research_lab report
```
To enable optional research proposal agents: `pip install -e '.[agents]'`,
provide `OPENAI_API_KEY` through a secret manager, then queue
`python -m research_lab enqueue --kind research --prompt 'Hypothesis question'`.
Do not commit credentials. API charges are separate from ChatGPT.
