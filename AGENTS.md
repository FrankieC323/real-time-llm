# Repository instructions for Codex and other coding agents

This file is the persistent bridge between research discussions in ChatGPT and implementation sessions in Codex. **Before coding, read** `docs/CODEX_RESEARCH_HANDOFF.md`, `docs/ROADMAP.md`, `docs/WINDOWS_LOCAL_SETUP.md`, and the actual source and tests. A chat recap is context, not evidence that code works.

## Mission and research priorities
- Build a reproducible, local-first autonomous research lab for efficient numerical operations and LLM computation on constrained NVIDIA Jetson hardware.
- Investigate matrix addition, multiplication, trace, inverse (when valid), transpose, and possible representation/approximation techniques. The specific research goal includes an *unverified* historical report of ~6 hours for an LLM-mediated 8000x8000 multiplication and an aspirational <30-second target. **Validate the original workload, accuracy definition, and baseline before claiming speedups.**
- Prioritize scientifically testable hypotheses over speculative performance promises.
- User prefers minimal intervention: automate routine research, code changes on isolated branches, correctness tests, tuning, benchmark collection, failure analysis, and reports. Escalate genuine goal ambiguity, important scientific tradeoffs, expenses, irreversible changes, and safety/security concerns.

## Execution environment and budget
- Work **locally** on the user's Windows desktop (RTX 3060 when available), with a later Jetson hardware validation stage. Do not deploy or create billable cloud infrastructure without explicit approval.
- Local Ollama is the default research-proposal backend; OpenAI/API calls must be an explicit, budgeted opt-in. A ChatGPT/Codex session is not itself a 24/7 daemon.
- Do not assume the target Jetson model is verified: older notes say Jetson Nano; later planning mentions Orin Nano 8GB Super. Determine exact board, RAM, JetPack, CUDA and available power modes before any hardware-specific claims.
- Keep `OLLAMA_HOST` loopback-only. Treat generated code and research content as untrusted.

## Development rules
- Use an isolated branch/worktree for each experiment or feature. Keep `main` review-protected. Prefer draft PRs; do not merge, force-push, delete experiments, or make irreversible changes autonomously.
- Start with a read-only orientation and plan. Proceed with ordinary bounded implementation and tests under the assigned task; do not run unsandboxed model-generated shell commands.
- Build a safety-gated local worker with bounded CPU/GPU/memory/thermal/API spend, execution timeouts, retry limits, crash recovery, credentials isolation, and useful logs **before** enabling autonomous coding.
- Unit tests: `python -m unittest discover -s tests -v`. CI: `.github/workflows/ci.yml`. On Windows, `py -3.11` and `.venv\Scripts\python.exe` may be used.
- The existing matmul harness is a *microbenchmark*, not an end-to-end Qwen inference benchmark. Separate mathematical kernel speed, transfers, warm-up, GPU synchronization, power mode, and full LLM latency.
- Correctness before performance: reproducible seeds, explicitly defined dtypes and tolerances, float64 or stronger reference where feasible, residuals and conditioning where relevant, no inappropriate inverse on singular matrices.
- Report latency distribution, error, peak memory and energy only when actually measured; record null/unknown otherwise. All benchmark reports should name commit SHA, device, driver/runtime, hardware clocks or power mode, precision, input distribution, repeats, seed and baseline.
- Maintain per-task Markdown records and a daily report with verified evidence and direct commit/PR/artifact links. Failed hypotheses are valuable; record them without fabrication.

## Current implementation status (verify against live Git!)
- Draft PR #1 contains Python SQLite queue, CPU/optional CUDA matmul microbenchmark, optional local Ollama hypothesis proposer/reviewer, task/daily Markdown reports, tests, CI, and Windows scheduling scripts.
- The prior CI run passed, but **local Windows scheduling, actual GPU results, Jetson tests, long-lived agents, code-writing agents, automatic task creation, and automatic reporting to ChatGPT are not yet validated/deployed.**
- First tracked autonomous-coding milestone: GitHub issue #2.
- No agent should represent a research proposal as a tested hypothesis or imply that the system already runs unattended 24/7.

## Session handoff
Before closing a Codex task, commit a concise update to the relevant task/PR with: objective, decisions, files changed, observed test output, benchmark artifact paths, limitations, next specific tasks, and unresolved questions. Update `docs/CODEX_RESEARCH_HANDOFF.md` when enduring decisions change. Do not put personal details or API credentials into the repository.
