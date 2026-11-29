# Windows local execution (no hosted GPU, local LLM by default)

This is a **local queue worker and experiment-reporting foundation**, with an opt-in
[bounded research director](DIRECTOR.md). The director generates and reviews
structured experiment proposals, dispatches registered CPU measurements and
evaluates recorded results. It does not execute model-generated code or commit
changes. The director always uses local Ollama, regardless of the legacy research
job's optional `RESEARCH_LLM_BACKEND=openai` setting. It is not deployed unattended.

## Prerequisites

- Windows desktop and Git; Python 3.11 recommended.
- Ollama for Windows from https://ollama.com/download/windows; it normally starts a local server on `127.0.0.1:11434`.
- NVIDIA driver for the desktop GPU; optional for GPU microbenchmarks: CUDA-enabled PyTorch appropriate to the hardware (see https://pytorch.org/get-started/locally/).
- Keep the computer on, plugged in, and **not sleeping** during runs. At-logon tasks will not run when the Windows account is signed out.

## Set up

Open PowerShell:

```powershell
git clone https://github.com/FrankieC323/real-time-llm.git
cd real-time-llm
git switch feature/research-harness-v1
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e .
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
ollama pull qwen2.5-coder:7b
```

The ~4.7 GB quantized 7B model is the starting point, **not** the scientific Qwen 3B model being benchmarked. Using a local coding model for orchestration is separate from validating the target LLM workload. A smaller `qwen2.5-coder:3b` can be selected through `OLLAMA_MODEL` if memory is constrained. Do not benchmark the GPU while a local model remains resident in VRAM; this client uses `keep_alive: 0` to unload after each call.

Try a **bounded** research hypothesis job (proposal and critique only):

```powershell
$env:RESEARCH_LLM_BACKEND = 'ollama'
$env:OLLAMA_MODEL = 'qwen2.5-coder:7b'
.\.venv\Scripts\python.exe -m research_lab enqueue --kind research --prompt 'Propose a falsifiable matrix tiling speedup experiment on Jetson.'
.\scripts\start-local-worker.ps1 -RunOnce
```

Try a local CPU baseline:

```powershell
.\.venv\Scripts\python.exe -m research_lab enqueue --kind benchmark
.\scripts\start-local-worker.ps1 -RunOnce
.\scripts\write-daily-report.ps1
```

Task reports are saved in `.research-lab/artifacts/tasks/`. Daily UTC reports are saved in `.research-lab/artifacts/daily/`. Both are untracked local files by default. A report contains **only recorded database entries** and is not yet emailed or posted automatically to GitHub or ChatGPT.

If PowerShell blocks running checked-out scripts, after inspecting them run `Set-ExecutionPolicy -Scope Process Bypass` in that one terminal session. It does not change your machine-wide policy.

## Automatic startup and reporting (opt in)

After inspecting the scripts and verifying a bounded task works:

```powershell
.\scripts\install-windows-schedules.ps1 -DailyReportTime '08:00'
Start-ScheduledTask -TaskName RealTimeLLM-Worker
```

This registers two tasks *under your Windows user account*: `RealTimeLLM-Worker` (at sign-in and optionally start now) and `RealTimeLLM-DailyReport` (8 AM local, reports for the previous **UTC** date). They require an active signed-in Windows session and awake computer. Windows may request permission to register scheduled tasks. Check progress in **Task Scheduler** or `.research-lab/artifacts/`. To stop: `Stop-ScheduledTask -TaskName RealTimeLLM-Worker`. To disable/remove, use Task Scheduler or `Unregister-ScheduledTask -TaskName <name> -Confirm:$false` for each task.

Keep `OLLAMA_HOST` bound to loopback, not a publicly exposed interface. Never put your API keys in the repository or task arguments. Windows Task Scheduler is not a sandbox; **do not enable arbitrary model-generated shell commands** until an isolated, resource-limited execution design is installed and audited.

## Current limits

- One queue worker (`--concurrency 1`); jobs can be enqueued manually or by the opt-in director.
- Tasks run in a bounded subprocess; default timeout is 300 seconds (CLI: `--timeout-seconds`).
- Crashed tasks are recovered by lease; retries are bounded with `--max-attempts`.
- CUDA benchmarks require `RESEARCH_GPU_EXCLUSIVE=1` and must not run while Ollama inference or another GPU workload is active.
- `--concurrency 1` is per process. Cross-process CUDA work is additionally serialized by `.research-lab/gpu.lock`; the lock does not detect Ollama or unrelated GPU processes, so stop them before GPU runs.
- Lease tokens fence stale workers after leases expire. Heartbeats renew active leases while tasks execute.
- Windows task cleanup uses `taskkill /T /F`, verifies exit, and falls back to direct process termination if cleanup fails or stalls.
- A research job generates an **unverified proposal**, not implemented/tested code.
- No API cost for local Ollama inference, but it consumes electricity and GPU memory.
- No automatic coding, GitHub PR creation, machine-wake control, or Jetson telemetry.
- Queue rows marked `running` after crashes recover by lease within their attempt cap.
- Jetson hardware benchmarks and LLM-level accuracy are not measured by the current microbenchmark.
