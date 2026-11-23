# Real Time LLM Research Lab

Reproducible research infrastructure for numerical computation, embedded LLM experiments, and eventual NVIDIA Jetson validation.

## Local Windows setup

Follow [docs/WINDOWS_LOCAL_SETUP.md](docs/WINDOWS_LOCAL_SETUP.md) to install a local Ollama model, run a bounded research proposal, process benchmark jobs, schedule worker startup and generate daily reports. **Local Ollama is the default; the code makes no paid API calls unless the OpenAI backend is explicitly selected.**

The feature branch currently implements a task queue, CPU/optional CUDA matmul microbenchmarks, unverified hypothesis proposal and critique, task reports, and local Windows scheduling scripts. It does **not** autonomously modify source code, self-generate tasks, or execute benchmarks on the Jetson. Tests in GitHub Actions cover the Python harness; Windows scheduling and GPU measurements require real hardware verification.

See [docs/ROADMAP.md](docs/ROADMAP.md) for the missing pieces needed before genuine 24/7 autonomous research.
