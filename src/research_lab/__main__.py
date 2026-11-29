"""CLI for local research benchmark, persistent jobs, and reports."""
import argparse
from contextlib import closing
from datetime import date, datetime, timezone
import json
from pathlib import Path
import os
import subprocess
import sys
import time
import threading
import uuid
from .store import Store
from .benchmark import benchmark
from .reports import task_report, daily_report, write


def execute_task(task):
    if task["kind"] in ("director_plan", "director_review", "experiment"):
        from .experiments import execute_registered
        return execute_registered(task["kind"], task["payload"])
    if task["kind"] == "benchmark":
        payload = dict(task["payload"])
        if payload.get("device") == "cuda":
            if os.environ.get("RESEARCH_GPU_EXCLUSIVE") != "1":
                raise RuntimeError(
                    "CUDA benchmark blocked: set RESEARCH_GPU_EXCLUSIVE=1 only when "
                    "local-model inference and competing GPU work are stopped"
                )
        return benchmark(**payload)
    if task["kind"] == "research":
        from .agents import research_proposal
        return research_proposal(task["payload"]["question"])
    raise ValueError("Unsupported task type")


def terminate_process_tree(process):
    if process.poll() is not None:
        return
    if os.name == "nt":
        try:
            result = subprocess.run(
                ["taskkill", "/PID", str(process.pid), "/T", "/F"],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=10,
                check=True,
            )
            if result.returncode == 0:
                try:
                    process.wait(timeout=5)
                    return
                except subprocess.TimeoutExpired:
                    pass
        except (OSError, subprocess.TimeoutExpired, subprocess.CalledProcessError):
            pass
    else:
        try:
            os.killpg(process.pid, 9)
            return
        except (ProcessLookupError, PermissionError, OSError):
            pass
    process.kill()


def execute_bounded(task, timeout_seconds):
    payload = json.dumps(task)
    popen_kwargs = {
        "stdin": subprocess.PIPE,
        "stdout": subprocess.PIPE,
        "stderr": subprocess.PIPE,
        "text": True,
        "cwd": str(Path.cwd()),
    }
    if task["kind"] in ("director_plan", "director_review", "experiment"):
        # Child imports NumPy only after these limits are installed. No API credentials
        # or paid-backend selection are inherited by director tasks.
        permitted = {"SYSTEMROOT", "WINDIR", "PATH", "TEMP", "TMP", "USERPROFILE",
                     "LOCALAPPDATA", "APPDATA", "PYTHONPATH", "VIRTUAL_ENV", "OLLAMA_MODEL",
                     "PROCESSOR_IDENTIFIER", "PROCESSOR_ARCHITECTURE", "COMPUTERNAME",
                     "HOMEDRIVE", "HOMEPATH", "PROGRAMFILES", "PROGRAMFILES(X86)"}
        env = {k: v for k, v in os.environ.items() if k.upper() in permitted}
        env.update({"OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1",
                    "MKL_NUM_THREADS": "1", "BLIS_NUM_THREADS": "1",
                    "VECLIB_MAXIMUM_THREADS": "1", "NUMEXPR_NUM_THREADS": "1",
                    "RESEARCH_LLM_BACKEND": "ollama"})
        try:
            env["RESEARCH_COMMIT_SHA"] = subprocess.check_output(
                ["git", "rev-parse", "HEAD"], text=True, timeout=5).strip()
            env["RESEARCH_TREE_DIRTY"] = "1" if subprocess.check_output(
                ["git", "status", "--porcelain"], text=True, timeout=5).strip() else "0"
        except (OSError, subprocess.SubprocessError):
            pass
        popen_kwargs["env"] = env
    if os.name == "nt":
        popen_kwargs["creationflags"] = getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
    else:
        popen_kwargs["start_new_session"] = True
    process = subprocess.Popen(
        [sys.executable, "-m", "research_lab", "_execute_task"],
        **popen_kwargs,
    )
    try:
        stdout, stderr = process.communicate(payload, timeout=timeout_seconds)
    except subprocess.TimeoutExpired:
        terminate_process_tree(process)
        try:
            stdout, stderr = process.communicate(timeout=5)
        except subprocess.TimeoutExpired:
            process.kill()
            stdout, stderr = process.communicate()
        raise TimeoutError(f"Task exceeded {timeout_seconds}-second execution timeout")
    if process.returncode != 0:
        message = stderr.strip() or stdout.strip() or f"Task subprocess exited {process.returncode}"
        raise RuntimeError(message)
    envelope = json.loads(stdout)
    if envelope["state"] == "error":
        raise RuntimeError(envelope["error"])
    return envelope["result"]

def process(store, artifacts, worker_id=None, lease_seconds=300, task_ids=None):
    task = store.claim(worker_id=worker_id, lease_seconds=lease_seconds, task_ids=task_ids)
    if task is None:
        return False
    stop_heartbeat = threading.Event()

    def heartbeat():
        interval = max(1, lease_seconds // 3)
        while not stop_heartbeat.wait(interval):
            try:
                store.renew(
                    task["id"],
                    task["lease_owner"],
                    task["lease_token"],
                    lease_seconds=lease_seconds,
                )
            except ValueError:
                return

    heartbeat_thread = threading.Thread(target=heartbeat, daemon=True)
    heartbeat_thread.start()
    result = None
    error = None
    try:
        timeout_seconds = task.get("timeout_seconds") or 300
        result = execute_bounded(task, timeout_seconds)
        store.finish(
            task["id"],
            task["lease_owner"],
            task["lease_token"],
            result=result,
        )
    except Exception as e:
        error = f"{type(e).__name__}: {e}"
        try:
            store.retry(
                task["id"],
                task["lease_owner"],
                task["lease_token"],
                error,
            )
        except ValueError as stale_error:
            error = f"{error}; {stale_error}"
    finally:
        stop_heartbeat.set()
        heartbeat_thread.join(timeout=1)
        write(artifacts / "attempts" / f"task-{task['id']}-{task['lease_token']}.json",
              json.dumps({"task_id": task["id"], "lease_token": task["lease_token"],
                          "worker": task["lease_owner"], "attempt": task["attempt_count"],
                          "recorded_at": datetime.now(timezone.utc).isoformat(),
                          "result": result, "error": error}, indent=2))
    task = next(j for j in store.all() if j["id"] == task["id"])
    write(artifacts / "tasks" / f"task-{task['id']}.md", task_report(task))
    print(f"Task {task['id']}: {task['state']}")
    return True

def main():
    parser = argparse.ArgumentParser(description="Real Time LLM research lab")
    parser.add_argument("--db", default=".research-lab/lab.sqlite3")
    parser.add_argument("--artifacts", default=".research-lab/artifacts")
    cmd = parser.add_subparsers(dest="cmd", required=True)
    b = cmd.add_parser("benchmark")
    b.add_argument("--size", type=int, default=128)
    b.add_argument("--repeat", type=int, default=3)
    b.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    b.add_argument("--allow-large", action="store_true")
    x = cmd.add_parser("_execute_task")
    x.add_argument("ignored", nargs="?")
    e = cmd.add_parser("enqueue")
    e.add_argument("--kind", choices=["benchmark", "research"], required=True)
    e.add_argument("--payload", default='{"size":128,"repeat":3}')
    e.add_argument("--prompt")
    e.add_argument("--max-attempts", type=int, default=1)
    e.add_argument("--timeout-seconds", type=int, default=300)
    e.add_argument("--dedupe-key")
    w = cmd.add_parser("worker")
    w.add_argument("--max-tasks", type=int, default=1)
    w.add_argument("--forever", action="store_true")
    w.add_argument("--poll-seconds", type=float, default=30)
    w.add_argument("--lease-seconds", type=int, default=300)
    w.add_argument("--concurrency", type=int, default=1)
    w.add_argument("--worker-id")
    d = cmd.add_parser("director", help="Bounded local research campaign (CPU registry only)")
    d.add_argument("--campaign", default="matmul-v2")
    d.add_argument("--max-hypotheses", type=int, default=3)
    d.add_argument("--runtime-seconds", type=int, default=900)
    d.add_argument("--max-idle-seconds", type=int, default=60)
    d.add_argument("--no-progress-limit", type=int, default=3)
    d.add_argument("--memory-mb", type=int, default=256)
    d.add_argument("--steps", type=int, default=30)
    d.add_argument("--poll-seconds", type=float, default=2)
    r = cmd.add_parser("report")
    r.add_argument("--date", help="UTC date YYYY-MM-DD")
    args = parser.parse_args()
    if args.cmd == "_execute_task":
        try:
            task = json.loads(sys.stdin.read())
            print(json.dumps({"state": "completed", "result": execute_task(task)}))
        except Exception as exc:
            print(json.dumps({"state": "error", "error": f"{type(exc).__name__}: {exc}"}))
            return
        return
    if args.cmd == "benchmark":
        print(json.dumps(benchmark(args.size, args.repeat, args.device, allow_large=args.allow_large), indent=2))
        return
    store = Store(args.db)
    artifacts = Path(args.artifacts)
    if args.cmd == "director":
        from .director import Director, Limits
        try:
            director = Director(store, artifacts, args.campaign, Limits(
                max_hypotheses=args.max_hypotheses, runtime_seconds=args.runtime_seconds,
                max_idle_seconds=args.max_idle_seconds, no_progress_limit=args.no_progress_limit,
                memory_mb=args.memory_mb))
            director.run(steps=args.steps, poll_seconds=args.poll_seconds)
        except ValueError as exc:
            parser.error(str(exc))
    elif args.cmd == "enqueue":
        if args.kind == "research":
            if not args.prompt:
                parser.error("--prompt required for research")
            payload = {"question": args.prompt}
        else:
            payload = json.loads(args.payload)
            if not isinstance(payload, dict) or set(payload) - {"size", "repeat", "seed", "device", "allow_large"}:
                parser.error("Invalid benchmark payload")
        print("Queued task", store.enqueue(
            args.kind,
            payload,
            max_attempts=args.max_attempts,
            timeout_seconds=args.timeout_seconds,
            dedupe_key=args.dedupe_key,
        ))
    elif args.cmd == "worker":
        if args.max_tasks < 1 or args.poll_seconds < 1:
            parser.error("max-tasks and poll-seconds must be >=1")
        if args.concurrency != 1:
            parser.error("This bounded worker supports concurrency=1 only")
        if not 1 <= args.lease_seconds <= 600:
            parser.error("lease-seconds must be 1-600")
        worker_id = args.worker_id or f"worker-{uuid.uuid4().hex}"
        count = 0
        try:
            while True:
                if process(store, artifacts, worker_id=worker_id, lease_seconds=args.lease_seconds):
                    count += 1
                elif not args.forever:
                    break
                else:
                    time.sleep(args.poll_seconds)
                if not args.forever and count >= args.max_tasks:
                    break
        except KeyboardInterrupt:
            return
    else:
        day = date.fromisoformat(args.date) if args.date else datetime.now(timezone.utc).date()
        path = artifacts / "daily" / f"{day.isoformat()}.md"
        with closing(store.connect()) as conn:
            has_director = conn.execute("SELECT 1 FROM sqlite_master WHERE name='hypotheses'").fetchone()
            hypotheses = [dict(r) for r in conn.execute("SELECT * FROM hypotheses")] if has_director else []
        write(path, daily_report(store.all(), day, hypotheses))
        print(path)

if __name__ == "__main__":
    main()
