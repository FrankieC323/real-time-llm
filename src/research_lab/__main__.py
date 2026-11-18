"""CLI for local research benchmark, persistent jobs, and reports."""
import argparse
from datetime import date, datetime, timezone
import json
from pathlib import Path
import time
from .store import Store
from .benchmark import benchmark
from .reports import task_report, daily_report, write

def process(store, artifacts):
    task = store.claim()
    if task is None:
        return False
    try:
        if task["kind"] == "benchmark":
            result = benchmark(**task["payload"])
        else:
            from .agents import research_proposal
            result = research_proposal(task["payload"]["question"])
        store.finish(task["id"], result=result)
    except Exception as e:
        store.finish(task["id"], error=f"{type(e).__name__}: {e}")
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
    e = cmd.add_parser("enqueue")
    e.add_argument("--kind", choices=["benchmark", "research"], required=True)
    e.add_argument("--payload", default='{"size":128,"repeat":3}')
    e.add_argument("--prompt")
    w = cmd.add_parser("worker")
    w.add_argument("--max-tasks", type=int, default=1)
    w.add_argument("--forever", action="store_true")
    w.add_argument("--poll-seconds", type=float, default=30)
    r = cmd.add_parser("report")
    r.add_argument("--date", help="UTC date YYYY-MM-DD")
    args = parser.parse_args()
    if args.cmd == "benchmark":
        print(json.dumps(benchmark(args.size, args.repeat, args.device, allow_large=args.allow_large), indent=2))
        return
    store = Store(args.db)
    artifacts = Path(args.artifacts)
    if args.cmd == "enqueue":
        if args.kind == "research":
            if not args.prompt:
                parser.error("--prompt required for research")
            payload = {"question": args.prompt}
        else:
            payload = json.loads(args.payload)
            if not isinstance(payload, dict) or set(payload) - {"size", "repeat", "seed", "device", "allow_large"}:
                parser.error("Invalid benchmark payload")
        print("Queued task", store.enqueue(args.kind, payload))
    elif args.cmd == "worker":
        if args.max_tasks < 1 or args.poll_seconds < 1:
            parser.error("max-tasks and poll-seconds must be >=1")
        count = 0
        try:
            while True:
                if process(store, artifacts):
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
        write(path, daily_report(store.all(), day))
        print(path)

if __name__ == "__main__":
    main()
