"""Only database-backed measurements appear in reports."""
from datetime import date
import json
from pathlib import Path

def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(value, encoding="utf-8")

def task_report(job):
    return "\n".join([
        f"# Task {job['id']}: {job['kind']}", "",
        f"Status: {job['state']}", f"Completed UTC: {job.get('finished_at') or 'N/A'}", "",
        "## Inputs", "```json", json.dumps(job["payload"], indent=2), "```", "",
        "## Measured results or proposal (see status)", "```json",
        json.dumps(job.get("result"), indent=2), "```", "",
        f"Error: {job.get('error') or 'none'}", "",
        "A research proposal is not verified evidence; null metrics mean unmeasured."
    ])

def daily_report(jobs, day: date):
    finished = [job for job in jobs if (job.get("finished_at") or "")[:10] == day.isoformat()]
    lines = [f"# Real Time LLM report: {day.isoformat()} UTC", "", "## Verified task activity", ""]
    if not finished:
        lines.append("No finished jobs recorded today; this does not prove that no work occurred outside this database.")
    for job in sorted(finished, key=lambda x: x["id"]):
        lines.append(f"- Task {job['id']}: {job['kind']} — {job['state']}")
        result = job.get("result") or {}
        if job["kind"] == "benchmark" and job["state"] == "completed":
            lines.append(f"  - CPU/GPU matmul n={result['size']} median={result['median_seconds']:.6g} s relative error={result['relative_frobenius_error_vs_float64']:.3g}")
            lines.append("  - Energy, memory, LLM accuracy: not measured")
        if job["kind"] == "research":
            lines.append("  - Proposal only; hypothesis untested")
        if job.get("error"):
            lines.append(f"  - Failure: {job['error']}")
    lines.extend(["", "## Active and queued tasks", ""])
    active = [j for j in jobs if j["state"] in ("queued", "running")]
    lines.extend(f"- Task {j['id']}: {j['kind']} ({j['state']})" for j in active)
    if not active:
        lines.append("None recorded.")
    lines.extend(["", "## Limitations", "", "This version does not ingest GitHub history, hardware telemetry or model accuracy."])
    return "\n".join(lines)
