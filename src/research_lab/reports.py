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
        f"Attempts used: {job.get('attempt_count', 0)}; raw attempt logs: ../attempts/ (task-{job['id']}-TOKEN.json)", "",
        "## Inputs", "```json", json.dumps(job["payload"], indent=2), "```", "",
        "## Measured results or proposal (see status)", "```json",
        json.dumps(job.get("result"), indent=2), "```", "",
        f"Error: {job.get('error') or 'none'}", "",
        "A research proposal is not verified evidence; null metrics mean unmeasured."
    ])

def daily_report(jobs, day: date, hypotheses=()):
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
        if job["kind"] in ("director_plan", "director_review"):
            lines.append("  - Local model planning/review only; not measured evidence")
        if job["kind"] == "experiment":
            lines.append(f"  - Registered paired experiment; raw evidence: ../tasks/task-{job['id']}.md")
        if job["kind"] in ("numerical_baseline", "qwen_fixture"):
            lines.append(f"  - Workload status: {result.get('status', 'unmeasured')}; raw evidence: ../tasks/task-{job['id']}.md")
            medians = result.get("phase_medians_seconds")
            if medians:
                lines.append("  - Measured phase medians (seconds): " + json.dumps(medians, sort_keys=True))
            lines.append("  - Historical six-hour figure: unverified context, excluded from comparisons")
        if job["kind"] == "cuda_kernel_experiment":
            lines.append(f"  - Native CUDA status: {result.get('status','unmeasured')}; raw evidence: ../tasks/task-{job['id']}.md")
            for case in result.get("cases",[]):
                lines.append(f"  - {case['name']}: median={case['median_seconds']:.9g}s p95={case['p95_seconds']:.9g}s; quality={case['quality_valid']}; same-dtype cuBLAS ratio={case['speed_ratio_vs_same_dtype_cublas']}")
        if job["kind"] == "weight_quantization":
            lines.append(f"  - Fixed weight-only GEMV: {result.get('status','unmeasured')}; evidence: ../tasks/task-{job['id']}.md")
            for name,case in result.get('cases',{}).items():
                lines.append(f"  - {name}: dequant+cuBLAS median={case['median_seconds']:.9g}s p95={case['p95_seconds']:.9g}s; implementation={case['implementation_passed']}; scientific quality={case['quality_passed']}; persistent bytes incl metadata={case['storage']['persistent_disk_bytes']}")
        if job.get("error"):
            lines.append(f"  - Failure: {job['error']}")
    lines.extend(["", "## Active and queued tasks", ""])
    active = [j for j in jobs if j["state"] in ("queued", "running")]
    lines.extend(f"- Task {j['id']}: {j['kind']} ({j['state']})" for j in active)
    if not active:
        lines.append("None recorded.")
    lines.extend(["", "## Evaluated hypotheses", ""])
    for hypothesis in hypotheses:
        if hypothesis["updated_at"][:10] == day.isoformat():
            lines.append(f"- {hypothesis['id']}: {hypothesis['state']}; evaluation: {hypothesis.get('evaluation') or 'unmeasured'}")
    lines.extend(["", "## Limitations", "", "This version does not ingest GitHub history, hardware telemetry or model accuracy."])
    return "\n".join(lines)


def director_report(campaign, hypotheses, events):
    lines = [f"# Research director: {campaign['id']}", "",
             f"State: {campaign['state']}; reason: {campaign.get('reason') or 'none'}",
             f"Worst-case reserved task seconds: {campaign['reserved_seconds']}",
             "", "## Persisted campaign", "```json", json.dumps(campaign, indent=2), "```"]
    for hypothesis in hypotheses:
        lines.extend(["", f"## Hypothesis {hypothesis['id']}", "```json",
                      json.dumps(hypothesis, indent=2), "```"])
        for key in ("review_job_id", "experiment_job_id"):
            if hypothesis.get(key):
                number = hypothesis[key]
                lines.append(f"- [{key}: {number}](../tasks/task-{number}.md)")
    lines.extend(["", "## Recorded transitions", "```json", json.dumps(events, indent=2), "```", "",
                  "Proposals and approvals are not results. Supported means this measured protocol only.",
                  "Memory allocation budget is an estimate, not measured peak RSS. Energy, clocks, power mode",
                  "and LLM accuracy are unknown. This is a CPU API-call experiment, not pure GEMM kernel time or end-to-end Qwen."])
    return "\n".join(lines)
