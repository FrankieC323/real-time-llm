"""Restartable, evidence-driven director using the existing bounded worker."""
from __future__ import annotations

from contextlib import closing, ExitStack
from dataclasses import asdict, dataclass
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import re
import time

from .experiments import (BASELINE, PROTOCOL, EXAMPLE, canonical, evaluate,
                          fingerprint, review_response, validate_proposal, workspace_mb)
from .reports import daily_report, write
from .resources import exclusive_resource
from .store import utc_now


@dataclass(frozen=True)
class Limits:
    max_hypotheses: int = 3
    runtime_seconds: int = 900
    max_idle_seconds: int = 60
    no_progress_limit: int = 3
    memory_mb: int = 256

    def __post_init__(self):
        for key, low, high in (("max_hypotheses", 1, 20), ("runtime_seconds", 30, 3600),
                               ("max_idle_seconds", 1, 600), ("no_progress_limit", 1, 20),
                               ("memory_mb", 64, 1024)):
            if type(getattr(self, key)) is not int or not low <= getattr(self, key) <= high:
                raise ValueError(f"{key} must be {low}-{high}")


class Director:
    def __init__(self, store, artifacts, campaign="matmul-v2", limits=None):
        if not re.fullmatch(r"[A-Za-z0-9_-]{1,64}", campaign):
            raise ValueError("Invalid campaign ID")
        self.store, self.artifacts, self.campaign = store, Path(artifacts), campaign
        self.control_dir = store.path.resolve().parent
        self.pause_flag = self.control_dir / "director.pause"
        self.stop_flag = self.control_dir / "director.stop"
        limits = limits or Limits()
        with closing(store.connect()) as conn:
            conn.executescript("""
                CREATE TABLE IF NOT EXISTS director_campaigns (
                    id TEXT PRIMARY KEY, config TEXT NOT NULL, state TEXT NOT NULL,
                    created_at TEXT NOT NULL, deadline TEXT NOT NULL, last_progress TEXT NOT NULL,
                    cycles INTEGER NOT NULL DEFAULT 0, reserved_seconds INTEGER NOT NULL DEFAULT 0,
                    no_progress INTEGER NOT NULL DEFAULT 0, plan_job_id INTEGER, reason TEXT
                );
                CREATE TABLE IF NOT EXISTS hypotheses (
                    id TEXT PRIMARY KEY, campaign TEXT NOT NULL, proposal TEXT NOT NULL,
                    state TEXT NOT NULL, priority INTEGER NOT NULL, created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL, review_job_id INTEGER, experiment_job_id INTEGER,
                    review TEXT, evaluation TEXT, error TEXT
                );
                CREATE TABLE IF NOT EXISTS director_events (
                    id INTEGER PRIMARY KEY, campaign TEXT NOT NULL, hypothesis_id TEXT,
                    at TEXT NOT NULL, state TEXT NOT NULL, detail TEXT
                );
                CREATE TABLE IF NOT EXISTS experiment_baselines (
                    id TEXT PRIMARY KEY, definition TEXT NOT NULL
                );
            """)
            conn.execute("BEGIN IMMEDIATE")
            definition = canonical(PROTOCOL)
            conn.execute("INSERT OR IGNORE INTO experiment_baselines VALUES (?,?)", (BASELINE, definition))
            if conn.execute("SELECT definition FROM experiment_baselines WHERE id=?", (BASELINE,)).fetchone()[0] != definition:
                raise ValueError("Baseline definition changed; register a new version instead")
            now = datetime.now(timezone.utc)
            conn.execute("""INSERT OR IGNORE INTO director_campaigns
                (id,config,state,created_at,deadline,last_progress) VALUES (?,?,'active',?,?,?)""",
                         (campaign, canonical({**asdict(limits), "baseline_id": BASELINE}), now.isoformat(),
                          (now + timedelta(seconds=limits.runtime_seconds)).isoformat(), now.isoformat()))
            saved = json.loads(conn.execute("SELECT config FROM director_campaigns WHERE id=?", (campaign,)).fetchone()[0])
            if saved != {**asdict(limits), "baseline_id": BASELINE}:
                raise ValueError("Campaign budgets/protocol are immutable; use matching limits and protocol or a new campaign ID")
            conn.commit()
        self.limits = limits

    def campaign_row(self):
        with closing(self.store.connect()) as conn:
            return dict(conn.execute("SELECT * FROM director_campaigns WHERE id=?", (self.campaign,)).fetchone())

    def hypotheses(self):
        with closing(self.store.connect()) as conn:
            rows = conn.execute("SELECT * FROM hypotheses WHERE campaign=? ORDER BY priority DESC,created_at,id",
                                (self.campaign,)).fetchall()
            return [dict(r) for r in rows]

    def _event(self, conn, state, detail=None, hypothesis_id=None):
        conn.execute("INSERT INTO director_events(campaign,hypothesis_id,at,state,detail) VALUES (?,?,?,?,?)",
                     (self.campaign, hypothesis_id, utc_now(), state, canonical(detail)))

    def _stop(self, reason):
        with closing(self.store.connect()) as conn:
            conn.execute("UPDATE director_campaigns SET state='stopped',reason=? WHERE id=?", (reason, self.campaign))
            self._event(conn, "stopped", reason)
            conn.commit()
        return "stopped"

    def _queue(self, kind, payload, hypothesis=None):
        """Reserve worst-case attempt time, enqueue and link state in ONE transaction."""
        attempts = 2 if kind == "experiment" else 1
        timeout = payload["proposal"]["timeout_seconds"] if kind == "experiment" else 120
        with closing(self.store.connect()) as conn:
            conn.execute("BEGIN IMMEDIATE")
            row = dict(conn.execute("SELECT * FROM director_campaigns WHERE id=?", (self.campaign,)).fetchone())
            remaining = (datetime.fromisoformat(row["deadline"]) - datetime.now(timezone.utc)).total_seconds()
            if row["reserved_seconds"] + timeout*attempts > self.limits.runtime_seconds or remaining < timeout*attempts:
                conn.rollback()
                return self._stop("runtime budget exhausted (worst-case reservations)")
            key = f"director:{self.campaign}:{hypothesis or row['cycles']}:{kind}"
            job_id = self.store.enqueue_in_transaction(conn, kind, payload, attempts, timeout, key)
            conn.execute("UPDATE director_campaigns SET reserved_seconds=reserved_seconds+?,last_progress=? WHERE id=?",
                         (timeout*attempts, utc_now(), self.campaign))
            if kind == "director_plan":
                conn.execute("UPDATE director_campaigns SET plan_job_id=?,cycles=cycles+1 WHERE id=?", (job_id, self.campaign))
            elif kind == "director_review":
                conn.execute("UPDATE hypotheses SET review_job_id=?,updated_at=? WHERE id=?", (job_id, utc_now(), hypothesis))
            else:
                conn.execute("UPDATE hypotheses SET experiment_job_id=?,state='queued',updated_at=? WHERE id=?",
                             (job_id, utc_now(), hypothesis))
            self._event(conn, "queued", {"job_id": job_id, "kind": kind}, hypothesis)
            conn.commit()
        return "queued"

    def _transition(self, hypothesis, state, *, review=None, evaluation=None, error=None):
        with closing(self.store.connect()) as conn:
            conn.execute("BEGIN IMMEDIATE")
            conn.execute("""UPDATE hypotheses SET state=?,review=COALESCE(?,review),
                evaluation=COALESCE(?,evaluation),error=?,updated_at=? WHERE id=?""",
                         (state, canonical(review) if review is not None else None,
                          canonical(evaluation) if evaluation is not None else None,
                          error, utc_now(), hypothesis))
            if state != "running":
                conn.execute("UPDATE director_campaigns SET last_progress=? WHERE id=?", (utc_now(), self.campaign))
            if state in ("completed", "failed", "inconclusive", "rejected"):
                # Only a supported result resets no-progress; falsified ideas remain valuable history.
                increment = 0 if evaluation and evaluation.get("verdict") == "supported" else 1
                conn.execute("UPDATE director_campaigns SET no_progress=CASE WHEN ?=0 THEN 0 ELSE no_progress+1 END,last_progress=? WHERE id=?",
                             (increment, utc_now(), self.campaign))
            self._event(conn, state, {"review": review, "evaluation": evaluation, "error": error}, hypothesis)
            conn.commit()
        return state

    def _job(self, number):
        return next(j for j in self.store.all() if j["id"] == number)

    def _work(self, job_id):
        from .__main__ import process
        # Scoped claim prevents an unrelated queued research job from using a paid backend.
        process(self.store, self.artifacts, worker_id=f"director-{self.campaign}",
                lease_seconds=30, task_ids=[job_id])
        return self._job(job_id)

    def _consume_plan(self, job):
        error = None
        try:
            if job["state"] != "completed":
                raise ValueError(job["error"] or "Planner did not complete")
            proposal = validate_proposal((job["result"] or {}).get("parsed"))
            if workspace_mb(proposal) > self.limits.memory_mb:
                raise ValueError("Estimated workspace exceeds campaign allocation budget")
            identity = fingerprint(proposal)
        except ValueError as exc:
            error = str(exc)
        with closing(self.store.connect()) as conn:
            conn.execute("BEGIN IMMEDIATE")
            if error is None:
                exists = conn.execute("SELECT id FROM hypotheses WHERE id=?", (identity,)).fetchone()
                if exists:
                    error = "Duplicate experiment identity; rewording or reseeding does not permit rerun"
                else:
                    conn.execute("""INSERT INTO hypotheses(id,campaign,proposal,state,priority,created_at,updated_at)
                        VALUES (?,?,?,'proposed',?,?,?)""",
                                 (identity, self.campaign, canonical(proposal), proposal["priority"], utc_now(), utc_now()))
                    self._event(conn, "proposed", {"plan_job_id": job["id"]}, identity)
            conn.execute("UPDATE director_campaigns SET plan_job_id=NULL,no_progress=no_progress+?,last_progress=? WHERE id=?",
                         (1 if error else 0, utc_now(), self.campaign))
            if error:
                self._event(conn, "proposal_rejected", {"job_id": job["id"], "error": error})
            conn.commit()
        return "proposal_rejected" if error else "proposed"

    def _step(self):
        campaign = self.campaign_row()
        if campaign["state"] == "stopped":
            return "stopped"
        if self.stop_flag.exists():
            return self._stop("operator stop flag")
        if self.pause_flag.exists():
            return "paused"
        now = datetime.now(timezone.utc)
        if now >= datetime.fromisoformat(campaign["deadline"]):
            return self._stop("wall-clock deadline reached")
        if campaign["no_progress"] >= self.limits.no_progress_limit:
            return self._stop("no-progress limit reached")
        if (now - datetime.fromisoformat(campaign["last_progress"])).total_seconds() > self.limits.max_idle_seconds:
            return self._stop("maximum idle time reached")
        active = [h for h in self.hypotheses() if h["state"] in ("proposed", "reviewed", "queued", "running")]
        if active:
            hypothesis = active[0]  # persisted priority then novelty (oldest unseen identity)
            proposal = json.loads(hypothesis["proposal"])
            identity = hypothesis["id"]
            if hypothesis["state"] == "proposed":
                if hypothesis["review_job_id"] is None:
                    return self._queue("director_review", {"proposal": proposal, "protocol": PROTOCOL,
                        "memory_mb": self.limits.memory_mb}, identity)
                job = self._work(hypothesis["review_job_id"])
                if job["state"] in ("queued", "running"):
                    return "waiting"
                try:
                    if job["state"] != "completed":
                        raise ValueError(job["error"] or "Review failed")
                    review = review_response((job["result"] or {}).get("parsed"))
                except ValueError as exc:
                    return self._transition(identity, "rejected", error=str(exc))
                return self._transition(identity, "reviewed" if review["approved"] else "rejected", review=review)
            if hypothesis["state"] == "reviewed":
                return self._queue("experiment", {"proposal": proposal, "memory_mb": self.limits.memory_mb}, identity)
            self._transition(identity, "running")
            job = self._work(hypothesis["experiment_job_id"])
            if job["state"] in ("queued", "running"):
                return "waiting"
            if job["state"] == "failed":
                return self._transition(identity, "failed", error=job["error"],
                                        evaluation=evaluate(proposal, None))
            result = evaluate(proposal, job["result"])
            state = "inconclusive" if result["verdict"] == "inconclusive" else "completed"
            return self._transition(identity, state, evaluation=result)
        if campaign["plan_job_id"]:
            job = self._work(campaign["plan_job_id"])
            if job["state"] in ("queued", "running"):
                return "waiting"
            return self._consume_plan(job)
        if campaign["cycles"] >= self.limits.max_hypotheses:
            return self._stop("maximum hypothesis cycles reached")
        with closing(self.store.connect()) as conn:
            past = conn.execute("SELECT * FROM hypotheses ORDER BY updated_at DESC LIMIT 20").fetchall()
        history = [{"id": h["id"], "proposal": {k: json.loads(h["proposal"])[k]
                    for k in ("baseline", "candidate", "size")}, "state": h["state"],
                    "evaluation": json.loads(h["evaluation"]) if h["evaluation"] else None,
                    "error": (h["error"] or "")[:500]} for h in past]
        return self._queue("director_plan", {"example": EXAMPLE, "protocol": PROTOCOL, "history": history,
                                            "budget": asdict(self.limits)})

    def reports(self):
        from .reports import director_report, task_report
        hypotheses = self.hypotheses()
        with closing(self.store.connect()) as conn:
            events = [dict(r) for r in conn.execute("SELECT * FROM director_events WHERE campaign=? ORDER BY id", (self.campaign,))]
        content = director_report(self.campaign_row(), hypotheses, events)
        write(self.artifacts / "director" / f"{self.campaign}.md", content)
        for hypothesis in hypotheses:
            write(self.artifacts / "hypotheses" / f"{hypothesis['id']}.md",
                  director_report(self.campaign_row(), [hypothesis], [e for e in events if e["hypothesis_id"] == hypothesis["id"]]))
        for job in self.store.all():
            if (job.get("dedupe_key") or "").startswith(f"director:{self.campaign}:"):
                write(self.artifacts / "tasks" / f"task-{job['id']}.md", task_report(job))
        yesterday = datetime.now(timezone.utc).date() - timedelta(days=1)
        with closing(self.store.connect()) as conn:
            all_hypotheses = [dict(r) for r in conn.execute("SELECT * FROM hypotheses")]
        write(self.artifacts / "daily" / f"{yesterday.isoformat()}.md",
              daily_report(self.store.all(), yesterday, all_hypotheses))

    def step(self):
        with ExitStack() as stack:
            try:
                # One active director per database, even across different campaigns/processes.
                stack.enter_context(exclusive_resource("director", self.control_dir, blocking=False))
            except OSError as exc:
                if getattr(exc, "winerror", None) in (33, 36) or exc.errno in (11, 13):
                    return "resource_busy"
                raise
            state = self._step()
            self.reports()  # Rebuilt from durable records after any interrupted artifact write.
            return state

    def run(self, steps=30, poll_seconds=2):
        if type(steps) is not int or not 1 <= steps <= 1000 or not 0.1 <= poll_seconds <= 60:
            raise ValueError("steps must be 1-1000 and poll-seconds 0.1-60")
        for _ in range(steps):
            state = self.step()
            print(f"Director {self.campaign}: {state}")
            if state in ("stopped", "paused", "resource_busy"):
                break
            if state == "waiting":
                time.sleep(poll_seconds)
