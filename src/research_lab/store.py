"""SQLite task queue; completed tasks are durable and claim is atomic."""
from __future__ import annotations
import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path

def utc_now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")

class Store:
    def __init__(self, path=".research-lab/lab.sqlite3"):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.connect() as conn:
            conn.executescript("""
            CREATE TABLE IF NOT EXISTS jobs (
                id INTEGER PRIMARY KEY, kind TEXT NOT NULL, payload TEXT NOT NULL,
                state TEXT NOT NULL DEFAULT 'queued', created_at TEXT NOT NULL,
                started_at TEXT, finished_at TEXT, result TEXT, error TEXT
            );""")

    def connect(self):
        conn = sqlite3.connect(self.path, timeout=30)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL")
        return conn

    def enqueue(self, kind, payload):
        if kind not in ("benchmark", "research"):
            raise ValueError("Unsupported task type")
        with self.connect() as conn:
            cursor = conn.execute(
                "INSERT INTO jobs(kind,payload,state,created_at) VALUES(?,?,'queued',?)",
                (kind, json.dumps(payload), utc_now())
            )
            return cursor.lastrowid

    def claim(self):
        with self.connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            row = conn.execute("SELECT * FROM jobs WHERE state='queued' ORDER BY id LIMIT 1").fetchone()
            if row is None:
                return None
            conn.execute("UPDATE jobs SET state='running',started_at=? WHERE id=?", (utc_now(), row["id"]))
            return {**dict(row), "payload": json.loads(row["payload"]), "state": "running"}

    def finish(self, task_id, result=None, error=None):
        state = "failed" if error else "completed"
        with self.connect() as conn:
            cursor = conn.execute(
                "UPDATE jobs SET state=?,result=?,error=?,finished_at=? WHERE id=? AND state='running'",
                (state, json.dumps(result) if result is not None else None, error, utc_now(), task_id)
            )
            if cursor.rowcount != 1:
                raise ValueError("Job not running")

    def all(self):
        with self.connect() as conn:
            rows = conn.execute("SELECT * FROM jobs ORDER BY id DESC").fetchall()
        output = []
        for row in rows:
            job = dict(row)
            job["payload"] = json.loads(job["payload"])
            job["result"] = json.loads(job["result"]) if job["result"] else None
            output.append(job)
        return output
