"""SQLite task queue with atomic claims and crash-recovery leases."""
from __future__ import annotations

import hashlib
import json
import sqlite3
import uuid
from contextlib import closing
from datetime import datetime, timedelta, timezone
from pathlib import Path


def utc_now():
    return datetime.now(timezone.utc).isoformat(timespec="microseconds")


class Store:
    def __init__(self, path=".research-lab/lab.sqlite3"):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with closing(self.connect()) as conn:
            conn.executescript("""
            CREATE TABLE IF NOT EXISTS jobs (
                id INTEGER PRIMARY KEY, kind TEXT NOT NULL, payload TEXT NOT NULL,
                state TEXT NOT NULL DEFAULT 'queued', created_at TEXT NOT NULL,
                started_at TEXT, finished_at TEXT, result TEXT, error TEXT,
                lease_owner TEXT, lease_expires_at TEXT, lease_token TEXT,
                attempt_count INTEGER NOT NULL DEFAULT 0,
                max_attempts INTEGER NOT NULL DEFAULT 1,
                timeout_seconds INTEGER NOT NULL DEFAULT 300,
                dedupe_key TEXT
            );""")
            columns = {row["name"] for row in conn.execute("PRAGMA table_info(jobs)")}
            migrations = {
                "lease_owner": "ALTER TABLE jobs ADD COLUMN lease_owner TEXT",
                "lease_expires_at": "ALTER TABLE jobs ADD COLUMN lease_expires_at TEXT",
                "lease_token": "ALTER TABLE jobs ADD COLUMN lease_token TEXT",
                "attempt_count": "ALTER TABLE jobs ADD COLUMN attempt_count INTEGER NOT NULL DEFAULT 0",
                "max_attempts": "ALTER TABLE jobs ADD COLUMN max_attempts INTEGER NOT NULL DEFAULT 1",
                "timeout_seconds": "ALTER TABLE jobs ADD COLUMN timeout_seconds INTEGER NOT NULL DEFAULT 300",
                "dedupe_key": "ALTER TABLE jobs ADD COLUMN dedupe_key TEXT",
            }
            for name, sql in migrations.items():
                if name not in columns:
                    conn.execute(sql)
            duplicates = conn.execute("""
                SELECT dedupe_key, COUNT(*) AS count
                FROM jobs
                WHERE state IN ('queued','running') AND dedupe_key IS NOT NULL
                GROUP BY dedupe_key
                HAVING COUNT(*) > 1
            """).fetchall()
            for duplicate in duplicates:
                rows = conn.execute(
                    """SELECT id FROM jobs
                       WHERE dedupe_key=? AND state IN ('queued','running')
                       ORDER BY id""",
                    (duplicate["dedupe_key"],),
                ).fetchall()
                for row in rows[1:]:
                    conn.execute(
                        """UPDATE jobs SET state='failed',error=?,
                           finished_at=?,lease_owner=NULL,lease_expires_at=NULL,lease_token=NULL
                           WHERE id=?""",
                        ("Duplicate active job removed during dedupe migration", utc_now(), row["id"]),
                    )
            conn.execute("""
                CREATE UNIQUE INDEX IF NOT EXISTS uq_jobs_active_dedupe
                ON jobs(dedupe_key)
                WHERE dedupe_key IS NOT NULL AND state IN ('queued','running')
            """)
            conn.commit()

    def connect(self):
        conn = sqlite3.connect(self.path, timeout=30)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL")
        return conn

    def enqueue(self, kind, payload, *, max_attempts=1, timeout_seconds=300, dedupe_key=None):
        if kind not in ("benchmark", "research", "director_plan", "director_review", "experiment", "numerical_baseline", "qwen_fixture", "cuda_kernel_experiment", "weight_quantization"):
            raise ValueError("Unsupported task type")
        if not 1 <= max_attempts <= 5:
            raise ValueError("max_attempts must be 1-5")
        if not 1 <= timeout_seconds <= 600:
            raise ValueError("timeout_seconds must be 1-600")
        if dedupe_key is None:
            canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"))
            dedupe_key = hashlib.sha256(f"{kind}:{canonical}".encode("utf-8")).hexdigest()
        with closing(self.connect()) as conn:
            conn.execute("BEGIN IMMEDIATE")
            number = self.enqueue_in_transaction(conn, kind, payload, max_attempts,
                                                 timeout_seconds, dedupe_key)
            conn.commit()
            return number

    def enqueue_in_transaction(self, conn, kind, payload, max_attempts, timeout_seconds, dedupe_key):
        """Internal: caller owns a write transaction and has validated the policy."""
        if not conn.in_transaction:
            raise ValueError("A write transaction is required")
        existing = conn.execute(
            "SELECT id FROM jobs WHERE dedupe_key=? AND state IN ('queued','running') LIMIT 1",
            (dedupe_key,),
        ).fetchone()
        if existing:
            return existing["id"]
        cursor = conn.execute(
            """INSERT INTO jobs(
                kind,payload,state,created_at,max_attempts,timeout_seconds,dedupe_key
            ) VALUES(?,?,'queued',?,?,?,?)""",
            (kind, json.dumps(payload), utc_now(), max_attempts, timeout_seconds, dedupe_key),
        )
        return cursor.lastrowid

    def claim(self, worker_id=None, lease_seconds=300, task_ids=None):
        if not 1 <= lease_seconds <= 600:
            raise ValueError("lease_seconds must be 1-600")
        worker_id = worker_id or f"worker-{uuid.uuid4().hex}"
        now = utc_now()
        with closing(self.connect()) as conn:
            conn.execute("BEGIN IMMEDIATE")
            expired = conn.execute(
                "SELECT * FROM jobs WHERE state='running' AND lease_expires_at IS NOT NULL AND lease_expires_at <= ?",
                (now,),
            ).fetchall()
            for row in expired:
                if row["attempt_count"] < row["max_attempts"]:
                    conn.execute(
                        "UPDATE jobs SET state='queued',lease_owner=NULL,lease_expires_at=NULL,lease_token=NULL,started_at=NULL WHERE id=?",
                        (row["id"],),
                    )
                else:
                    conn.execute(
                        "UPDATE jobs SET state='failed',error=?,finished_at=?,lease_owner=NULL,lease_expires_at=NULL,lease_token=NULL WHERE id=?",
                        ("Crash lease expired; maximum attempts reached", now, row["id"]),
                    )
            sql = "SELECT * FROM jobs WHERE state='queued'"
            params = ()
            if task_ids is not None:
                if not task_ids:
                    conn.commit()
                    return None
                sql += " AND id IN (" + ",".join("?" for _ in task_ids) + ")"
                params = tuple(task_ids)
            row = conn.execute(sql + " ORDER BY id LIMIT 1", params).fetchone()
            if row is None:
                conn.commit()
                return None
            expiry = datetime.now(timezone.utc) + timedelta(seconds=lease_seconds)
            lease_token = uuid.uuid4().hex
            conn.execute(
                "UPDATE jobs SET state='running',started_at=?,lease_owner=?,lease_expires_at=?,lease_token=?,attempt_count=attempt_count+1 WHERE id=?",
                (now, worker_id, expiry.isoformat(timespec="microseconds"), lease_token, row["id"]),
            )
            conn.commit()
            return {
                **dict(row),
                "payload": json.loads(row["payload"]),
                "state": "running",
                "lease_owner": worker_id,
                "lease_token": lease_token,
                "lease_expires_at": expiry.isoformat(timespec="microseconds"),
                "attempt_count": row["attempt_count"] + 1,
            }

    def renew(self, task_id, lease_owner, lease_token, lease_seconds=300):
        if not 1 <= lease_seconds <= 600:
            raise ValueError("lease_seconds must be 1-600")
        now = datetime.now(timezone.utc)
        expiry = now + timedelta(seconds=lease_seconds)
        with closing(self.connect()) as conn:
            cursor = conn.execute(
                """UPDATE jobs SET lease_expires_at=?
                   WHERE id=? AND state='running' AND lease_owner=? AND lease_token=?
                   AND lease_expires_at > ?""",
                (
                    expiry.isoformat(timespec="microseconds"),
                    task_id,
                    lease_owner,
                    lease_token,
                    now.isoformat(timespec="microseconds"),
                ),
            )
            conn.commit()
            if cursor.rowcount != 1:
                raise ValueError("Lease is stale or expired")
            return expiry.isoformat(timespec="microseconds")

    def finish(self, task_id, lease_owner, lease_token, result=None, error=None):
        state = "failed" if error else "completed"
        with closing(self.connect()) as conn:
            now = datetime.now(timezone.utc)
            cursor = conn.execute(
                """UPDATE jobs SET state=?,result=?,error=?,finished_at=?,
                   lease_owner=NULL,lease_expires_at=NULL,lease_token=NULL
                   WHERE id=? AND state='running' AND lease_owner=? AND lease_token=?
                   AND lease_expires_at > ?""",
                (
                    state,
                    json.dumps(result) if result is not None else None,
                    error,
                    now.isoformat(timespec="microseconds"),
                    task_id,
                    lease_owner,
                    lease_token,
                    now.isoformat(timespec="microseconds"),
                ),
            )
            conn.commit()
            if cursor.rowcount != 1:
                raise ValueError("Lease is stale or expired")

    def retry(self, task_id, lease_owner, lease_token, error):
        with closing(self.connect()) as conn:
            conn.execute("BEGIN IMMEDIATE")
            now = datetime.now(timezone.utc).isoformat(timespec="microseconds")
            cursor = conn.execute(
                """UPDATE jobs SET state='queued',started_at=NULL,finished_at=NULL,
                   lease_owner=NULL,lease_expires_at=NULL,lease_token=NULL,error=?
                   WHERE id=? AND state='running' AND lease_owner=? AND lease_token=?
                   AND lease_expires_at > ? AND attempt_count < max_attempts""",
                (error, task_id, lease_owner, lease_token, now),
            )
            if cursor.rowcount == 1:
                conn.commit()
                return
            cursor = conn.execute(
                """UPDATE jobs SET state='failed',finished_at=?,error=?,
                   lease_owner=NULL,lease_expires_at=NULL,lease_token=NULL
                   WHERE id=? AND state='running' AND lease_owner=? AND lease_token=?
                   AND lease_expires_at > ? AND attempt_count >= max_attempts""",
                (utc_now(), error, task_id, lease_owner, lease_token, now),
            )
            conn.commit()
            if cursor.rowcount != 1:
                raise ValueError("Lease is stale or expired")

    def all(self):
        with closing(self.connect()) as conn:
            rows = conn.execute("SELECT * FROM jobs ORDER BY id DESC").fetchall()
        output = []
        for row in rows:
            job = dict(row)
            job["payload"] = json.loads(job["payload"])
            job["result"] = json.loads(job["result"]) if job["result"] else None
            output.append(job)
        return output
