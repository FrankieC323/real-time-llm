import tempfile
import unittest
import os
import time
import types
import subprocess
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import MagicMock, patch
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from research_lab.benchmark import benchmark
from research_lab.reports import daily_report
from research_lab.store import Store
from research_lab.__main__ import execute_task

class ResearchHarnessTests(unittest.TestCase):
    def test_queue(self):
        with tempfile.TemporaryDirectory() as temp:
            store = Store(Path(temp) / "lab.sqlite")
            number = store.enqueue("benchmark", {"size":8, "repeat":1})
            claimed = store.claim()
            self.assertEqual(claimed["id"], number)
            self.assertIsNone(store.claim())
            store.finish(
                number,
                claimed["lease_owner"],
                claimed["lease_token"],
                result={"success": True},
            )
            self.assertEqual(store.all()[0]["state"], "completed")

    def test_reject_shell(self):
        with tempfile.TemporaryDirectory() as temp:
            with self.assertRaises(ValueError):
                Store(Path(temp) / "lab.sqlite").enqueue("shell", {"command":"delete"})

    def test_benchmark(self):
        result = benchmark(16, 2)
        self.assertLess(result["relative_frobenius_error_vs_float64"], 1e-5)
        self.assertIsNone(result["energy_joules"])

    def test_limits(self):
        with self.assertRaises(ValueError):
            benchmark(8192)
        with self.assertRaises(ValueError):
            benchmark(16, 0)

    def test_no_fake_data(self):
        self.assertIn("No finished jobs", daily_report([], date(2026,11,17)))

    def test_deduplication_and_retry_limits(self):
        with tempfile.TemporaryDirectory() as temp:
            store = Store(Path(temp) / "lab.sqlite")
            first = store.enqueue("benchmark", {"size":8}, max_attempts=2)
            duplicate = store.enqueue("benchmark", {"size":8}, max_attempts=5)
            self.assertEqual(first, duplicate)
            task = store.claim(worker_id="test-worker", lease_seconds=1)
            store.retry(task["id"], task["lease_owner"], task["lease_token"], "TimeoutExpired")
            retried = store.claim(worker_id="test-worker", lease_seconds=1)
            self.assertEqual(retried["id"], first)
            store.retry(retried["id"], retried["lease_owner"], retried["lease_token"], "TimeoutExpired")
            final = store.all()[0]
            self.assertEqual(final["state"], "failed")

    def test_expired_lease_is_requeued(self):
        with tempfile.TemporaryDirectory() as temp:
            store = Store(Path(temp) / "lab.sqlite")
            number = store.enqueue("benchmark", {"size":8}, max_attempts=2)
            store.claim(worker_id="crashed-worker", lease_seconds=1)
            import time
            time.sleep(1.1)
            task = store.claim(worker_id="new-worker", lease_seconds=300)
            self.assertEqual(task["id"], number)

    def test_cuda_benchmark_requires_explicit_gpu_exclusion_gate(self):
        with patch.dict(os.environ, {}, clear=True):
            with self.assertRaisesRegex(RuntimeError, "CUDA benchmark blocked"):
                execute_task({"kind":"benchmark","payload":{"size":8,"repeat":1,"device":"cuda"}})

    def test_stale_worker_cannot_finish_or_retry_reclaimed_job(self):
        with tempfile.TemporaryDirectory() as temp:
            store = Store(Path(temp) / "lab.sqlite")
            number = store.enqueue("benchmark", {"size":8}, max_attempts=2)
            old = store.claim(worker_id="old-worker", lease_seconds=1)
            time.sleep(1.1)
            new = store.claim(worker_id="new-worker", lease_seconds=300)
            self.assertEqual(new["id"], number)
            with self.assertRaisesRegex(ValueError, "Lease is stale or expired"):
                store.finish(number, old["lease_owner"], old["lease_token"], result={"owner":"old"})
            with self.assertRaisesRegex(ValueError, "Lease is stale or expired"):
                store.retry(number, old["lease_owner"], old["lease_token"], "old timeout")
            store.finish(number, new["lease_owner"], new["lease_token"], result={"owner":"new"})
            job = store.all()[0]
            self.assertEqual(job["result"], {"owner":"new"})

    def test_concurrent_enqueue_creates_one_active_job(self):
        with tempfile.TemporaryDirectory() as temp:
            store = Store(Path(temp) / "lab.sqlite")

            def enqueue(_):
                return Store(Path(temp) / "lab.sqlite").enqueue(
                    "benchmark",
                    {"size":32},
                    dedupe_key="shared-benchmark",
                )

            with ThreadPoolExecutor(max_workers=12) as pool:
                ids = list(pool.map(enqueue, range(12)))
            self.assertEqual(len(set(ids)), 1)
            active = [job for job in store.all() if job["state"] in ("queued", "running")]
            self.assertEqual(len(active), 1)

    def test_cuda_benchmark_acquires_cross_process_resource_lock(self):
        from contextlib import contextmanager
        torch = types.ModuleType("torch")
        torch.cuda = types.SimpleNamespace(is_available=lambda: False)
        events = []

        @contextmanager
        def recording_lock(*_args, **_kwargs):
            events.append("entered")
            try:
                yield
            finally:
                events.append("exited")

        with patch.dict(os.environ, {"RESEARCH_GPU_EXCLUSIVE":"1"}):
            with patch("research_lab.benchmark.exclusive_resource", side_effect=recording_lock):
                with patch.dict("sys.modules", {"torch": torch}):
                    with self.assertRaises(RuntimeError):
                        benchmark(8, 1, "cuda")
        self.assertEqual(events, ["entered", "exited"])

    def test_subprocess_cleanup_targets_process_group(self):
        from research_lab.__main__ import terminate_process_tree
        process = MagicMock()
        process.poll.return_value = None
        process.pid = 12345
        with patch("research_lab.__main__.os.name", "posix"):
            with patch.object(os, "killpg", create=True) as killpg:
                terminate_process_tree(process)
                killpg.assert_called_once_with(12345, 9)

    def test_windows_subprocess_cleanup_uses_taskkill_tree(self):
        from research_lab.__main__ import terminate_process_tree
        process = MagicMock()
        process.poll.return_value = None
        process.pid = 12345
        with patch("research_lab.__main__.os.name", "nt"):
            with patch("research_lab.__main__.subprocess.run") as run:
                run.return_value.returncode = 1
                terminate_process_tree(process)
                args = run.call_args.args[0]
                self.assertIn("/T", args)
                self.assertIn("/F", args)
                self.assertIn("12345", args)
                self.assertTrue(run.call_args.kwargs["check"])

    def test_claim_owner_can_renew_lease(self):
        with tempfile.TemporaryDirectory() as temp:
            store = Store(Path(temp) / "lab.sqlite")
            store.enqueue("benchmark", {"size":8}, max_attempts=2)
            task = store.claim(worker_id="worker-a", lease_seconds=1)
            renewed = store.renew(
                task["id"],
                task["lease_owner"],
                task["lease_token"],
                lease_seconds=300,
            )
            self.assertTrue(renewed)

    def test_one_second_lease_survives_crossing_a_second_boundary(self):
        with tempfile.TemporaryDirectory() as temp:
            store = Store(Path(temp) / "lab.sqlite")
            instant = datetime(2026, 11, 29, 12, 0, 0, 999500, tzinfo=timezone.utc)
            with patch("research_lab.store.datetime") as clock:
                clock.now.return_value = instant
                store.enqueue("benchmark", {"size": 8})
                task = store.claim(worker_id="boundary", lease_seconds=1)
                self.assertEqual(task["lease_expires_at"], (instant + timedelta(seconds=1)).isoformat())
                clock.now.return_value = instant + timedelta(milliseconds=1)
                store.renew(task["id"], "boundary", task["lease_token"], lease_seconds=1)
                store.finish(task["id"], "boundary", task["lease_token"], result={"valid": True})
            self.assertEqual(store.all()[0]["state"], "completed")

    def test_retry_and_reclaim_concurrently_preserve_new_owner(self):
        with tempfile.TemporaryDirectory() as temp:
            store = Store(Path(temp) / "lab.sqlite")
            number = store.enqueue("benchmark", {"size":8}, max_attempts=2)
            old = store.claim(worker_id="old-worker", lease_seconds=1)
            time.sleep(1.1)
            barrier = threading.Barrier(2)

            def old_retry():
                barrier.wait()
                try:
                    store.retry(
                        number,
                        old["lease_owner"],
                        old["lease_token"],
                        "obsolete timeout",
                    )
                    return "updated"
                except ValueError:
                    return "stale"

            def reclaim():
                barrier.wait()
                return Store(Path(temp) / "lab.sqlite").claim(
                    worker_id="new-worker",
                    lease_seconds=300,
                )

            with ThreadPoolExecutor(max_workers=2) as pool:
                retry_future = pool.submit(old_retry)
                claim_future = pool.submit(reclaim)
                retry_future.result()
                new = claim_future.result()

            self.assertEqual(new["id"], number)
            store.finish(
                number,
                new["lease_owner"],
                new["lease_token"],
                result={"owner":"new"},
            )
            self.assertEqual(store.all()[0]["result"], {"owner":"new"})

    def test_retry_rechecks_expiry_after_waiting_for_write_lock(self):
        with tempfile.TemporaryDirectory() as temp:
            store = Store(Path(temp) / "lab.sqlite")
            store.enqueue("benchmark", {"size":8}, max_attempts=2)
            task = store.claim(worker_id="old", lease_seconds=2)
            waiting = threading.Event()
            original_connect = store.connect

            class ConnectionProxy:
                def __init__(self):
                    self.conn = original_connect()

                def execute(self, sql, *args):
                    if sql == "BEGIN IMMEDIATE":
                        waiting.set()
                    return self.conn.execute(sql, *args)

                def __getattr__(self, name):
                    return getattr(self.conn, name)

            blocker = original_connect()
            blocker.execute("BEGIN IMMEDIATE")
            try:
                with patch.object(store, "connect", side_effect=ConnectionProxy):
                    with ThreadPoolExecutor(max_workers=1) as pool:
                        future = pool.submit(store.retry, task["id"], "old", task["lease_token"], "late")
                        try:
                            self.assertTrue(waiting.wait(5))
                            time.sleep(2.1)
                        finally:
                            blocker.rollback()
                        with self.assertRaisesRegex(ValueError, "stale or expired"):
                            future.result(timeout=5)
            finally:
                blocker.close()
            new = store.claim(worker_id="new")
            self.assertEqual(new["id"], task["id"])

    def test_windows_cleanup_failure_and_stall_fall_back(self):
        from research_lab.__main__ import terminate_process_tree
        for failure in (subprocess.CalledProcessError(1, "taskkill"),
                        subprocess.TimeoutExpired("taskkill", 10)):
            process = MagicMock()
            process.poll.return_value = None
            with patch("research_lab.__main__.os.name", "nt"), patch(
                "research_lab.__main__.subprocess.run", side_effect=failure
            ):
                terminate_process_tree(process)
            process.kill.assert_called_once()
        process = MagicMock()
        process.poll.return_value = None
        process.wait.side_effect = subprocess.TimeoutExpired("parent", 5)
        with patch("research_lab.__main__.os.name", "nt"), patch(
            "research_lab.__main__.subprocess.run"
        ) as run:
            run.return_value.returncode = 0
            terminate_process_tree(process)
        process.kill.assert_called_once()

    @unittest.skipUnless(os.name == "nt", "real Windows process locking test")
    def test_real_windows_resource_lock_blocks_second_process(self):
        with tempfile.TemporaryDirectory() as temp:
            marker = os.path.join(temp, "first-acquired.txt")
            code = (
                "import time, pathlib, sys\n"
                "from research_lab.resources import exclusive_resource\n"
                f"marker=pathlib.Path({marker!r})\n"
                "with exclusive_resource('gpu-test', sys.argv[1]):\n"
                "    marker.write_text('acquired')\n"
                "    time.sleep(1.5)\n"
            )
            first = subprocess.Popen(
                [sys.executable, "-c", code, temp],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
            )
            deadline = time.monotonic() + 10
            while not os.path.exists(marker) and time.monotonic() < deadline:
                time.sleep(0.05)
            self.assertTrue(os.path.exists(marker), "first process did not acquire lock")

            second_code = (
                "import sys, time\n"
                "from research_lab.resources import exclusive_resource\n"
                "start=time.monotonic()\n"
                "with exclusive_resource('gpu-test', sys.argv[1]):\n"
                "    print(time.monotonic()-start)\n"
            )
            second = subprocess.Popen(
                [sys.executable, "-c", second_code, temp],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
            )
            time.sleep(0.25)
            self.assertIsNone(second.poll(), "second process unexpectedly bypassed lock")
            first_stdout, first_stderr = first.communicate(timeout=10)
            second_stdout, second_stderr = second.communicate(timeout=10)
            self.assertEqual(first.returncode, 0, first_stderr)
            self.assertEqual(second.returncode, 0, second_stderr)
            wait = float(second_stdout.strip())
            self.assertGreaterEqual(wait, 0.8)

    @unittest.skipUnless(os.name == "nt", "real Windows process-tree test")
    def test_real_windows_timeout_terminates_child_and_grandchild(self):
        with tempfile.TemporaryDirectory() as temp:
            pid_file = os.path.join(temp, "grandchild.pid")
            parent_code = (
                "import pathlib, subprocess, sys, time;"
                f"child=subprocess.Popen([sys.executable,'-c','import time; time.sleep(30)']);"
                f"pathlib.Path({pid_file!r}).write_text(str(child.pid));"
                "time.sleep(30)"
            )
            parent = subprocess.Popen(
                [sys.executable, "-c", parent_code],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                creationflags=getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0),
            )
            deadline = time.monotonic() + 10
            while not os.path.exists(pid_file) and time.monotonic() < deadline:
                time.sleep(0.05)
            self.assertTrue(os.path.exists(pid_file), "child did not start")
            grandchild_pid = int(Path(pid_file).read_text(encoding="utf-8"))

            from research_lab.__main__ import terminate_process_tree
            cleanup_started = time.monotonic()
            terminate_process_tree(parent)
            time.sleep(0.5)
            self.assertIsNotNone(parent.poll(), "parent process survived termination")
            result = subprocess.run(
                ["tasklist", "/FI", f"PID eq {grandchild_pid}", "/FO", "CSV", "/NH"],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                timeout=10,
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertNotIn(str(grandchild_pid), result.stdout)
            self.assertLess(time.monotonic() - cleanup_started, 15,
                            "cleanup must complete before the descendant's natural exit")
            parent.communicate(timeout=5)

if __name__ == "__main__":
    unittest.main()
