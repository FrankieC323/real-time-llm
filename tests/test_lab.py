import tempfile
import unittest
import os
import time
import types
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import MagicMock, patch
from datetime import date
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
                terminate_process_tree(process)
                args = run.call_args.args[0]
                self.assertIn("/T", args)
                self.assertIn("/F", args)
                self.assertIn("12345", args)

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

if __name__ == "__main__":
    unittest.main()
