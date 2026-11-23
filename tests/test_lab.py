import tempfile
import unittest
import os
from datetime import date
from pathlib import Path
from unittest.mock import patch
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
            store.finish(number, {"success":True})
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
            store.retry(task["id"], "TimeoutExpired")
            retried = store.claim(worker_id="test-worker", lease_seconds=1)
            self.assertEqual(retried["id"], first)
            store.retry(retried["id"], "TimeoutExpired")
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

if __name__ == "__main__":
    unittest.main()
