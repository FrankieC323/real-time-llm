import tempfile
import unittest
from datetime import date
from pathlib import Path
from research_lab.benchmark import benchmark
from research_lab.reports import daily_report
from research_lab.store import Store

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

if __name__ == "__main__":
    unittest.main()
