"""Offline acceptance tests; model responses are fixtures, never evidence."""
from contextlib import closing
from dataclasses import replace
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from research_lab.__main__ import execute_bounded
from research_lab.director import Director, Limits
from research_lab.experiments import (BASELINE, CANDIDATES, EXAMPLE, PROTOCOL, LEGACY_BASELINE,
                                      LEGACY_PROTOCOL, canonical, evaluate, paired_matmul,
                                      execute_registered, fingerprint, review_response, validate_proposal)
from research_lab.resources import exclusive_resource
from research_lab.store import Store


def measured(proposal=None):
    proposal = proposal or EXAMPLE
    return {"baseline_id": BASELINE, "candidate_id": proposal["candidate"],
            "protocol": {**PROTOCOL, **{k: proposal[k] for k in ("size", "seed", "repeats")}},
            "provenance": {"commit_sha": "fixture-sha", "hardware": "fixture-cpu", "python": "3.12",
                           "numpy": "fixture", "os": "fixture-os"},
            "timings_seconds": {"baseline": [2.] * (proposal["repeats"] * PROTOCOL["batches"]),
                                "candidate": [1.] * (proposal["repeats"] * PROTOCOL["batches"])},
            "relative_errors": {"baseline": 1e-7, "candidate": 1e-7}}


class DirectorTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.store = Store(self.root / "lab.sqlite")
        self.limits = Limits(runtime_seconds=1800)
        self.proposals = [dict(EXAMPLE)]
        self.approved = True
        self.result = "fixture"
        self.payloads = []
        self.worker_patch = patch("research_lab.__main__.execute_bounded", side_effect=self.fake_task)
        self.worker_patch.start()
        self.addCleanup(self.worker_patch.stop)

    def director(self, campaign="test", limits=None):
        return Director(self.store, self.root / "artifacts", campaign, limits or self.limits)

    def fake_task(self, task, timeout):
        self.payloads.append(task["payload"])
        if task["kind"] == "director_plan":
            value = self.proposals.pop(0) if len(self.proposals) > 1 else self.proposals[0]
            return {"raw": canonical(value), "parsed": value}
        if task["kind"] == "director_review":
            value = {"approved": self.approved, "reason": "Fixture reviewer", "confounders": ["Fixture noise"]}
            return {"raw": canonical(value), "parsed": value}
        if self.result == "failure":
            raise RuntimeError("Fixture experiment failure")
        return measured(task["payload"]["proposal"]) if self.result == "fixture" else None

    def steps(self, count):
        return [self.director().step() for _ in range(count)]

    def test_all_transitions_survive_restart_and_feed_evidence_to_next_plan(self):
        self.assertEqual(self.steps(6), ["queued", "proposed", "queued", "reviewed", "queued", "completed"])
        hypothesis = self.director().hypotheses()[0]
        self.assertEqual(json.loads(hypothesis["evaluation"])["verdict"], "supported")
        self.assertEqual(self.steps(2), ["queued", "proposal_rejected"])
        history = self.payloads[-1]["history"]
        self.assertEqual(history[0]["evaluation"]["speedup"], 2.)
        self.assertEqual(len(self.director().hypotheses()), 1)
        self.assertEqual(len(self.store.all()), 4)
        self.assertTrue((self.root / "artifacts/director/test.md").exists())
        self.assertTrue(list((self.root / "artifacts/hypotheses").glob("*.md")))
        self.assertTrue(list((self.root / "artifacts/daily").glob("*.md")))

    def test_two_ideas_keep_shared_baseline_immutable(self):
        self.proposals.append({**EXAMPLE, "size": 512})
        self.steps(12)
        self.assertEqual(len(self.director().hypotheses()), 2)
        with closing(self.store.connect()) as conn:
            rows = conn.execute("SELECT * FROM experiment_baselines").fetchall()
        self.assertEqual(len(rows), 1)
        self.assertEqual(json.loads(rows[0]["definition"]), PROTOCOL)

    def test_invalid_proposals_and_resource_excess_are_rejected(self):
        for value in ({**EXAMPLE, "command": "arbitrary shell"},
                      {**EXAMPLE, "relative_error_tolerance": None},
                      {**EXAMPLE, "baseline": "made-up"},
                      {**EXAMPLE, "candidate": "eval(code)"},
                      {**EXAMPLE, "size": 8192}, {**EXAMPLE, "seed": True},
                      {**EXAMPLE, "min_speedup": float("nan")},
                      {k: v for k, v in EXAMPLE.items() if k != "falsification_criterion"}):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    validate_proposal(value)
        self.proposals = [{**EXAMPLE, "size": 1024}]
        limited = replace(self.limits, memory_mb=64)
        director = self.director(limits=limited)
        self.assertEqual(director.step(), "queued")
        self.assertEqual(director.step(), "proposal_rejected")
        self.assertEqual(director.hypotheses(), [])

    def test_review_rejection_and_non_boolean_approval_fail_closed(self):
        with self.assertRaises(ValueError):
            review_response({"approved": "true", "reason": "string approval", "confounders": []})
        self.approved = False
        self.assertEqual(self.steps(4)[-1], "rejected")
        self.assertFalse(any(j["kind"] == "experiment" for j in self.store.all()))

    def test_no_measurements_is_inconclusive(self):
        self.result = None
        self.assertEqual(self.steps(6)[-1], "inconclusive")
        self.assertEqual(json.loads(self.director().hypotheses()[0]["evaluation"])["verdict"], "inconclusive")

    def test_failed_identity_not_repeated_and_attempts_capped(self):
        self.result = "failure"
        self.assertEqual(self.steps(7)[-1], "failed")
        self.assertEqual(self.steps(2)[-1], "proposal_rejected")
        jobs = [j for j in self.store.all() if j["kind"] == "experiment"]
        self.assertEqual(len(jobs), 1)
        self.assertEqual(jobs[0]["attempt_count"], 2)
        attempts = list((self.root / "artifacts/attempts").glob(f"task-{jobs[0]['id']}-*.json"))
        self.assertEqual(len(attempts), 2)
        self.assertTrue(all(json.loads(p.read_text())["error"] for p in attempts))
        self.assertEqual(fingerprint(EXAMPLE), fingerprint({**EXAMPLE, "seed": 99, "hypothesis": "Reworded"}))

    def test_atomic_queue_link_and_budget_rollback(self):
        director = self.director()
        original = self.store.enqueue_in_transaction

        def crash(*args):
            original(*args)
            raise RuntimeError("crash after enqueue before state link")

        with patch.object(self.store, "enqueue_in_transaction", side_effect=crash):
            with self.assertRaises(RuntimeError):
                director.step()
        self.assertEqual(self.store.all(), [])
        self.assertEqual(director.campaign_row()["reserved_seconds"], 0)
        self.assertEqual(director.step(), "queued")
        self.assertEqual(director.campaign_row()["reserved_seconds"], 120)

    def test_restart_recovers_expired_running_experiment(self):
        self.steps(5)
        hypothesis = self.director().hypotheses()[0]
        number = hypothesis["experiment_job_id"]
        task = self.store.claim(worker_id="crashed", task_ids=[number])
        with closing(self.store.connect()) as conn:
            conn.execute("UPDATE jobs SET lease_expires_at='2000-01-01' WHERE id=?", (number,))
            conn.commit()
        self.assertEqual(self.director().step(), "completed")
        self.assertEqual(self.director()._job(number)["attempt_count"], 2)
        with self.assertRaises(ValueError):
            self.store.finish(number, task["lease_owner"], task["lease_token"], result={"obsolete": True})

    def test_restart_after_result_before_evaluation_does_not_rerun(self):
        self.steps(5)
        number = self.director().hypotheses()[0]["experiment_job_id"]
        task = self.store.claim(task_ids=[number])
        self.store.finish(number, task["lease_owner"], task["lease_token"], result=measured())
        before = len(self.payloads)
        self.assertEqual(self.director().step(), "completed")
        self.assertEqual(len(self.payloads), before)
        self.assertTrue((self.root / f"artifacts/tasks/task-{number}.md").exists())

    def test_restart_keeps_duplicate_memory_across_campaigns(self):
        self.steps(6)
        second = self.director(campaign="second")
        self.assertEqual(second.step(), "queued")
        self.assertEqual(second.step(), "proposal_rejected")
        self.assertEqual(len(second.hypotheses()), 0)
        self.assertEqual(self.payloads[-1]["history"][0]["evaluation"]["speedup"], 2.)

    def test_baseline_mutation_is_refused(self):
        self.director()
        with closing(self.store.connect()) as conn:
            conn.execute("UPDATE experiment_baselines SET definition='{}'")
            conn.commit()
        with self.assertRaisesRegex(ValueError, "Baseline definition changed"):
            self.director()

    def test_numerical_child_environment_omits_credentials_and_limits_threads(self):
        self.worker_patch.stop()
        with patch.dict("os.environ", {"OPENAI_API_KEY": "test-secret", "RESEARCH_LLM_BACKEND": "openai"}), patch(
            "research_lab.__main__.subprocess.Popen"
        ) as popen, patch("research_lab.__main__.subprocess.check_output", side_effect=["fixture-sha", ""]):
            process = popen.return_value
            process.communicate.return_value = ('{"state":"completed","result":null}', '')
            process.returncode = 0
            execute_bounded({"kind": "experiment", "payload": {}}, 5)
            env = popen.call_args.kwargs["env"]
        self.assertNotIn("OPENAI_API_KEY", env)
        self.assertEqual(env["RESEARCH_LLM_BACKEND"], "ollama")
        self.assertEqual(env["OPENBLAS_NUM_THREADS"], "1")

    def test_local_model_failure_has_no_paid_fallback(self):
        with patch.dict("os.environ", {"RESEARCH_LLM_BACKEND": "openai"}), patch(
            "research_lab.local_agents.chat", side_effect=RuntimeError("Local Ollama unavailable")
        ), patch("research_lab.agents.research_proposal") as paid_dispatch:
            with self.assertRaisesRegex(RuntimeError, "Local Ollama"):
                execute_registered("director_plan", {})
            paid_dispatch.assert_not_called()

    def test_limits_pause_stop_idle_and_deadline(self):
        director = self.director()
        director.pause_flag.touch()
        self.assertEqual(director.step(), "paused")
        self.assertFalse(self.store.all())
        director.pause_flag.unlink()
        director.stop_flag.touch()
        self.assertEqual(director.step(), "stopped")
        director.stop_flag.unlink()
        self.assertEqual(self.director().step(), "stopped")
        for key, value in (("last_progress", "2000-01-01T00:00:00+00:00"),
                           ("deadline", "2000-01-01T00:00:00+00:00"), ("no_progress", 3), ("cycles", 3)):
            other = self.director(campaign=key)
            with closing(self.store.connect()) as conn:
                conn.execute(f"UPDATE director_campaigns SET {key}=? WHERE id=?", (value, key))
                conn.commit()
            self.assertEqual(other.step(), "stopped")

    def test_runtime_reservations_and_immutable_budgets(self):
        director = self.director(limits=replace(self.limits, runtime_seconds=60))
        self.assertEqual(director.step(), "stopped")
        self.assertFalse(self.store.all())
        with self.assertRaisesRegex(ValueError, "immutable"):
            self.director()
        with self.assertRaises(ValueError):
            Limits(max_hypotheses=0)

    def test_process_count_lock_and_scoped_claim(self):
        director = self.director()
        with exclusive_resource("director", self.root):
            self.assertEqual(director.step(), "resource_busy")
        unrelated = self.store.enqueue("research", {"question": "must not run"})
        self.steps(2)
        self.assertEqual(self.director()._job(unrelated)["state"], "queued")

    def test_evaluator_rejects_missing_invalid_and_incompatible_evidence(self):
        for result in (None, {}, {**measured(), "baseline_id": "other"},
                       {**measured(), "protocol": {**PROTOCOL, "seed": 999}},
                       {**measured(), "provenance": {}},
                       {**measured(), "timings_seconds": {"baseline": [0]*5, "candidate": [1]*5}},
                       {**measured(), "relative_errors": {"baseline": float("nan"), "candidate": 0}}):
            self.assertEqual(evaluate(EXAMPLE, result)["verdict"], "inconclusive")
        bad = {**measured(), "relative_errors": {"baseline": 1e-7, "candidate": 1.}}
        self.assertEqual(evaluate(EXAMPLE, bad)["verdict"], "falsified")
        slow = {**measured(), "timings_seconds": {"baseline": [1]*15, "candidate": [2]*15}}
        self.assertEqual(evaluate(EXAMPLE, slow)["verdict"], "falsified")
        noisy = {**measured(), "timings_seconds": {"baseline": [1, 2, 1, 2, 1]*3, "candidate": [1]*15}}
        self.assertEqual(evaluate(EXAMPLE, noisy)["verdict"], "inconclusive")

    def test_planner_and_reviewer_are_separate_local_conversations(self):
        with patch("research_lab.local_agents.chat", return_value=canonical(EXAMPLE)) as chat:
            plan = execute_registered("director_plan", {"example": EXAMPLE})
            execute_registered("director_review", {"proposal": EXAMPLE})
        self.assertEqual(plan["parsed"], EXAMPLE)
        self.assertEqual(chat.call_count, 2)
        self.assertNotEqual(chat.call_args_list[0].args[0], chat.call_args_list[1].args[0])
        self.assertNotIn("message", json.loads(chat.call_args_list[1].args[1]))
        with patch("research_lab.local_agents.chat", return_value="invalid json"):
            self.assertIsNone(execute_registered("director_plan", {})["parsed"])

    def test_real_bounded_cpu_registry_subprocess(self):
        self.worker_patch.stop()
        result = execute_bounded({"kind": "experiment", "payload": {"proposal": EXAMPLE, "memory_mb": 256}}, 15)
        self.assertEqual(result["protocol"]["size"], 128)
        self.assertEqual(len(result["timings_seconds"]["candidate"]), 15)
        self.assertLess(result["relative_errors"]["candidate"], 1e-5)
        self.assertIsNone(result["provenance"]["energy_joules"])
        self.assertIsNotNone(evaluate(EXAMPLE, result)["speedup"])

    def test_v1_definition_is_preserved_and_cannot_be_evaluated_as_v2(self):
        with closing(self.store.connect()) as conn:
            conn.execute("CREATE TABLE experiment_baselines(id TEXT PRIMARY KEY,definition TEXT NOT NULL)")
            conn.execute("INSERT INTO experiment_baselines VALUES (?,?)", (LEGACY_BASELINE, canonical(LEGACY_PROTOCOL)))
            conn.commit()
        self.director()
        with closing(self.store.connect()) as conn:
            self.assertEqual(conn.execute("SELECT definition FROM experiment_baselines WHERE id=?",
                                         (LEGACY_BASELINE,)).fetchone()[0], canonical(LEGACY_PROTOCOL))
        legacy = {**measured(), "baseline_id": LEGACY_BASELINE, "protocol": LEGACY_PROTOCOL}
        self.assertEqual(evaluate(EXAMPLE, legacy)["verdict"], "inconclusive")

    def test_replication_is_required_and_preplanning_is_outside_trials(self):
        incomplete = measured()
        incomplete["timings_seconds"] = {"baseline": [2]*5, "candidate": [1]*5}
        self.assertEqual(evaluate(EXAMPLE, incomplete)["verdict"], "inconclusive")
        import numpy as np
        with patch("research_lab.experiments.np.einsum_path", wraps=np.einsum_path) as plan:
            result = paired_matmul({**EXAMPLE, "candidate": CANDIDATES[2]})
        # NumPy may internally validate the supplied path; only explicit optimization
        # ('optimal') is planning. Validation/dispatch remains in timed API calls.
        explicit = [call for call in plan.call_args_list if call.kwargs.get("optimize") == "optimal"]
        self.assertEqual(len(explicit), 1)
        self.assertGreaterEqual(result["candidate_preplanning_seconds"], 0)
        self.assertEqual({t["batch"] for t in result["trial_order"]}, {0,1,2})
        self.assertEqual(len(result["timings_seconds"]["candidate"]), 15)


if __name__ == "__main__":
    unittest.main()
