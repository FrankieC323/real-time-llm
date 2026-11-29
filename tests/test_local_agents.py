import json
import os
import unittest
from unittest.mock import patch
from research_lab.local_agents import chat, research_proposal
from research_lab.agents import research_proposal as dispatch


class FakeResponse:
    def __init__(self, content):
        self.payload = json.dumps({"message": {"content": content}}).encode("utf8")

    def __enter__(self):
        return self

    def __exit__(self, *_):
        return False

    def read(self, *args):
        return self.payload


class LocalAgentsTests(unittest.TestCase):
    @patch("research_lab.local_agents.urlopen")
    def test_local_only_and_bounded(self, urlopen):
        urlopen.return_value = FakeResponse("result")
        self.assertEqual(chat("system", "user"), "result")
        req = urlopen.call_args.args[0]
        self.assertEqual(req.full_url, "http://127.0.0.1:11434/api/chat")
        payload = json.loads(req.data)
        self.assertEqual(payload["keep_alive"], 0)
        self.assertFalse(payload["stream"])

    @patch("research_lab.local_agents.urlopen")
    def test_structured_local_output_schema(self, urlopen):
        urlopen.return_value = FakeResponse('{}')
        schema = {"type": "object", "additionalProperties": False}
        chat("system", "user", response_schema=schema)
        self.assertEqual(json.loads(urlopen.call_args.args[0].data)["format"], schema)

    @patch("research_lab.local_agents.chat", side_effect=["unverified hypothesis", "review notes"])
    def test_proposal_is_explicitly_unverified(self, fake_chat):
        result = research_proposal("Can tiled kernels improve latency?")
        self.assertEqual(result["status"], "unverified_proposal")
        self.assertEqual(result["backend"], "ollama_local")
        self.assertEqual(fake_chat.call_count, 2)

    def test_invalid_backend_rejected(self):
        with patch.dict(os.environ, {"RESEARCH_LLM_BACKEND": "unknown"}):
            with self.assertRaises(ValueError):
                dispatch("Hypothesis")

    @patch("research_lab.local_agents.urlopen", side_effect=OSError("no server"))
    def test_no_cloud_fallback(self, _):
        with self.assertRaisesRegex(RuntimeError, "Local Ollama unavailable"):
            chat("system", "user")

    def test_empty_question(self):
        with self.assertRaises(ValueError):
            research_proposal(" ")


if __name__ == "__main__":
    unittest.main()
