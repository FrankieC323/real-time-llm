"""Research proposal and critical review via a strictly local Ollama server.

No cloud fallback, arbitrary shell access, or remote URLs are accepted.
"""
from __future__ import annotations

import json
import os
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen
from .resources import exclusive_resource

_LOCAL_ENDPOINT = "http://127.0.0.1:11434/api/chat"
_DEFAULT_MODEL = "qwen2.5-coder:7b"

_RESEARCH_INSTRUCTIONS = (
    "You are a numerical computing research scientist. Propose ONE falsifiable "
    "approach to improve computation in an embedded LLM workload. Specify the "
    "hypothesis, controlled baseline, implementation plan, exact benchmark, "
    "accuracy criteria, confounders, and what result would disprove the idea. "
    "Do not fabricate measurements, citations, or completed tests."
)
_REVIEW_INSTRUCTIONS = (
    "You are a skeptical experimental reviewer. Critique this UNTESTED proposal. "
    "Identify errors, missing controls, numerical risks, and cost/feasibility "
    "concerns. Suggest concrete modifications. Do not claim any code was run."
)


def chat(system: str, user: str, *, timeout: int = 240, response_schema=None) -> str:
    """Return one bounded Ollama response; fail closed if local server is absent."""
    model = os.environ.get("OLLAMA_MODEL", _DEFAULT_MODEL).strip()
    if not model:
        raise ValueError("OLLAMA_MODEL cannot be empty")
    if not 1 <= timeout <= 600:
        raise ValueError("timeout must be between 1 and 600 seconds")
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": user[:20000]},
        ],
        "stream": False,
        "keep_alive": 0,
        "options": {"temperature": 0.2, "num_ctx": 4096, "num_predict": 1400},
    }
    if response_schema is not None:
        payload["format"] = response_schema
    request = Request(
        _LOCAL_ENDPOINT,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with exclusive_resource("gpu"):
            with urlopen(request, timeout=timeout) as response:
                body = json.load(response)
    except (HTTPError, URLError, TimeoutError, OSError) as exc:
        raise RuntimeError(
            "Local Ollama unavailable or request failed; verify Ollama is running "
            f"and the model '{model}' is downloaded"
        ) from exc
    try:
        content = body["message"]["content"]
    except (TypeError, KeyError) as exc:
        raise RuntimeError("Ollama returned an unexpected response") from exc
    if not isinstance(content, str) or not content.strip():
        raise RuntimeError("Ollama returned an empty response")
    return content.strip()


def research_proposal(question: str) -> dict:
    """Generate a proposal and a skeptical second-pass review, not an experiment."""
    if not question.strip():
        raise ValueError("Research question required")
    proposal = chat(_RESEARCH_INSTRUCTIONS, question)
    review = chat(_REVIEW_INSTRUCTIONS, proposal)
    return {
        "question": question,
        "proposal": proposal,
        "review": review,
        "status": "unverified_proposal",
        "backend": "ollama_local",
        "model": os.environ.get("OLLAMA_MODEL", _DEFAULT_MODEL),
    }
