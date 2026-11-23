"""Opt-in agent backends; local Ollama is the default and never calls a paid API."""
from __future__ import annotations
import os


def research_proposal(question):
    if not question.strip():
        raise ValueError("Research question required")
    backend = os.getenv("RESEARCH_LLM_BACKEND", "ollama").strip().lower()
    if backend == "ollama":
        from .local_agents import research_proposal as run_local
        return run_local(question)
    if backend != "openai":
        raise ValueError("RESEARCH_LLM_BACKEND must be 'ollama' or 'openai'")
    try:
        from agents import Agent, Runner
    except ImportError as exc:
        raise RuntimeError("Install optional openai-agents package for OpenAI") from exc
    researcher = Agent(
        name="Numerical research scientist",
        instructions="Propose one falsifiable way to speed LLM inference on an 8GB Jetson. Supply baseline, controls, accuracy impact, and benchmark design. Do not invent experimental data or citations.",
    )
    proposal = str(Runner.run_sync(researcher, question, max_turns=4).final_output)
    reviewer = Agent(
        name="Research reviewer",
        instructions="Identify confounders, numerical errors, missing controls and concrete falsification tests. Do not claim any experiment has been performed.",
    )
    review = str(Runner.run_sync(reviewer, proposal, max_turns=4).final_output)
    return {"question": question, "proposal": proposal, "review": review, "status": "unverified_proposal", "backend": "openai"}
