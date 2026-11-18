"""Bounded proposal and skeptical reviewer agents. They cannot run shell commands."""
def research_proposal(question):
    if not question.strip():
        raise ValueError("Research question required")
    try:
        from agents import Agent, Runner
    except ImportError as e:
        raise RuntimeError("Install optional openai-agents package") from e
    researcher = Agent(
        name="Numerical research scientist",
        instructions="Propose one falsifiable way to speed LLM inference on an 8GB Jetson. Supply baseline, controls, accuracy impact, and benchmark design. Do not invent experimental data or citations."
    )
    proposal = str(Runner.run_sync(researcher, question, max_turns=4).final_output)
    reviewer = Agent(
        name="Independent research reviewer",
        instructions="Identify confounders, numerical errors, missing controls and concrete falsification tests. Do not claim any experiment has been performed."
    )
    review = str(Runner.run_sync(reviewer, proposal, max_turns=4).final_output)
    return {"question": question, "proposal": proposal, "review": review, "status": "unverified_proposal"}
