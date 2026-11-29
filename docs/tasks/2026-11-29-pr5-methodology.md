# PR #5 methodology correction

Review: https://github.com/FrankieC323/real-time-llm/pull/5#issuecomment-7264545913

The v1 optimize=True einsum trials included path selection and output allocation.
They compare those API calls; the old "kernel only" label was misleading. The
existing v1 protocol definition and raw evidence remain unchanged for provenance.
Old verdicts apply only to the measured API-call protocol, not to algorithms in
general. The 512x512 clean-run result remains inconclusive.

Active protocol/baseline v2 has new implementation IDs and an explicit API-call
timing label. It adds three independent timing batches with three warmups/method
per batch, seeded starting order and alternating trials. Repeats are per batch;
all raw samples and trial order are retained. A separately versioned preplanned
einsum candidate measures explicit path creation outside its API trials, while
its validation/dispatch/allocation costs remain included. Batch speed ratios and
the observed range are descriptive, not confidence intervals or general claims.

New campaigns persist the active baseline ID, preventing resuming v1 campaigns
under v2 semantics. Existing baseline rows are preserved. Changed files:
experiments.py, director.py, CLI default, reports.py, director tests and guide.

Validation: **47 tests passed in 15.972s**, Windows/Python 3.12.7, including real
Windows cleanup/locking, v1 definition preservation, rejecting incomplete
replication and explicit preplanning outside the timed trials. No new performance
measurements are claimed by this correction; v1 evidence was not modified.

Next: Issue #6, on a separate branch, records actual hardware and reproducible
CPU/CUDA measurements. Original Qwen source/prompts/accuracy criteria are still
needed to reconstruct the historical workflow. No six-hour speedup comparison is
valid without them. Both PRs remain draft; no paid API or generated execution.
