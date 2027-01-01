# AeroAgentBench

Use the repository's `.venv/bin/python` for task development, submitted scripts,
and judging. Install the locked environment with `uv sync --locked --python 3.12`.
Keep the configured interpreter when changing working directories. Use the
workstation's dev-run wrapper where available, including for submitted scripts.

This version executes trusted code locally. A Python environment does not
isolate the agent. Keep private cases, answers, reports and traces out of Git
and public CI. Use only public fixtures in tests.
