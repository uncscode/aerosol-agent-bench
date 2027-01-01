# AeroAgentBench

Use the repository's `.venv/bin/python` for task development, local submissions,
and judging. Install the locked environment with `uv sync --locked --python 3.12`.
Keep the configured interpreter when changing working directories. Use the
workstation's dev-run wrapper where available, including for submitted scripts.

Local mode requires trusted code. For Docker plans use the pinned image
for submissions and replays as described in docs/docker.md. Native T3 tools
retain host access. Keep private cases, answers, reports and traces out of Git
and public CI. Use only public fixtures in tests.
