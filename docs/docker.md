# Disposable workspaces for the 50-problem comparison

Use a fresh container from a pinned local image for every attempt, submission
and replay. The host prepares the plan, holds the answer keys and runs the
judge. The model can see its task, its visible input and its own tool output.
Keep plans, reports, submissions, answers and traces outside Git and public CI.

## Choose the execution boundary

| Mode | Participant tools | Submitted code and both replays |
| --- | --- | --- |
| `--docker --chat-model MODEL` | Only a shell in the attempt container through the text adapter | Separate fresh containers |
| `--docker` with a trusted T3 participant | Host T3 tools retain their normal permissions | Separate fresh containers |
| Existing local mode | Host T3 tools | Host Python |

T3 can coordinate either Docker workflow. A T3 worktree or fresh thread
leaves host tools available. Use the text adapter to restrict model commands
to Docker. A provider still receives the task and command feedback via the
host client. Choose an approved endpoint for that data. Neither the Docker
socket nor provider credentials are passed to the participant. The host,
Docker daemon, installed dependencies, provider and reviewer workflow remain
trusted. Docker shares the host kernel. These checks do not certify hostile
multi-tenant isolation or the truth of a script's self-reported evidence.

## Build and verify once

Use a local Linux x86-64 Docker Engine on the default socket, BuildKit,
uv and CPython 3.12.12. Use the same checkout for a study's whole lifetime.
On this workstation run each heavy job through dev-run.

```bash
dev-run status
dev-run heavy -- uv sync --locked --python 3.12.12
dev-run heavy -- .venv/bin/python -m isolation.images
dev-run heavy -- .venv/bin/python -m isolation.qualify
dev-run heavy -- env AAB_TEST_DOCKER=1 .venv/bin/python -m pytest -q tests/test_docker_integration.py
```

The [builder](../isolation/images.py) stages clean dependency trees outside
the repository. The build context contains only the Dockerfile, installed
packages and the public runner. The Python base is pinned by digest.
Particula comes from the version in [uv.lock](../uv.lock). Other runtime
versions come from [the comparison pins](../comparison/packages.txt).
Use `--offline` for cached Python packages or `--arm open` for a single image.
The base image must also be available locally for a disconnected build.

All six images include NumPy and SciPy. Four have exactly one atmospheric
package each, Particula, PySDM, pyrcel or PyPartMC. Open choice has all
four. General Python has none. The builder checks installed versions and
allowed imports before tagging. Qualification exercises the runtime, native
calls, reset and deadline cleanup. The integration test uses scripted replies
and public fixtures, with no provider connection.

The plan records full image IDs. A missing image or a changed tag, recipe,
runner, lock or grading environment stops execution. Preserve images for
active plans. Rebuilding may produce a new ID even with identical versions.
These are version pins, without per-wheel hash verification. Images stay local.

## Run a text-only model

Use a distinct private root per model, the same seed, the same noise level
and the same six image IDs for matched studies. Set `AAB_CHAT_ENDPOINT` to
a full Chat Completions URL, HTTPS or loopback HTTP. If required, supply
`AAB_CHAT_KEY` privately to the agent process. Avoid credentials in URLs.
The plan stores an endpoint digest and the requested model ID. The adapter
requires an exact response model match on every turn and performs no fallback.

```bash
dev-run light -- .venv/bin/python -m problems "$root" prepare "$seed" --docker --chat-model "$model" --noise 0.25
name=chat-general-1
dev-run heavy -- .venv/bin/python -m isolation agent "$root" "$name"
dev-run heavy -- .venv/bin/python -m problems "$root" judge "$name"
```

Preparation creates 30 sessions covering all 50 problems in all six
conditions. Run each name from the plan once. The agent command contacts
the configured endpoint. It accepts one JSON command or a submit action
per turn. Each command starts in `/work`. The session retains files between
commands. A failed attempt retains a terminal record for judging. Investigate
infrastructure failures separately before interpreting scores. Each endpoint
study has its own dashboard. Host T3 and text adapter results measure
different harnesses, even if both report the same model.

## Import a trusted T3 submission

For example, prepare with `--docker --astra-only --multistep`. Give the
participant only its assignment. The paths in TASK.md are container paths.
Have the trusted coordinator place only solution.py and optional report.json
alongside the original files. Record the [T3 timing evidence](../native/README.md)
as usual. The coordinator runs the following commands for that name.

```bash
dev-run heavy -- .venv/bin/python -m isolation submit "$root" "$name"
dev-run heavy -- .venv/bin/python -m problems "$root" judge "$name"
```

For both workflows, complete [method audits, blind reviews and the
dashboard](matrix.md#run-and-grade) as usual. Each execution receipt binds
the image, harness, input, solution, report and results. The host owns these
files. File hashes detect changes and do not authenticate an untrusted host.

## Timing and reset

Installation and qualification finish before timing. A text attempt has
600 seconds through its final response, including container startup,
discovery and probes, with a maximum of 40 turns. After submission the tool
channel closes and the coordinator has five seconds to collect files.
The monitored submission and each replay have separate 60-second limits.
First native call time during the participant turn is unavailable in Docker
mode. Post-turn calls are excluded from that metric.

The [runtime](../isolation/runtime.py) uses an unprivileged user, a read-only
root, no added host mounts, dropped capabilities, no new privileges, one CPU,
3 GiB of memory and 128 processes. Docker's [none network](https://docs.docker.com/engine/network/drivers/none/)
leaves only loopback. Writable [tmpfs](https://docs.docker.com/engine/storage/tmpfs/)
directories hold the workspace and temporary files. Only allowlisted regular
files up to 2 MiB each cross back. Output and execution time are bounded.
Cleanup removes the container on success or failure. Its main process
also expires if the coordinator disappears. Inspect only this benchmark's
containers with `docker ps -a --filter label=aeroagentbench=attempt`.
