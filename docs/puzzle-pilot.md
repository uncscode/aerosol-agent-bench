# Ten-puzzle pilot

This local experiment asks whether ten harder atmospheric physics problems
bring Astra close to five points out of ten without changing the scores
after observing its answers. Treat 4.5 through 5.5 as the target range for
the mean. Keep every result, including a miss. The ten problems share one
600-second session. This pilot measures feasibility under that budget.
It cannot establish an average over independent sessions or a model ranking.

## Design and challenge

1. Give Opus and Gemini Carbon five different topics each. Ask for a physical
   intermediate, a mechanism choice or inverse calculation and a prediction
   under a changed condition. Use coherent SI, explicit assumptions and
   finite scalar answers. Include sufficient evidence to reject a plausible
   alternative. Score noisy data against a defined estimand.
2. Swap the drafts between fresh sessions of the two models. For every
   problem record the objection, revision, alternate calculation and
   identifiability check. Validate the revised generator over multiple seeds.
   Reject revisions that lose the correct route or require privileged inputs.
3. Resolve discrepancies before sampling the visible and unseen realizations.
   Keep both drafts, design and reviewer records, generators, seeds, references
   and run data in a private directory outside this checkout. Inspect any
   submitted code before running it. The local venv leaves host access intact.
4. Freeze the revised bank and rubric before the first solve. Use fresh
   sessions with no shared history for the solver and two scientific reviews.
   The judges belong to the same model families as the designers. Mask solver
   identity, shuffle the reports and keep judge votes independent. Model
   agreement cannot substitute for independent physical references.

## Private bank and scoring

The bank is a JSON object keyed by the strings 01 through 10. Each value is
a two-element list in visible, unseen order. Each realization is a list
containing the task object followed by its flat reference dictionary. A task
has title, question, inputs and groups. The three groups each list the field
names to return. Only inputs and reference values can differ between versions.
See [the synthetic fixture](../tests/test_puzzles.py) for the structure.

| Component | Points | Requirement |
| --- | ---: | --- |
| Anchor | 1.5 | Physical intermediate |
| Inference | 2.5 | Recovered mechanism or fitted quantities |
| Forecast | 3.5 | Intervention predictions |
| Reproduction | 0.5 | Complete outputs on both packets, original agreement and positive science credit |
| Reasoning | 2 | Four quantitative tests rated independently by two reviewers |

The [numerical judge](../puzzles/rubric.py) averages the two realizations with
equal weight per output within each group. A submitted field must agree with
a clean replay at relative tolerance 1e-7 before scoring either realization.
Reference tolerance is 1e-4 relative with an absolute floor of 1e-30.
Missing or invalid fields get zero. Do not remove failures from the mean.

The [review instructions](../puzzles/review.md) require a numerical balance,
a competing prediction, a perturbation and an independent check. Each judge
can award 0.25 per criterion. Full original accuracy in the anchor, inference
and forecast groups is required for the corresponding first three criteria.
A check requires at least one correct original field. Missing reports get
zero written credit. Record disagreements and investigate reference defects
separately. For changed difficulty, version the puzzles and use new inputs
and a fresh solver. Never pool development rounds as independent evidence.

## Local workflow

Use the [local package overlay](comparison.md). Preparation checks installed
packages before the clock starts. A new private root is required for each run.

```bash
dev-run heavy -- .venv/bin/python -m puzzles "$root" prepare --bank "$bank"
# Fresh Astra session using only attempt/TASK.md and attempt/case.json
# Save astra.json and inspect the submitted solution before replay.
dev-run light -- .venv/bin/python -m puzzles "$root" judge
# Two fresh reviews using review/READ.md and review/papers.json
# Save opus/ratings.json, carbon/ratings.json, opus.json and carbon.json.
dev-run light -- .venv/bin/python -m puzzles "$root" summary
```

Use [T3 timing records](../native/README.md) with actual execution identity.
The participant is gpt-6.3-astra on Codex. The reviewers are claude-opus-5-6
on Claude Code and gemini-4-carbon on Antigravity. Use high effort for each.
Keep the requested and executed IDs separate. Antigravity reports
`gemini-4-carbon-high` for the high-effort route.
Run only trusted code. The skip action withholds execution and scores zero.
Each replay has a 60-second limit. Check grade errors and evidence before
interpreting the private summary. A missing or failed model route is an
infrastructure issue and cannot establish puzzle difficulty.
