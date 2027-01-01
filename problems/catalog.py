"""All 50 problems are crossed with every condition, independent of provenance."""

from importlib import import_module
from random import Random

from comparison.pilot import ARMS
from studies import TARGETS

MATRIX_TARGETS = {**TARGETS, "opus": "claude-opus-5-6"}
SOURCES = ("particula", "pysdm", "pyrcel", "pypartmc", "general")
IDS = tuple(f"{i:02d}" for i in range(1, 51))


def module(key):
    if key not in IDS:
        raise KeyError(key)
    slot, i = divmod(int(key) - 1, len(SOURCES))
    return import_module(f"problems.{SOURCES[i]}"), slot


def assignment(key, seed, *, multistep=False):
    bank, index = module(key)
    problem, inputs, answers = bank.build(index, seed)
    stages = {}
    if multistep:
        source = bank.__name__.split(".")[-1]
        extend = import_module(f"problems.advanced_{source}").extend
        question, extra, targets = extend(index, seed, inputs, answers)
        if "followup" in inputs or answers.keys() & targets.keys() or not targets:
            raise ValueError(f"Invalid follow-up contract for {key}")
        problem += (
            "\n\nFollow-up experiment (additional inputs under followup)\n" + question
        )
        stages = {"followup_outputs": sorted(targets)}
        inputs = {**inputs, "followup": extra}
        answers = {**answers, **targets}
    return {
        **stages,
        "title": bank.TITLES[index],
        "question": problem,
        "inputs": inputs,
        "outputs": sorted(answers),
    }, answers


def packets(seed):
    # Shuffle the ten questions in each block. Both models and every condition
    # see the same ordering. Origin does not determine eligibility.
    rng = Random(seed)
    blocks = {}
    for i in range(5):
        keys = list(IDS[i * 10 : (i + 1) * 10])
        rng.shuffle(keys)
        blocks[str(i + 1)] = {key: rng.sample(range(2**50), 2) for key in keys}
    return blocks


def matrix(
    seed,
    *,
    multistep=False,
    astra_only=False,
    opus_only=False,
    sigma=None,
    calibration=False,
):
    if opus_only and (astra_only or calibration):
        raise ValueError("Choose one model. Calibration is Astra-only.")
    models = ("opus",) if opus_only else (("astra",) if astra_only else TARGETS)
    blocks = packets(seed)
    if sigma is not None:
        from .discovery import NOISE

        if not (
            (astra_only or opus_only)
            and multistep
            and type(sigma) is float
            and sigma in NOISE
        ):
            raise ValueError(
                "Use a single-model multistep design and a supported log SD"
            )
    if calibration:
        if sigma is None:
            raise ValueError("Calibration requires a noise level")
        # Two disjoint ten-problem samples. Both cover every scientific bank.
        rng = Random(f"calibration:{seed}")
        seeds = {k: v for block in blocks.values() for k, v in block.items()}
        samples = [rng.sample(IDS[i::5], 4) for i in range(5)]
        blocks = {}
        for i in (0, 1):
            keys = [k for sample in samples for k in sample[2 * i : 2 * i + 2]]
            rng.shuffle(keys)
            blocks[str(i + 1)] = {k: seeds[k] for k in keys}
    return {
        f"{model}-{arm}-{block}": {
            **({"sigma": sigma} if sigma is not None else {}),
            "multistep": multistep,
            "model": model,
            "arm": arm,
            "block": block,
            "problems": problems,
        }
        for model in models
        for arm in (("open",) if calibration else ARMS)
        for block, problems in blocks.items()
    }


def packet(run, i):
    rows, truth = {}, {}
    for key, seeds in run["problems"].items():
        rows[key], truth[key] = assignment(key, seeds[i], multistep=run["multistep"])
        if "sigma" in run:
            from .discovery import extend

            inputs, targets = extend(key, seeds[i], truth[key], run["sigma"])
            if targets.keys() & truth[key].keys() or "chamber" in rows[key]["inputs"]:
                raise ValueError("Discovery field collision")
            rows[key]["inputs"]["chamber"] = inputs
            truth[key].update(targets)
            rows[key]["outputs"] = sorted(truth[key])
    return rows, truth
