"""All 50 problems are crossed with every condition, independent of provenance."""

from importlib import import_module
from random import Random

from comparison.pilot import ARMS
from studies import TARGETS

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


def matrix(seed, *, multistep=False, astra_only=False):
    blocks = packets(seed)
    return {
        f"{model}-{arm}-{block}": {
            "multistep": multistep,
            "model": model,
            "arm": arm,
            "block": block,
            "problems": problems,
        }
        for model in (("astra",) if astra_only else TARGETS)
        for arm in ARMS
        for block, problems in blocks.items()
    }


def packet(run, i):
    rows, truth = {}, {}
    for key, seeds in run["problems"].items():
        rows[key], truth[key] = assignment(key, seeds[i], multistep=run["multistep"])
    return rows, truth
