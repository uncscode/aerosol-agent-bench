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


def assignment(key, seed):
    bank, index = module(key)
    problem, inputs, answers = bank.build(index, seed)
    return {
        "title": bank.TITLES[index],
        "question": problem,
        "inputs": inputs,
        "outputs": sorted(answers),
    }, answers


def packets(seed):
    # Rotate order within each group of five. Both models and every condition
    # see the same ordering. Origin does not determine eligibility.
    rng = Random(seed)
    blocks = {}
    for i in range(5):
        keys = list(IDS[i * 10 : (i + 1) * 10])
        rng.shuffle(keys)
        blocks[str(i + 1)] = {key: rng.sample(range(2**50), 2) for key in keys}
    return blocks


def matrix(seed):
    blocks = packets(seed)
    return {
        f"{model}-{arm}-{block}": {
            "model": model,
            "arm": arm,
            "block": block,
            "problems": problems,
        }
        for model in TARGETS
        for arm in ARMS
        for block, problems in blocks.items()
    }


def packet(run, i):
    rows, truth = {}, {}
    for key, seeds in run["problems"].items():
        rows[key], truth[key] = assignment(key, seeds[i])
    return rows, truth
