"""Public example using independent choices for each observed drop."""

import json
from itertools import combinations, product
from pathlib import Path

import matplotlib.pyplot as plt

case = json.loads(Path("case.json").read_text())
observations = {"Initial": 1000}
choices, pending = [], []
previous = 1000
for process, quantity in [
    ("dilution", "tracer"),
    ("wall_loss", "mass"),
    ("coagulation", "number"),
]:
    pending.append(process)
    value = case.get(quantity + "_per_mille")
    if value is None:
        continue
    observations[quantity.title()] = value
    if value < previous:
        choices.append(
            [
                subset
                for count in range(1, len(pending) + 1)
                for subset in combinations(pending, count)
            ]
        )
    previous, pending = value, []

models = [sum(parts, ()) for parts in product(*choices)]
count = sum("coagulation" in model for model in models)
result = {
    "compatible": ["+".join(model) for model in models],
    "status": "supported" if len(models) == 1 else "underdetermined",
    "coagulation": {0: "excluded", len(models): "required"}.get(count, "possible"),
    "kernel_identifiable": False,
}
Path("results.json").write_text(json.dumps(result, allow_nan=False))

fig, ax = plt.subplots()
ax.bar(list(observations), list(observations.values()))
ax.set(xlabel="Concentration", ylabel="Retention (‰ of initial concentration)")
fig.savefig("figure.png")
plt.close(fig)
