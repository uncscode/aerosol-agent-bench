import argparse
from pathlib import Path
from statistics import mean

from aeroagentbench.evaluation import write_json

from .session import blind, grade, prepare, summarize

parser = argparse.ArgumentParser()
parser.add_argument("root", type=Path)
parser.add_argument("action", choices=["prepare", "judge", "skip", "blind", "summary"])
parser.add_argument("args", nargs="*")
parser.add_argument("--deny", choices=["dilution", "wall"], action="append", default=[])
opt = parser.parse_args()
root = opt.root.resolve()
if opt.action == "prepare":
    phase, level, seed = opt.args
    prepare(root, phase, int(level), int(seed))
elif opt.action == "blind":
    blind(root)
elif opt.action == "summary":
    result = summarize(root, " ".join(opt.args))
    write_json(root / "summary.json", result)
    for model in sorted({r["model"] for r in result["runs"]}):
        rows = [s for r in result["runs"] if r["model"] == model for s in r["cases"]]
        print(
            model,
            len(rows),
            {k: round(mean(s[k] for s in rows), 4) for k in rows[0] if k != "id"},
        )
else:
    for name in opt.args:
        g = grade(root, name, opt.action == "judge", opt.deny)
        print(
            name,
            g["status"],
            g["elapsed_s"],
            g["first_native_s"],
            g["errors"],
            sum(g["repro"].values()),
        )
