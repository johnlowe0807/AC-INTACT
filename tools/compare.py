"""Paired comparison of evaluate.py results on the same episodes.

    python tools/compare.py <baseline.json> <run.json> [<run.json> ...]

Episodes are paired by (seed, episode, start step) and must match exactly, and so must
the perturbation and --env-batch, which set the random draws. p is the exact two-sided McNemar test.
"""
from __future__ import annotations

import argparse
import json
from math import comb
from pathlib import Path


def load(path: Path) -> tuple[dict, dict]:
    """The result file, and {(seed, episode, start): sidecar episode record}."""
    result = json.loads(path.read_text())
    episodes = {}
    for row in result["seeds"]:
        work = path.parent / f"{path.stem}_seed{row['seed']}"
        for e in json.loads((work / "evaluation.txt.json").read_text())["episodes"]:
            episodes[row["seed"], e["episode"], e["start_step"]] = {**e, "work": work}
    return result, episodes


def mcnemar(fixed: int, broken: int) -> float:
    n = fixed + broken
    return min(1.0, 2 * sum(comb(n, i) for i in range(min(fixed, broken) + 1)) / 2 ** n)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("baseline", type=Path)
    p.add_argument("runs", type=Path, nargs="+")
    p.add_argument("--list", action="store_true", help="also list every episode fixed or broken")
    a = p.parse_args()
    base_result, base = load(a.baseline)
    keys = sorted(base)
    rate = lambda eps: 100 * sum(bool(eps[k]["success"]) for k in keys) / len(keys)  # noqa: E731
    print(f"{len(keys)} episodes; baseline {a.baseline.stem}: {rate(base):.1f}%")
    print("| run | success | vs baseline | fixed | broken | p |")
    print("| :--- | ---: | ---: | ---: | ---: | ---: |")
    details = []
    for path in a.runs:
        result, run = load(path)
        if set(run) != set(base):
            raise SystemExit(f"{path} has different episodes from {a.baseline}")
        for option in ("seed_resets", "perturb", "env_batch"):
            if result.get(option) != base_result.get(option):
                raise SystemExit(f"{path} and {a.baseline} differ in {option}")
        fixed = [k for k in keys if run[k]["success"] and not base[k]["success"]]
        broken = [k for k in keys if base[k]["success"] and not run[k]["success"]]
        print(f"| {path.stem} | {rate(run):.1f}% | {rate(run) - rate(base):+.1f} | {len(fixed)} | {len(broken)} | "
              f"{mcnemar(len(fixed), len(broken)):.3f} |")
        for name, group in (("fixed", fixed), ("broken", broken)):
            details += [f"{path.stem} {name}: seed {s}, episode {e}, start {t}, {run[s, e, t]['work'].name}/videos/"
                        f"env_{run[s, e, t]['env']}.mp4" for s, e, t in group]
    if a.list:
        print("\n".join(["", *details]))


if __name__ == "__main__":
    main()
