#!/usr/bin/env python3
"""make all: call run() of every pipeline module in order. Each run() takes no arguments, reads its inputs from
stage files and writes its outputs through core.io (DECISIONS.md, 2026-11-27 18:30).

`python -m scripts.run_all --steps detect,match` runs only the named steps, in the order given (#430).
"""

import argparse
import importlib

STEPS = [
    "reference",
    "coverage",
    "validate.injection",  # validate/pboat_training, which detect fits p_boat on (#430)
    "detect",
    "match",
    "aggregate",
    "forecast",
    "detectors",
    "fuse",
    "patrol",
    "export",
]


def parse(argv: list[str]) -> list[str]:
    """The steps to run: all of STEPS, or the comma-separated --steps (each must be in STEPS)."""
    ap = argparse.ArgumentParser(prog="python -m scripts.run_all")
    ap.add_argument("--steps", help=f"comma-separated, from: {','.join(STEPS)}")
    steps = ap.parse_args(argv).steps
    if steps is None:
        return STEPS
    names = [s.strip() for s in steps.split(",") if s.strip()]
    if unknown := [s for s in names if s not in STEPS]:
        ap.error(f"unknown step(s) {unknown}; known: {','.join(STEPS)}")
    return names


def main(steps: list[str] = STEPS) -> None:
    for name in steps:
        mod = importlib.import_module(name)
        if not hasattr(mod, "run"):
            raise SystemExit(
                f"make all: module {name!r} has no run() yet (its stub issue defines it)"
            )
        print(f"== {name}.run()", flush=True)
        mod.run()


if __name__ == "__main__":
    import sys

    main(parse(sys.argv[1:]))
