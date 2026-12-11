"""Timing sanity check for `pipeline.bin_range.medcouple`.

    python benchmarks/medcouple_timing.py [--n 1000000] [--budget 10]

Not a pytest: the suite runs on every commit and must stay fast, and this
answers a different question anyway -- not "is the value right" (that is
`tests/unit/test_distributions.py`, against a naive O(n^2) reference) but
"is the fast algorithm still fast". The naive definition builds an n x n
kernel, so at n = 10^6 it would need about 8 TB and is not a fallback that
could be quietly reintroduced without anyone noticing the value.

Exits non-zero if the budget is exceeded, so it can be wired into CI later
if the cost ever becomes a concern.
"""

from __future__ import annotations

import argparse
import statistics
import sys
import time

import numpy as np

from pylibs_stats.core.pipeline.bin_range import medcouple


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n", type=int, default=1_000_000)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--budget", type=float, default=10.0, help="seconds, median of repeats")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    rng = np.random.default_rng(args.seed)
    # lognormal, not uniform: a skewed sample is the case the medcouple is
    # for, and it exercises the bisection over a wider kernel range
    values = rng.lognormal(0.0, 1.0, args.n)

    timings = []
    for _ in range(args.repeats):
        start = time.perf_counter()
        result = medcouple(values)
        timings.append(time.perf_counter() - start)

    median = statistics.median(timings)
    print(f"medcouple(n={args.n:,}) = {result:.8f}")
    print(f"  median {median:.2f} s over {args.repeats} repeat(s) (budget {args.budget:.1f} s)")
    if median > args.budget:
        print("  OVER BUDGET", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
