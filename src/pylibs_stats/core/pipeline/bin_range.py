"""Registry of the methods that choose a 1D histogram's bin range.

The range method sets the bounds a feature's values are binned over, so it
decides what every bin-dependent metric (the entropies, the counts, the mode,
the counts-Gini) is computed from. Until 1.2.0 it was the `window="skew"|
"full"` argument of `compute_distribution_1d`, with its constants written
into the function body -- which meant a stored metric value could not say
what range produced it, and the paper's simulation study had nowhere to add
the alternatives it needs to compare against.

Each method is a `BinRangeSpec`: a name users type, a version, the constants
that set its bounds, and the function. `bin_range_hash(spec)` digests the
first three, and that hash enters the identity of every metric flagged
`depends_on_range` (see `pipeline.metrics`), so changing a method -- or its
constants -- marks exactly those metrics stale and leaves `Mean` alone.

**Adding a method:** write a `_*_fence` function returning the raw
(lower, upper) fence, register it through `_spec` with its constants as
keyword arguments, and that is all -- `resolve_bin_range` owns the shared
narrowing, and the hash picks the constants up automatically.

**Version bump rule:** bump a spec's `version` whenever its bounds can change
for the same input -- a changed formula, a changed constant, a changed
degenerate-case convention. A rename is not a bump (and needs an alias). The
version is stored and compared, so a bump reprocesses; a silent change does
not, which is the failure this module exists to prevent.

INVARIANT: a spec's `params` and the keywords baked into its `func` are the
same dict, checked at import by `_validate_registry`. They are what the hash
claims produced the bounds; if they could drift apart the hash would describe
constants that never ran.

INVARIANT: `skewness_adaptive` version 1 reproduces 1.1.0's `window="skew"`
bit for bit, and `full` reproduces `window="full"`. Every stored value in
every existing project depends on it; `tests/unit/test_distributions.py`
pins it and the golden fixture checks it across a real dataset.
"""

import functools
import json
import math
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from pylibs_stats.core.exceptions import DistributionError
from pylibs_stats.core.hashing import content_hash

# The single source of truth for the histogram resolution. Lives here rather
# than in `distributions.py` because it is half of a bin-dependent metric's
# identity -- the range method is the other half.
DEFAULT_N_BINS = 150
DEFAULT_BIN_RANGE_METHOD = "skewness_adaptive"

# What 1.1.0's `window=` keyword maps to. Kept working for one minor version.
WINDOW_ALIASES = {"skew": "skewness_adaptive", "full": "full"}


@dataclass(frozen=True)
class BinRangeSpec:
    """One registered way of choosing a bin range."""

    name: str
    version: int
    params: dict[str, Any]
    func: Callable[[np.ndarray], tuple[float, float]]


@dataclass(frozen=True)
class BinningIdentity:
    """Everything about the binning that a metric's value can depend on.

    Passed to `metrics.metric_identity_hash`, which folds in only the parts a
    given metric actually depends on -- `Mean`'s hash moves with neither.
    """

    n_bins: int = DEFAULT_N_BINS
    bin_range: "BinRangeSpec" = field(
        default_factory=lambda: BIN_RANGE_METHODS[DEFAULT_BIN_RANGE_METHOD]
    )


def quantile_skewness(values: np.ndarray) -> float:
    """Robust skewness measure in `[-1, 1]` -- `((P90-P50) - (P50-P10)) /
    (P90-P10)`: 0 for a symmetric distribution, positive for right-skew,
    negative for left-skew. Cheap (percentiles only, O(n log n)) and free of
    the medcouple's tricky tie-handling at the median, at the cost of being a
    somewhat coarser measure (only P10/P50/P90, not every pairwise
    comparison). `0.0` for a degenerate `P90 == P10` (effectively constant
    data) or an empty `values`."""
    if values.size == 0:
        return 0.0
    p10, p50, p90 = np.percentile(values, [10.0, 50.0, 90.0])
    spread = p90 - p10
    if spread == 0:
        return 0.0
    return float(((p90 - p50) - (p50 - p10)) / spread)


def _skewness_adaptive_fence(
    values: np.ndarray, *, whisker: float = 1.5, lower_coeff: float = 4.0, upper_coeff: float = 3.0
) -> tuple[float, float]:
    """Hubert & Vandervieren-style exponential fence with `quantile_skewness`
    (`sk`) in place of the medcouple:

    - `sk >= 0` (right-skewed): `lower = Q1 - whisker*e^(-4*sk)*IQR`,
      `upper = Q3 + whisker*e^(3*sk)*IQR`
    - `sk < 0` (left-skewed): the two coefficients swap.

    The fence on the distribution's skewed side widens exponentially with the
    skew magnitude while the other narrows; `sk == 0` collapses to the plain
    symmetric Tukey fence. Far less sensitive to a skewed tail or a handful of
    extreme outliers than a mean +/- n*std window.

    The arithmetic order is load-bearing: this is 1.1.0's `skew_adjusted_bounds`
    expression unchanged, and floating-point addition is not associative, so
    rearranging it would move stored values in the last bits.
    """
    return _exponential_fence(values, quantile_skewness(values), whisker, lower_coeff, upper_coeff)


def _full_fence(values: np.ndarray) -> tuple[float, float]:
    """No fence at all: the data's own min..max after narrowing.

    For a quantity whose range is meaningful rather than estimated and whose
    rare extremes are the point.
    """
    return -math.inf, math.inf


def _medcouple_split(values: np.ndarray) -> tuple[np.ndarray, np.ndarray, int]:
    """`z` split at the median into the descending non-negative and
    non-positive halves, plus how many entries are exactly zero."""
    z = np.sort(values - np.median(values))[::-1]
    return z[z >= 0.0], z[z <= 0.0], int(np.sum(z == 0.0))


def _medcouple_count_greater(
    t: float, zplus_pos: np.ndarray, zminus_asc: np.ndarray, q: int, zero_rows: np.ndarray
) -> int:
    """How many kernel entries exceed `t`, without building the kernel.

    For a > 0 the kernel is monotone in b, so `H > t` rearranges to
    `b > a(t-1)/(1+t)` and one `searchsorted` counts a whole row. The a == 0
    rows are the tie block and are counted from their own signum pattern.
    """
    if t < -1.0:  # the kernel is bounded by [-1, 1]: everything qualifies
        return zplus_pos.size * q + zero_rows.size * q
    if 1.0 + t <= 0.0:
        # t == -1 exactly: every entry of an a > 0 row exceeds it, since
        # H > -1 <=> 2a > 0, but in the tie block only the +1s and the
        # single 0 of each row do.
        return zplus_pos.size * q + int((zero_rows + 1).sum())
    count = 0
    if zplus_pos.size:
        thresholds = zplus_pos * ((t - 1.0) / (1.0 + t))
        count = int((q - np.searchsorted(zminus_asc, thresholds, side="right")).sum())
    if zero_rows.size:
        count += int(zero_rows.sum() if t >= 0.0 else (zero_rows + 1).sum())
    return count


def _medcouple_smallest_greater(
    t: float,
    zplus_pos: np.ndarray,
    zminus_asc: np.ndarray,
    zminus: np.ndarray,
    q: int,
    zero_rows: np.ndarray,
) -> float:
    """The smallest kernel entry still above `t`.

    The bisection below leaves `lo < answer <= hi`, so the rank-th largest
    value is the smallest entry still above `lo` -- not the largest at or
    below it, which is the easy mistake and silently returns a neighbouring
    kernel value.
    """
    best = math.inf
    if zplus_pos.size:
        if 1.0 + t > 0.0:
            thresholds = zplus_pos * ((t - 1.0) / (1.0 + t))
            above = q - np.searchsorted(zminus_asc, thresholds, side="right")
            selected = above > 0
            if np.any(selected):
                a = zplus_pos[selected]
                b = zminus[above[selected] - 1]
                best = min(best, float(((a + b) / (a - b)).min()))
        else:
            a, b = zplus_pos, zminus[q - 1]
            best = min(best, float(((a + b) / (a - b)).min()))
    if zero_rows.size:
        widest = int(zero_rows.max())
        present = [1.0] * int(widest > 0) + [0.0] + [-1.0] * int(q - widest - 1 > 0)
        above_t = [value for value in present if value > t]
        if above_t:
            best = min(best, min(above_t))
    return best


def medcouple(values: np.ndarray) -> float:
    """Medcouple: a robust skewness measure in `[-1, 1]`, 0 for a symmetric
    sample. Brys, Hubert & Struyf (2004), *J. Comput. Graph. Stat.* 13(4)
    996-1017.

    It is the median of the kernel `H(i, j) = (z+_i + z-_j) / (z+_i - z-_j)`
    over the non-negative and non-positive halves of the median-centred
    sample, with a signum tie rule where both are zero. Computing that
    kernel costs O(n^2) in both time and memory, which is unusable at the
    scan counts here (861 per acquisition, and `api.compute_distribution`
    is meant for whole simulated datasets).

    Instead the kernel is never built. It is non-increasing along both axes,
    so the number of entries above a threshold follows in closed form from
    one `searchsorted` per row, and the median is found by bisecting that
    count -- O(n log n) per step, ~100 steps, no allocation beyond the
    sorted halves. A sample of 10^6 takes about two seconds.

    Degenerate input returns 0.0, matching `quantile_skewness`: fewer than
    three values, or everything on one side of the median (a constant
    sample).
    """
    finite = np.asarray(values, dtype=np.float64)
    if finite.size < 3:
        return 0.0
    zplus, zminus, n_zero = _medcouple_split(finite)
    p, q = zplus.size, zminus.size
    if p == 0 or q == 0:
        return 0.0
    zplus_pos = zplus[zplus > 0.0]
    zminus_asc = zminus[::-1].copy()
    # how many +1s each row of the tie block holds; its signum pattern is
    # anti-diagonal, so row r holds max(0, k - 1 - r) of them
    zero_rows = np.maximum(0, n_zero - 1 - np.arange(n_zero)) if n_zero else np.zeros(0, dtype=int)
    total = p * q

    def kth_largest(rank: int) -> float:
        # lo starts below -1 so that an answer of exactly -1 -- every pair on
        # one side of the median, e.g. a two-valued sample -- stays bracketed
        lo, hi = -1.0 - 1e-9, 1.0
        for _ in range(100):
            mid = (lo + hi) / 2.0
            if _medcouple_count_greater(mid, zplus_pos, zminus_asc, q, zero_rows) >= rank:
                lo = mid
            else:
                hi = mid
        return _medcouple_smallest_greater(lo, zplus_pos, zminus_asc, zminus, q, zero_rows)

    if total % 2 == 1:
        return kth_largest((total + 1) // 2)
    return (kth_largest(total // 2) + kth_largest(total // 2 + 1)) / 2.0


def _exponential_fence(
    values: np.ndarray, skew: float, whisker: float, lower_coeff: float, upper_coeff: float
) -> tuple[float, float]:
    """The shared Hubert & Vandervieren fence, given a skewness estimate."""
    q1, q3 = np.percentile(values, [25.0, 75.0])
    iqr = q3 - q1
    if skew >= 0:
        lower_fence = q1 - whisker * math.exp(-lower_coeff * skew) * iqr
        upper_fence = q3 + whisker * math.exp(upper_coeff * skew) * iqr
    else:
        lower_fence = q1 - whisker * math.exp(-upper_coeff * skew) * iqr
        upper_fence = q3 + whisker * math.exp(lower_coeff * skew) * iqr
    return float(lower_fence), float(upper_fence)


def _medcouple_fence(
    values: np.ndarray, *, whisker: float = 1.5, lower_coeff: float = 4.0, upper_coeff: float = 3.0
) -> tuple[float, float]:
    """Hubert & Vandervieren's adjusted boxplot as published: the same
    exponential fence as `skewness_adaptive`, with the medcouple in place of
    the cheaper quantile skewness."""
    return _exponential_fence(values, medcouple(values), whisker, lower_coeff, upper_coeff)


def _tukey_fence(values: np.ndarray, *, whisker: float = 1.5) -> tuple[float, float]:
    """The plain symmetric boxplot fence, Q1 - 1.5*IQR to Q3 + 1.5*IQR.

    No skew adjustment at all -- the baseline the simulation study measures
    the adaptive methods against.
    """
    q1, q3 = np.percentile(values, [25.0, 75.0])
    iqr = q3 - q1
    return float(q1 - whisker * iqr), float(q3 + whisker * iqr)


def _mean_k_std_fence(values: np.ndarray, *, k: float = 8.0, ddof: int = 0) -> tuple[float, float]:
    """mean +/- k*sigma: not robust, and that is the point -- it is what a
    skewed tail or a few extreme outliers does to a window."""
    mean = float(np.mean(values))
    std = float(np.std(values, ddof=ddof))
    return mean - k * std, mean + k * std


def _median_k_mad_fence(
    values: np.ndarray, *, k: float = 8.0, scaled: bool = False
) -> tuple[float, float]:
    """median +/- k*MAD, with the RAW median absolute deviation.

    `scaled=False` is deliberate: the usual 1.4826 factor makes the MAD a
    consistent estimator of sigma for normal data, which would make this a
    second mean_8std rather than a distinct, distribution-free alternative.
    """
    median = float(np.median(values))
    mad = float(np.median(np.abs(values - median)))
    if scaled:
        mad *= 1.4826
    return median - k * mad, median + k * mad


def _spec(
    name: str, version: int, fence: Callable[..., tuple[float, float]], **params: Any
) -> BinRangeSpec:
    """Register one method, binding `params` into `fence` and recording the
    same dict as what the hash describes (see this module's INVARIANT)."""
    return BinRangeSpec(
        name=name,
        version=version,
        params=params,
        func=functools.partial(fence, **params),
    )


BIN_RANGE_METHODS: dict[str, BinRangeSpec] = {
    spec.name: spec
    for spec in (
        _spec(
            "skewness_adaptive",
            1,
            _skewness_adaptive_fence,
            whisker=1.5,
            lower_coeff=4.0,
            upper_coeff=3.0,
        ),
        _spec(
            "medcouple",
            1,
            _medcouple_fence,
            whisker=1.5,
            lower_coeff=4.0,
            upper_coeff=3.0,
        ),
        _spec("tukey", 1, _tukey_fence, whisker=1.5),
        _spec("mean_8std", 1, _mean_k_std_fence, k=8.0, ddof=0),
        _spec("median_8std", 1, _median_k_mad_fence, k=8.0, scaled=False),
        _spec("full", 1, _full_fence),
    )
}


def _validate_registry() -> None:
    """Fail at import, not at hash time, if a spec cannot describe itself."""
    for name, spec in BIN_RANGE_METHODS.items():
        if name != spec.name:
            raise DistributionError(
                f"bin range method registered as {name!r} but named {spec.name!r}"
            )
        keywords = getattr(spec.func, "keywords", None)
        if keywords is None or dict(keywords) != spec.params:
            raise DistributionError(
                f"bin range method {name!r} hashes params {spec.params!r} but its function "
                f"was bound with {keywords!r} -- the hash would describe constants that "
                "never ran"
            )
        json.dumps(spec.params, sort_keys=True)  # raises TypeError if unhashable-by-JSON


_validate_registry()


def get_bin_range_spec(name: str) -> BinRangeSpec:
    """Look a method up by the name a user types, resolving 1.1.0's
    `window=` spellings. Unknown names raise, listing what is registered."""
    resolved = WINDOW_ALIASES.get(name, name)
    spec = BIN_RANGE_METHODS.get(resolved)
    if spec is None:
        raise DistributionError(
            f"Unknown bin range method {name!r}. Registered: "
            f"{', '.join(sorted(BIN_RANGE_METHODS))}."
        )
    return spec


def resolve_bin_range(values: np.ndarray, spec: BinRangeSpec) -> tuple[float, float]:
    """The bounds `values` are binned over under `spec`.

    The fence is narrowed to the real data min/max *within* it -- matplotlib's
    own boxplot-whisker convention, where a whisker only ever reaches a real
    data point, never the bare formula's value. One consequence worth keeping:
    a non-negative feature can never get a negative lower bound, since no real
    data point is negative. Empty input returns `(0.0, 0.0)` rather than
    raising, matching `metrics.mean`/`std`'s own empty-input convention, and
    a fence that contains no data at all falls back to the full range.
    """
    if values.size == 0:
        return 0.0, 0.0
    lower_fence, upper_fence = spec.func(values)
    within = values[(values >= lower_fence) & (values <= upper_fence)]
    if within.size == 0:
        return float(values.min()), float(values.max())
    return float(within.min()), float(within.max())


def bin_range_hash(spec: BinRangeSpec) -> str:
    """Identity of a range method: its name, version and constants.

    The function itself is deliberately not hashed -- a digest of bytecode
    would change on every unrelated refactor. Catching a changed formula is
    what `version` is for, and the bump rule in this module's docstring.
    """
    return content_hash({"name": spec.name, "version": spec.version, "params": spec.params})


def skew_adjusted_bounds(values: np.ndarray, whisker: float = 1.5) -> tuple[float, float]:
    """1.1.0's entry point, kept for callers that pass an explicit `whisker`.

    `whisker=1.5` goes through the registered spec; any other value builds a
    one-off spec, which has no registered name and so cannot be stamped on a
    stored result. Nothing in the package passes one.
    """
    if whisker == 1.5:
        return resolve_bin_range(values, BIN_RANGE_METHODS["skewness_adaptive"])
    return resolve_bin_range(
        values, _spec("skewness_adaptive", 1, _skewness_adaptive_fence, whisker=whisker)
    )
