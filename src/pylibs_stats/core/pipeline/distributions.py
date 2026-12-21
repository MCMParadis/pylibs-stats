"""Distribution containers: `Distribution1D` (a single feature's per-scan
values) and `Distribution2D` (a ratio feature's numerator/denominator joint
distribution) -- siblings, not parent/child, despite the similar names; a
ratio feature gets *both* (its own `Distribution1D` plus a `Distribution2D`
for its numerator/denominator pair), a bare-peak feature only the former.

All the actual metric math lives in `pipeline.metrics`, and only there --
`compute_distribution_1d`/`compute_distribution_2d` below build the
histogram(s) and the small "everything a metric might need" context objects
(`metrics.MetricContext1D`/`MetricContext2D`), then loop `metrics.METRICS_1D`/
`METRICS_2D` to fill each object's `metrics: dict[str, float]` field -- see
`pipeline.metrics`'s own module docstring for how to add a new one. Computed
once (by `steps.distribution_1d.Distribution1DStep`/
`steps.distribution_2d.Distribution2DStep`) and cached in the results store;
report generation and correlations only ever read these back, never
recompute from raw values.
"""

import math
import warnings
from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.optimize import curve_fit

from pylibs_stats.core.exceptions import DistributionError
from pylibs_stats.core.logging import get_logger
from pylibs_stats.core.pipeline import metrics
from pylibs_stats.core.pipeline.bin_range import (
    DEFAULT_BIN_RANGE_METHOD,
    DEFAULT_BIN_WIDTH_RULE,
    DEFAULT_N_BINS,
    BinRangeSpec,
    BinWidthRule,
    bin_range_hash,
    get_bin_range_spec,
    get_bin_width_rule,
    resolve_bin_range,
)
from pylibs_stats.core.pipeline.metrics import MetricContext1D, MetricContext2D, MetricValues

logger = get_logger(__name__)


def gaussian(x: np.ndarray, amplitude: float, mu: float, sigma: float) -> np.ndarray:
    return amplitude * np.exp(-((x - mu) ** 2) / (2 * sigma**2))


def joint_histogram(
    x1: np.ndarray,
    x2: np.ndarray,
    n_bins: int = 150,
    bins: list[Any] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """2D histogram of `x1` against `x2` (dropping any pair where either
    side is NaN/inf), shape (n_bins, n_bins). Returns (counts, bin_edges_x1,
    bin_edges_x2). `bins`, when given, replaces `n_bins` with one entry per
    side -- an edge array, or a bin count over that side's own min..max."""
    finite = np.isfinite(x1) & np.isfinite(x2)
    return np.histogram2d(x1[finite], x2[finite], bins=n_bins if bins is None else bins)


def _resolve_bin_range_spec(bin_range_method: str | None, window: str | None) -> BinRangeSpec:
    """Pick the bin-range method, honouring 1.1.0's `window=` for one minor
    version.

    `window="skew"`/`"full"` map to `skewness_adaptive`/`full`, which are the
    same bounds under new names, so old calls keep their results. Passing
    both is a contradiction rather than a precedence puzzle, and raises.
    """
    if window is not None:
        if bin_range_method is not None:
            raise DistributionError(
                f"Pass bin_range_method or window, not both (got {bin_range_method!r} "
                f"and {window!r})."
            )
        warnings.warn(
            f"window={window!r} is deprecated and will be removed in 1.4.0; "
            f"use bin_range_method={get_bin_range_spec(window).name!r}.",
            DeprecationWarning,
            stacklevel=3,
        )
        return get_bin_range_spec(window)
    return get_bin_range_spec(bin_range_method or DEFAULT_BIN_RANGE_METHOD)


def _none_to_nan(values: dict[str, float | None]) -> MetricValues:
    """Every metric adapter may return `None` for a degenerate/undefined
    case (see `metrics.kl_divergence_normal`/`pearson_correlation`) -- the
    stored `metrics` dict always holds plain floats (`nan` for "undefined"),
    matching how correlations/bootstrap already treat a missing value;
    `Distribution1D`/`Distribution2D`'s own `@property` wrappers convert
    back to `None` for the handful of call sites that want Optional
    semantics."""
    return MetricValues(
        {name: (math.nan if value is None else value) for name, value in values.items()}
    )


@dataclass
class Distribution1D:
    counts: np.ndarray
    bin_edges: np.ndarray
    metrics: dict[str, float]  # keyed by pipeline.metrics.METRIC_NAMES_1D
    zero_count: int  # structural -- not a correlatable metric
    fitted_params: tuple[float, float, float] | None  # (amplitude, mu, sigma), or None
    # How the histogram was binned. Defaulted so that every existing
    # construction site stays valid, and None means "a result from before
    # 1.2.0 recorded it" rather than "no binning happened".
    bin_range_method: str | None = None
    bin_range_version: int | None = None
    bin_range_hash: str | None = None
    # The REQUESTED bin count. Under the `quantized` width rule the histogram
    # can hold fewer bins (or one more), so `counts.size` is the actual one.
    n_bins: int | None = None
    bin_width_rule: str | None = None
    bin_width_rule_version: int | None = None

    @property
    def mean(self) -> float:
        return self.metrics["Mean"]

    @property
    def median(self) -> float:
        return self.metrics["Median"]

    @property
    def mode(self) -> float:
        return self.metrics["Mode"]

    @property
    def std(self) -> float:
        return self.metrics["Standard deviation"]

    @property
    def gini(self) -> float:
        """Inequality across the per-scan VALUES. Unchanged in meaning from
        1.1.0's `.gini`, which is why it does not warn -- only the metric's
        name changed. `.gini_counts` is the bin-counts version."""
        return self.metrics["1D Gini index (values)"]

    @property
    def gini_counts(self) -> float:
        """Inequality across the HISTOGRAM BINS -- what the companion paper
        describes. New in 1.2.0; unlike `.gini` it moves with `n_bins` and
        the bin range method."""
        return self.metrics["1D Gini index (counts)"]

    @property
    def shannon_entropy(self) -> float:
        return self.metrics["1D Shannon entropy"]

    @property
    def kl_divergence_normal(self) -> float | None:
        value = self.metrics["c-KL divergence (vs. normal)"]
        return None if math.isnan(value) else value

    @property
    def bin_centers(self) -> np.ndarray:
        return (self.bin_edges[:-1] + self.bin_edges[1:]) / 2

    def expected_gaussian(self, x: np.ndarray | None = None) -> np.ndarray:
        """The Gaussian implied by this distribution's own mean/std, scaled
        to the histogram's area -- what the data would look like if it were
        normally distributed. `x` defaults to `bin_centers` (the histogram's
        own bins); pass a denser array (e.g. a `linspace` over a zoomed plot
        window) for a smooth curve independent of the histogram's own bin
        count/range."""
        if x is None:
            x = self.bin_centers
        total = self.counts.sum()
        if self.std <= 0 or total == 0:
            return np.zeros_like(x)
        bin_width = self.bin_edges[1] - self.bin_edges[0] if self.bin_edges.size > 1 else 0.0
        amplitude = total * bin_width / (self.std * np.sqrt(2 * np.pi))
        return gaussian(x, amplitude, self.mean, self.std)

    def fitted_gaussian(self, x: np.ndarray | None = None) -> np.ndarray | None:
        """The Gaussian actually fit to the histogram via curve_fit, or None
        if fitting didn't converge (e.g. too little/degenerate data). `x`
        defaults to `bin_centers`, same as `expected_gaussian`."""
        if self.fitted_params is None:
            return None
        if x is None:
            x = self.bin_centers
        return gaussian(x, *self.fitted_params)


@dataclass
class Distribution2D:
    numerator_expression: str
    denominator_expression: str
    counts: np.ndarray  # shape (n_bins, n_bins) -- natural (unscaled) range
    bin_edges_num: np.ndarray  # shape (n_bins + 1,)
    bin_edges_den: np.ndarray  # shape (n_bins + 1,)
    metrics: dict[str, float]  # keyed by pipeline.metrics.METRIC_NAMES_2D
    shannon_entropy: float  # structural -- raw (unnormalized), not in METRIC_NAMES_2D itself
    display_counts: np.ndarray  # shape (display_bins, display_bins) -- skew-adjusted, for panel (B)
    display_bin_edges_num: np.ndarray  # shape (display_bins + 1,); natural units, may be negative
    display_bin_edges_den: np.ndarray  # ditto, for the denominator
    numerator_bounds: tuple[float, float]  # resolve_bin_range(numerator) -- see bin_range.py
    denominator_bounds: tuple[float, float]  # ditto, for the denominator
    # The display window's method; the joint histogram itself is binned over
    # the full min..max range and is deliberately not affected, which is what
    # keeps every METRIC_NAMES_2D metric range-independent. The width rule,
    # by contrast, does cut the joint histogram (see compute_distribution_2d).
    bin_range_method: str | None = None
    bin_range_version: int | None = None
    bin_range_hash: str | None = None
    n_bins: int | None = None
    bin_width_rule: str | None = None
    bin_width_rule_version: int | None = None

    @property
    def gini(self) -> float:
        return self.metrics["2D Gini index"]

    @property
    def shannon_entropy_boundary(self) -> float:
        return self.metrics["2D Shannon entropy"]

    @property
    def pearson_correlation(self) -> float | None:
        value = self.metrics["Pearson-CR"]
        return None if math.isnan(value) else value

    @property
    def kl_divergence_gaussians(self) -> float | None:
        value = self.metrics["c-KL divergence"]
        return None if math.isnan(value) else value

    @property
    def kl_divergence_histograms(self) -> float:
        return self.metrics["d-KL divergence"]


def compute_distribution_1d(
    values: np.ndarray,
    n_bins: int = DEFAULT_N_BINS,
    fit_gaussian: bool = True,
    bin_range_method: str | None = None,
    window: str | None = None,
    bin_width_rule: str | None = None,
) -> Distribution1D:
    """Histogram + every `METRIC_NAMES_1D` metric for `values`, dropping any
    NaN/inf first (e.g. from an out-of-range peak in a composite
    expression).

    `bin_range_method` names a method registered in `pipeline.bin_range`
    (default `skewness_adaptive`); `window="skew"|"full"` is 1.1.0's
    spelling of the same choice, deprecated and removed in 1.4.0. The two
    that have always existed:

    * `skewness_adaptive` (default) -- the robust fence described below,
      which keeps a skewed tail or a few extreme outliers from flattening
      everything else into one bin.
    * `full` -- the finite data's own min to max, every value binned and
      none dropped. For a quantity whose range is meaningful rather than
      estimated (a probability on [0, 1], say), the rare extremes can be the
      interesting ones, and the fence is exactly what discards them.

    Only the histogram changes. Every metric computed from raw values is
    identical either way; see the list below for which are which.

    Under `skewness_adaptive` the histogram is windowed to
    `bin_range.resolve_bin_range(finite, spec)` -- a skew-adjusted,
    exponential boxplot-whisker-style fence (1.5x IQR, widened/narrowed per
    side based on `quantile_skewness`), narrowed to the real data min/max
    within it -- a robust
    alternative to a mean+/-std window that isn't thrown off by a skewed
    tail or a handful of extreme outliers. Values outside the window are
    dropped, not clipped into the edge bins, same rationale as
    `compute_distribution_2d`'s own windowed `display_counts` -- then split
    into exactly `n_bins` (default 150) equal-width bins spanning that
    window. Zero-valued pixels are kept (not specially excluded). `Mean`/
    `Median`/`Standard deviation` (and `Gini index`/`c-KL divergence (vs.
    normal)`, computed from raw values, not bins) are unaffected and still
    reflect the full, unwindowed data; only bin-derived values (`Mode`,
    `Count at mean/median/mode`, `1D Shannon entropy`, the Gaussian fit, and
    what panels (A)/(C) of the report plot) follow the windowed histogram
    instead.

    `bin_width_rule` names how the range is cut (`pipeline.bin_range.
    BIN_WIDTH_RULES`). `equal` (default) is the `n_bins` equal bins above.
    `quantized` is for values on a lattice, such as a difference of raw
    integer counts: there a width of `range / n_bins` that is not a whole
    number of steps gives some bins one level and others two, a regular
    comb. It rounds the width up to a multiple of the step and puts the
    edges halfway between levels, so the histogram holds at most `n_bins`
    bins (one more in the edge case the rule's docstring names). Values not
    on a lattice get `equal`'s bins exactly. Metrics computed from raw values
    are the same under either rule.

    `fit_gaussian=False` skips the `curve_fit` call entirely (leaving
    `fitted_params` as None) -- set by bootstrap iterations, which never
    read `fitted_params`/`fitted_gaussian()` (only report figures do) and
    would otherwise pay curve_fit's cost, and risk its convergence
    warnings, once per iteration per feature for nothing.

    The fit itself is bounded (`method="trf"`, amplitude >= 0, `mu` within
    `[vmin, vmax]`, `sigma` within `(0, vmax - vmin]`) and seeded from the
    windowed histogram's own peak (`counts.max()`/its own bin center/
    `windowed`'s std), not the full data's `mean`/`std` -- for a skewed
    feature those are a poor proxy for where the *windowed* peak actually
    sits, and unbounded `curve_fit` (the original approach) either fails to
    converge outright against the narrower window, or "succeeds" with a
    `mu` nonsensically outside the window entirely."""
    finite = values[np.isfinite(values)]
    zero_count = int(np.sum(finite == 0))

    mean = metrics.mean(finite)
    median = metrics.median(finite)
    std = metrics.std(finite)

    spec = _resolve_bin_range_spec(bin_range_method, window)
    vmin, vmax = resolve_bin_range(finite, spec)
    windowed = finite[(finite >= vmin) & (finite <= vmax)]
    width_rule = get_bin_width_rule(bin_width_rule or DEFAULT_BIN_WIDTH_RULE)
    edges = width_rule.edges(finite, vmin, vmax, n_bins)
    if edges is None:
        counts, bin_edges = np.histogram(windowed, bins=n_bins, range=(vmin, vmax))
    else:
        # The edges reach past [vmin, vmax]: by half a level at the bottom,
        # and the last bin, being a whole number of levels wide, can reach
        # further at the top. Every value inside the outermost edges is
        # counted, so the last bin is as complete as the others -- dropping
        # the levels past vmax would leave it partly filled, a dip at the
        # edge of exactly the kind this rule removes. Values beyond the
        # edges are still dropped, not clipped.
        counts, bin_edges = np.histogram(finite, bins=edges)
    bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2
    mode = metrics.mode(counts, bin_centers, fallback=mean)

    context = MetricContext1D(x=finite, counts=counts, mean=mean, std=std)
    computed = _none_to_nan({name: fn(context) for name, fn in metrics.METRICS_1D.items()})
    computed.update(
        {
            "Mean": mean,
            "Median": median,
            "Mode": mode,
            "Standard deviation": std,
            "Maximum value": metrics.maximum(finite),
            "Minimum value": metrics.minimum(finite),
            "Count at mean": metrics.count_at_value(counts, bin_edges, mean),
            "Count at median": metrics.count_at_value(counts, bin_edges, median),
            "Count at mode": metrics.count_at_value(counts, bin_edges, mode),
        }
    )

    fitted_params: tuple[float, float, float] | None = None
    if fit_gaussian and std > 0 and finite.size and vmax > vmin:
        try:
            peak_idx = int(np.argmax(counts))
            # Clipped into the bounds below. A no-op whenever the start was
            # already feasible -- so `equal` bins fit exactly as before --
            # and otherwise the difference between fitting and curve_fit
            # raising ValueError on an infeasible start.
            sigma0 = float(np.clip(np.std(windowed), 1e-9, vmax - vmin))
            p0 = [float(counts[peak_idx]), float(bin_centers[peak_idx]), sigma0]
            fit_bounds = ([0.0, vmin, 1e-9], [np.inf, vmax, vmax - vmin])
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                params, _ = curve_fit(
                    gaussian, bin_centers, counts, p0=p0, bounds=fit_bounds, method="trf"
                )
            for warning in caught:
                logger.debug("Gaussian fit warning: %s", warning.message)
            fitted_params = (float(params[0]), float(params[1]), float(params[2]))
        except (RuntimeError, ValueError) as error:
            logger.debug("Gaussian fit failed (%s) -- skipping fitted curve", error)

    return Distribution1D(
        counts=counts,
        bin_edges=bin_edges,
        metrics=computed,
        zero_count=zero_count,
        fitted_params=fitted_params,
        bin_range_method=spec.name,
        bin_range_version=spec.version,
        bin_range_hash=bin_range_hash(spec),
        n_bins=n_bins,
        bin_width_rule=width_rule.name,
        bin_width_rule_version=width_rule.version,
    )


def compute_distribution_2d(
    numerator: np.ndarray,
    denominator: np.ndarray,
    numerator_expression: str,
    denominator_expression: str,
    n_bins: int = DEFAULT_N_BINS,
    display_bins: int = DEFAULT_N_BINS,
    bin_range_method: str | None = None,
    bin_width_rule: str | None = None,
) -> Distribution2D:
    """Joint histogram + every `METRIC_NAMES_2D` metric for a ratio
    feature's numerator and denominator raw values (see
    `features.expression.split_ratio`). Panel (B)'s display window (see
    `numerator_bounds`/`denominator_bounds` below) is `bin_range_method`
    applied independently to each side, the same registered method as
    `compute_distribution_1d`'s own histogram window -- not a fixed
    mean+/-n_sig*std window. The joint histogram itself is deliberately NOT
    affected: it spans the full min..max range whatever the method, left that
    way on purpose when the registry landed in 1.2.0, so every
    `METRIC_NAMES_2D` metric is range-independent.

    `bin_width_rule="quantized"` cuts each side that lies on a lattice
    (raw integer counts, +1-shifted) at a whole number of steps, edges
    halfway between levels, but keeps exactly `n_bins` bins per side --
    Pearson-CR and d-KL compare the two marginals bin by bin, so the bins
    have to line up as they do under `equal`, bin 0 at each side's minimum.
    A side needing fewer bins is padded with empty ones after its data; in
    the one case it needs `n_bins + 1`, its top level falls past the last
    edge and is left out (logged at DEBUG). A side not on a lattice keeps
    `equal`'s bins. Panel (B)'s display histogram has no bins to line up,
    so it takes the 1D histogram's variable-count bins over each fence
    instead, counting every scan inside the outermost edges."""
    finite_num = numerator[np.isfinite(numerator)]
    finite_den = denominator[np.isfinite(denominator)]
    width_rule = get_bin_width_rule(bin_width_rule or DEFAULT_BIN_WIDTH_RULE)
    edges_num = _fixed_count_edges(width_rule, finite_num, n_bins)
    edges_den = _fixed_count_edges(width_rule, finite_den, n_bins)

    if edges_num is None and edges_den is None:
        counts, bin_edges_num, bin_edges_den = joint_histogram(numerator, denominator, n_bins)
        counts_num, _ = np.histogram(finite_num, bins=n_bins)
        counts_den, _ = np.histogram(finite_den, bins=n_bins)
    else:
        bins_num: Any = n_bins if edges_num is None else edges_num
        bins_den: Any = n_bins if edges_den is None else edges_den
        counts, bin_edges_num, bin_edges_den = joint_histogram(
            numerator, denominator, bins=[bins_num, bins_den]
        )
        counts_num, _ = np.histogram(finite_num, bins=bins_num)
        counts_den, _ = np.histogram(finite_den, bins=bins_den)
        for side, finite, edges in (
            ("numerator", finite_num, edges_num),
            ("denominator", finite_den, edges_den),
        ):
            if edges is not None and (dropped := int(np.sum(finite > edges[-1]))):
                logger.debug(
                    "%s %s: %d scan(s) past the last of %d quantized bins left out",
                    side,
                    numerator_expression if side == "numerator" else denominator_expression,
                    dropped,
                    n_bins,
                )
    flat_counts = counts.flatten()
    nonzero_counts = flat_counts[flat_counts > 0]

    mean_num, std_num = metrics.mean(finite_num), metrics.std(finite_num)
    mean_den, std_den = metrics.mean(finite_den), metrics.std(finite_den)

    context = MetricContext2D(
        flat_counts=flat_counts,
        nonzero_counts=nonzero_counts,
        counts_num=counts_num.astype(np.float64),
        counts_den=counts_den.astype(np.float64),
        mean_num=mean_num,
        std_num=std_num,
        mean_den=mean_den,
        std_den=std_den,
    )
    computed = _none_to_nan({name: fn(context) for name, fn in metrics.METRICS_2D.items()})

    spec = _resolve_bin_range_spec(bin_range_method, None)
    num_bound_min, num_bound_max = resolve_bin_range(finite_num, spec)
    den_bound_min, den_bound_max = resolve_bin_range(finite_den, spec)

    display_edges_num = width_rule.edges(finite_num, num_bound_min, num_bound_max, display_bins)
    display_edges_den = width_rule.edges(finite_den, den_bound_min, den_bound_max, display_bins)
    # The display window: the fence, widened to the outermost quantized
    # edges where there are some -- every scan inside them counts, as in 1D.
    # The stored `numerator_bounds`/`denominator_bounds` stay the fence.
    num_lo, num_hi = (
        (num_bound_min, num_bound_max)
        if display_edges_num is None
        else (float(display_edges_num[0]), float(display_edges_num[-1]))
    )
    den_lo, den_hi = (
        (den_bound_min, den_bound_max)
        if display_edges_den is None
        else (float(display_edges_den[0]), float(display_edges_den[-1]))
    )

    # Keep a scan only if BOTH sides are finite and within their own
    # skew-adjusted fence -- dropped, not clipped, so a handful of extreme
    # outliers don't pile up in (and distort) the windowed histogram's edge
    # bins.
    within_window = (
        np.isfinite(numerator)
        & np.isfinite(denominator)
        & (numerator >= num_lo)
        & (numerator <= num_hi)
        & (denominator >= den_lo)
        & (denominator <= den_hi)
    )
    windowed_num = numerator[within_window]
    windowed_den = denominator[within_window]
    display_counts, display_bin_edges_num, display_bin_edges_den = np.histogram2d(
        windowed_num,
        windowed_den,
        bins=(
            display_bins
            if display_edges_num is None and display_edges_den is None
            else [
                display_bins if display_edges_num is None else display_edges_num,
                display_bins if display_edges_den is None else display_edges_den,
            ]
        ),
        range=[[num_lo, num_hi], [den_lo, den_hi]],
    )

    return Distribution2D(
        numerator_expression=numerator_expression,
        denominator_expression=denominator_expression,
        counts=counts,
        bin_edges_num=bin_edges_num,
        bin_edges_den=bin_edges_den,
        metrics=computed,
        shannon_entropy=metrics.shannon_entropy(flat_counts),
        display_counts=display_counts,
        display_bin_edges_num=display_bin_edges_num,
        display_bin_edges_den=display_bin_edges_den,
        numerator_bounds=(num_bound_min, num_bound_max),
        denominator_bounds=(den_bound_min, den_bound_max),
        bin_range_method=spec.name,
        bin_range_version=spec.version,
        bin_range_hash=bin_range_hash(spec),
        n_bins=n_bins,
        bin_width_rule=width_rule.name,
        bin_width_rule_version=width_rule.version,
    )


def _fixed_count_edges(rule: BinWidthRule, finite: np.ndarray, n_bins: int) -> np.ndarray | None:
    """One 2D side's exactly-`n_bins` edges over its own min..max, or None."""
    if finite.size == 0:
        return None
    return rule.fixed_count_edges(finite, float(finite.min()), float(finite.max()), n_bins)
