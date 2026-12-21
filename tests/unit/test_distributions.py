import math
from pathlib import Path

import numpy as np
import pytest

from pylibs_stats.core.exceptions import DistributionError, MetricRegistryError
from pylibs_stats.core.features.identity import feature_identity_hash
from pylibs_stats.core.features.peak_table import load_peak_table
from pylibs_stats.core.hashing import canonical_json
from pylibs_stats.core.pipeline import metrics as metrics_module
from pylibs_stats.core.pipeline.bin_range import (
    BIN_RANGE_METHODS,
    BIN_WIDTH_RULES,
    BinningIdentity,
    bin_range_hash,
    bin_width_rule_hash,
    get_bin_range_spec,
    get_bin_width_rule,
    medcouple,
    quantization_step,
    resolve_bin_range,
)
from pylibs_stats.core.pipeline.distributions import (
    compute_distribution_1d,
    compute_distribution_2d,
    joint_histogram,
)
from pylibs_stats.core.pipeline.metrics import (
    METRIC_NAMES,
    METRIC_NAMES_1D,
    METRIC_NAMES_2D,
    METRIC_SPECS,
    SPEC_BY_NAME,
    gini_index,
    kl_divergence_histograms,
    metric_identity_hash,
    metric_identity_hashes,
    metric_versions,
)


def test_kl_divergence_histograms_identical_is_zero():
    counts = np.array([5.0, 3.0, 2.0, 0.0])
    # not exactly 0.0: q is epsilon-smoothed (see kl_divergence_histograms's
    # docstring) even when counts_a == counts_b, but the perturbation is
    # ~1e-10, far below this tolerance
    assert kl_divergence_histograms(counts, counts) == pytest.approx(0.0, abs=1e-8)


def test_kl_divergence_histograms_known_value():
    # p = [0.75, 0.25], q = [0.25, 0.75]
    # D_KL(p || q) = 0.75*ln(0.75/0.25) + 0.25*ln(0.25/0.75) = 0.5*ln(3)
    counts_a = np.array([3.0, 1.0])
    counts_b = np.array([1.0, 3.0])
    expected = 0.5 * math.log(3)
    assert kl_divergence_histograms(counts_a, counts_b) == pytest.approx(expected, abs=1e-8)


def test_kl_divergence_histograms_empty_histogram_is_nan():
    counts_a = np.array([0.0, 0.0, 0.0])
    counts_b = np.array([1.0, 2.0, 3.0])
    assert math.isnan(kl_divergence_histograms(counts_a, counts_b))
    assert math.isnan(kl_divergence_histograms(counts_b, counts_a))


def test_kl_divergence_histograms_smoothing_avoids_nan_for_empty_histogram():
    counts_a = np.array([0.0, 0.0, 0.0])
    counts_b = np.array([1.0, 2.0, 3.0])
    result = kl_divergence_histograms(counts_a, counts_b, smoothing=1.0)
    assert not math.isnan(result)


def test_gini_index_negative_result_is_nan():
    # sum is negative, driving the formula negative -- not a real Gini
    # coefficient (gini_index is only defined for non-negative input), so
    # it should log it (INFO) and report NaN rather than a misleading
    # negative number
    values = np.array([-1.0, -2.0, -3.0, -10.0])
    assert math.isnan(gini_index(values))


def test_distribution_2d_gini_excludes_empty_bins():
    # most of a 4x4=16-bin joint histogram of these 4 points is empty
    numerator = np.array([1.0, 1.0, 1.0, 5.0])
    denominator = np.array([1.0, 1.0, 1.0, 5.0])
    distribution = compute_distribution_2d(
        numerator, denominator, "num", "den", n_bins=4, display_bins=4
    )

    counts, _, _ = joint_histogram(numerator, denominator, n_bins=4)
    flat = counts.flatten()
    expected = gini_index(flat[flat > 0])
    assert distribution.gini == pytest.approx(expected)
    # sanity: including the empty bins would give a much higher (near-1)
    # gini, dominated by histogram sparsity rather than the data's shape
    assert gini_index(flat) > distribution.gini


def test_distribution_1d_full_window_keeps_a_rare_tail():
    """A bounded quantity whose rare high values are the point: the default
    skew-adjusted fence discards them as outliers, `window="full"` bins the
    whole range and keeps them."""
    values = np.full(10_000, 0.002)
    values[:30] = 0.95  # e.g. the pixels of an image where an element is present

    fenced = compute_distribution_1d(values)
    assert fenced.bin_edges[-1] < 0.95  # the 30 are outside the window entirely
    assert fenced.counts.sum() == 9970

    full = compute_distribution_1d(values, bin_range_method="full")
    assert (full.bin_edges[0], full.bin_edges[-1]) == (0.002, 0.95)
    assert full.counts.sum() == 10_000
    # metrics computed from the raw values are the same either way
    assert full.mean == fenced.mean and full.gini == fenced.gini


def test_distribution_1d_defaults_to_skewness_adaptive_and_rejects_anything_else():
    values = np.concatenate([np.linspace(0.0, 1.0, 200), np.full(3, 50.0)])

    default = compute_distribution_1d(values)
    explicit = compute_distribution_1d(values, bin_range_method="skewness_adaptive")
    assert np.array_equal(default.counts, explicit.counts)
    assert np.array_equal(default.bin_edges, explicit.bin_edges)
    assert default.bin_range_method == "skewness_adaptive"
    assert default.bin_range_version == 1
    assert default.n_bins == 150

    # the message now lists what IS registered, which is the useful half
    with pytest.raises(DistributionError, match="skewness_adaptive"):
        compute_distribution_1d(values, bin_range_method="minmax")


def test_deprecated_window_keyword_still_gives_the_same_bins():
    """1.1.0 spellings keep working for one minor version, warning once.

    The point is not that the keyword is accepted but that it produces the
    SAME histogram -- a deprecation that quietly changed the numbers would be
    worse than removing the keyword outright.
    """
    values = np.concatenate([np.linspace(0.0, 1.0, 200), np.full(3, 50.0)])

    for legacy, current in (("skew", "skewness_adaptive"), ("full", "full")):
        with pytest.warns(DeprecationWarning, match=current):
            old = compute_distribution_1d(values, window=legacy)
        new = compute_distribution_1d(values, bin_range_method=current)
        assert np.array_equal(old.counts, new.counts)
        assert np.array_equal(old.bin_edges, new.bin_edges)
        assert old.bin_range_method == new.bin_range_method == current

    with pytest.raises(DistributionError, match="not both"):
        compute_distribution_1d(values, bin_range_method="full", window="skew")


def test_distribution_1d_property_matches_metrics_dict():
    # the hybrid design: .gini (and friends) are thin properties reading
    # straight out of the generic `metrics` dict -- both must always agree
    values = np.array([1.0, 2.0, 2.0, 3.0, 3.0, 3.0, 100.0])
    distribution = compute_distribution_1d(values)
    assert distribution.gini == distribution.metrics["1D Gini index (values)"]
    assert distribution.gini_counts == distribution.metrics["1D Gini index (counts)"]
    assert distribution.mean == distribution.metrics["Mean"]
    assert distribution.std == distribution.metrics["Standard deviation"]


def test_new_registry_metric_appears_in_computed_metrics_without_other_changes():
    """Proves the actual extensibility claim: registering a brand-new metric
    only in `metrics.METRICS_1D` makes it show up in `Distribution1D.metrics`
    -- nothing in `distributions.py` needs touching."""
    values = np.array([1.0, 2.0, 3.0, 4.0])

    def double_the_mean(ctx: metrics_module.MetricContext1D) -> float:
        return ctx.mean * 2

    metrics_module.METRICS_1D["Test double mean"] = double_the_mean
    try:
        distribution = compute_distribution_1d(values)
        assert distribution.metrics["Test double mean"] == pytest.approx(2 * values.mean())
    finally:
        del metrics_module.METRICS_1D["Test double mean"]


# --------------------------------------------------------------------------
# Stored-schema digests.
#
# Every identity hash in the package is written into `results.zarr` and
# compared against on the next run, so the bytes that go into one are a
# stored schema, not an implementation detail: change them and every project
# on disk silently reads as stale and recomputes. These pin real digests from
# real inputs so that such a change fails here, loudly, instead of in a user's
# project. They live beside the distribution tests because the bin-range and
# metric digests of release 1.2.0 join them here.
#
# A failure is NOT fixed by pasting in the new digest. It means either a
# deliberate payload change (which needs a version bump and a migration note)
# or an accident (such as passing `separators=` to `json.dumps`).
# --------------------------------------------------------------------------

PEAK_TABLE_PATH = Path(__file__).resolve().parents[2] / "examples" / "peak_table.csv"

# Computed with 1.1.0 code, before `feature_identity_hash` moved onto
# `core.hashing.content_hash`.
PINNED_FEATURE_HASHES = {
    "B249": "67461fb46c698820162d9452e751a312",
    "B249/C229": "9239b9d7a56ea690ee2c44842bd8c8ad",
    "log((Ca393)/(Ca393+C229))": "4ac2353ed3b535b3e45d5091caaa9be8",
    # a token no peak table resolves: hashed as null, not skipped
    "Unknown999": "c29d7e380f2759abf9126d2fcf1e5a0b",
}


@pytest.mark.skipif(not PEAK_TABLE_PATH.is_file(), reason="examples/peak_table.csv is missing")
@pytest.mark.parametrize(("expression", "digest"), sorted(PINNED_FEATURE_HASHES.items()))
def test_feature_identity_hash_is_stable(expression: str, digest: str):
    peak_table = load_peak_table(PEAK_TABLE_PATH)
    assert feature_identity_hash(expression, peak_table) == digest


def test_canonical_json_keeps_default_separators():
    """The separators are part of the digest, so they are part of the schema.

    Compact separators are the tempting "harmless" edit: same data, smaller
    string, every stored hash in every project invalidated.
    """
    assert canonical_json({"b": 1, "a": [1, 2]}) == '{"a": [1, 2], "b": 1}'


# Pinned at the moment the registry was introduced (1.2.0 M2.2). A changed
# digest means a changed name/version/params -- i.e. every bin-dependent
# metric in every project reads as stale. See core/pipeline/bin_range.py.
PINNED_BIN_RANGE_HASHES = {
    "skewness_adaptive": "aebcbad3cdd7bee08673b1b7ea8b400e",
    "medcouple": "f7ae9529864ca6a2f42591df3a5f72b4",
    "tukey": "1f3632f6962695e7fb861d2c4fa66b95",
    "mean_8std": "c884ee9f6e781dd037038e0614fc66db",
    "median_8std": "701d1a6710226963e476d06877b730a9",
    "full": "ea8b758d441a64b3ab81ce3df17dca2c",
}


@pytest.mark.parametrize(("name", "digest"), sorted(PINNED_BIN_RANGE_HASHES.items()))
def test_bin_range_hash_is_stable(name: str, digest: str):
    assert bin_range_hash(BIN_RANGE_METHODS[name]) == digest


def test_every_registered_method_is_pinned():
    """A new method must arrive with its digest, not slip in unpinned."""
    assert set(BIN_RANGE_METHODS) == set(PINNED_BIN_RANGE_HASHES)


def _v110_skew_adjusted_bounds(values: np.ndarray, whisker: float = 1.5) -> tuple[float, float]:
    """1.1.0's `skew_adjusted_bounds`, copied verbatim.

    Kept in the test rather than imported so that it cannot be "fixed" along
    with the implementation it is supposed to check.
    """
    if values.size == 0:
        return 0.0, 0.0
    q1, q3 = np.percentile(values, [25.0, 75.0])
    iqr = q3 - q1
    p10, p50, p90 = np.percentile(values, [10.0, 50.0, 90.0])
    spread = p90 - p10
    sk = 0.0 if spread == 0 else float(((p90 - p50) - (p50 - p10)) / spread)
    if sk >= 0:
        lower_fence = q1 - whisker * math.exp(-4 * sk) * iqr
        upper_fence = q3 + whisker * math.exp(3 * sk) * iqr
    else:
        lower_fence = q1 - whisker * math.exp(-3 * sk) * iqr
        upper_fence = q3 + whisker * math.exp(4 * sk) * iqr
    within = values[(values >= lower_fence) & (values <= upper_fence)]
    if within.size == 0:
        return float(values.min()), float(values.max())
    return float(within.min()), float(within.max())


def _bin_range_cases() -> dict[str, np.ndarray]:
    rng = np.random.default_rng(0)
    return {
        "uniform": rng.random(5000) * 100,
        "right_skew": rng.lognormal(0, 1.4, 5000),
        "left_skew": -rng.lognormal(0, 1.4, 5000),
        "heavy_ties": rng.integers(0, 5, 5000).astype(float),
        "constant": np.full(500, 7.0),
        "single": np.array([3.0]),
        "empty": np.array([]),
        "outliers": np.concatenate([rng.normal(10, 1, 4000), np.array([1e6, -1e6])]),
    }


@pytest.mark.parametrize("case", sorted(_bin_range_cases()))
def test_skewness_adaptive_v1_matches_1_1_0_exactly(case: str):
    """Not `approx`: every stored metric value in every existing project was
    binned over these bounds, so anything but bit-identity reprocesses them
    all and silently shifts the numbers in a published paper."""
    values = _bin_range_cases()[case]
    assert resolve_bin_range(values, BIN_RANGE_METHODS["skewness_adaptive"]) == (
        _v110_skew_adjusted_bounds(values)
    )


@pytest.mark.parametrize("case", sorted(_bin_range_cases()))
def test_full_v1_matches_1_1_0_exactly(case: str):
    values = _bin_range_cases()[case]
    expected = (float(values.min()), float(values.max())) if values.size else (0.0, 0.0)
    assert resolve_bin_range(values, BIN_RANGE_METHODS["full"]) == expected


def test_window_aliases_resolve_to_their_methods():
    assert get_bin_range_spec("skew").name == "skewness_adaptive"
    assert get_bin_range_spec("full").name == "full"


def test_unknown_bin_range_method_lists_the_registered_ones():
    with pytest.raises(DistributionError, match="skewness_adaptive"):
        get_bin_range_spec("minmax")


# Pinned when metric identity was introduced (1.2.0 M2.4), under the default
# binning (150 bins, skewness_adaptive v1).
PINNED_METRIC_HASHES = {
    "Mean": "72e3cc9fda7860ede16a520803d0adf6",
    "1D Gini index (values)": "eb9e966e4ad2374f7280809d42c9cbee",
    "1D Gini index (counts)": "a8e69caf1a412a2b2ff97efeb3d216ce",
    "1D Shannon entropy": "1aa5ef99c898c33a2186cc5c325ac7f8",
    "2D Gini index": "f80bcfd12c7fde8619741078d3fd4381",
}


@pytest.mark.parametrize(("name", "digest"), sorted(PINNED_METRIC_HASHES.items()))
def test_metric_identity_hash_is_stable(name: str, digest: str):
    assert metric_identity_hash(SPEC_BY_NAME[name], BinningIdentity()) == digest


def test_metric_hash_moves_only_for_metrics_that_depend_on_the_binning():
    """The whole point of the per-metric flags: changing how the histogram is
    built must reprocess the metrics computed FROM the histogram and leave
    the ones computed from raw values alone."""
    default = BinningIdentity()
    more_bins = BinningIdentity(n_bins=300)
    other_range = BinningIdentity(bin_range=BIN_RANGE_METHODS["full"])

    for name in ("Mean", "1D Gini index (values)", "c-KL divergence (vs. normal)"):
        spec = SPEC_BY_NAME[name]
        assert metric_identity_hash(spec, more_bins) == metric_identity_hash(spec, default)
        assert metric_identity_hash(spec, other_range) == metric_identity_hash(spec, default)

    for name in ("1D Shannon entropy", "1D Gini index (counts)", "Mode", "Count at mean"):
        spec = SPEC_BY_NAME[name]
        assert metric_identity_hash(spec, more_bins) != metric_identity_hash(spec, default)
        assert metric_identity_hash(spec, other_range) != metric_identity_hash(spec, default)

    # 2D metrics bin over the full min..max range whatever the method, so
    # their hashes follow n_bins but never the range method.
    spec = SPEC_BY_NAME["2D Gini index"]
    assert metric_identity_hash(spec, more_bins) != metric_identity_hash(spec, default)
    assert metric_identity_hash(spec, other_range) == metric_identity_hash(spec, default)


# A quantized-rule digest that moves would stale every result binned with it.
# `equal` is deliberately folded into no metric hash (the test above pins
# that its digests are 1.2.0's), but its own identity is pinned all the same.
PINNED_BIN_WIDTH_RULE_HASHES = {
    "equal": "8f77d4b01951c78817cff9d0e8262aaf",
    "quantized": "f60dc72411db6054464731a450d9f917",
}


@pytest.mark.parametrize(("name", "digest"), sorted(PINNED_BIN_WIDTH_RULE_HASHES.items()))
def test_bin_width_rule_hash_is_stable(name: str, digest: str):
    assert bin_width_rule_hash(BIN_WIDTH_RULES[name]) == digest


def test_every_registered_width_rule_is_pinned():
    assert set(BIN_WIDTH_RULES) == set(PINNED_BIN_WIDTH_RULE_HASHES)


def test_quantized_width_rule_moves_only_bin_dependent_hashes():
    """`equal` is the binning every existing digest was computed under, so
    naming it explicitly must change nothing; `quantized` must move exactly
    the metrics computed from a histogram -- 1D and 2D alike, since it cuts
    the 2D marginals and joint histogram too -- and none computed from raw
    values (`Mean`, `c-KL divergence`)."""
    default = BinningIdentity()
    equal = BinningIdentity(bin_width_rule=BIN_WIDTH_RULES["equal"])
    quantized = BinningIdentity(bin_width_rule=BIN_WIDTH_RULES["quantized"])
    for spec in METRIC_SPECS:
        assert metric_identity_hash(spec, equal) == metric_identity_hash(spec, default)
        moved = metric_identity_hash(spec, quantized) != metric_identity_hash(spec, default)
        assert moved == spec.depends_on_bins, spec.name


def test_quantization_step():
    rng = np.random.default_rng(0)
    integers = np.round(rng.normal(100.0, 10.0, 5000))
    assert quantization_step(integers) == pytest.approx(1.0)
    assert quantization_step(integers * 0.25 + 3.0) == pytest.approx(0.25)
    # continuous data is never mistaken for a lattice, however large
    assert quantization_step(rng.normal(size=100_000)) is None
    # sparse: no two levels adjacent, smallest repeated gap is 2q
    assert quantization_step(np.array([0.0, 2.0, 4.0, 7.0, 9.0, 11.0])) == pytest.approx(1.0)
    assert quantization_step(np.array([1.0, 2.0])) is None  # too few levels to tell
    with pytest.raises(DistributionError, match="equal"):
        get_bin_width_rule("no-such-rule")


def test_quantized_has_no_comb():
    """The comb: integer values binned at a non-integer width put one level
    in some bins and two in others. Under `quantized` every bin holds the
    same number of levels and no interior bin is empty."""
    rng = np.random.default_rng(1)
    values = np.round(rng.normal(200.0, 40.0, 50_000))

    comb = compute_distribution_1d(values)
    width = np.diff(comb.bin_edges)[0]
    assert width != round(width)  # the premise: a non-integer width

    fixed = compute_distribution_1d(values, bin_width_rule="quantized")
    edges = fixed.bin_edges
    widths = np.diff(edges)
    assert np.allclose(widths, widths[0]) and widths[0] == pytest.approx(math.ceil(width))
    levels = np.arange(values.min(), values.max() + 1)
    per_bin = np.histogram(levels, bins=edges)[0]
    interior = per_bin[1:-1]
    assert (interior == interior[0]).all()
    assert (fixed.counts[1:-1] > 0).all()
    # the last bin can reach past the range; everything inside it is counted
    inside = (values >= edges[0]) & (values <= edges[-1])
    assert fixed.counts.sum() == inside.sum()
    assert fixed.counts.size <= 150 and fixed.n_bins == 150
    # nothing sits on an edge, and the raw-value metrics are untouched
    assert np.abs(edges[:, None] - levels[None, :]).min() == pytest.approx(0.5)
    assert fixed.mean == comb.mean
    assert fixed.gini == comb.gini


def test_quantized_on_continuous_values_is_equal_exactly():
    values = np.random.default_rng(2).lognormal(0.0, 0.5, 20_000)
    equal = compute_distribution_1d(values)
    quantized = compute_distribution_1d(values, bin_width_rule="quantized")
    assert np.array_equal(equal.counts, quantized.counts)
    assert np.array_equal(equal.bin_edges, quantized.bin_edges)
    np.testing.assert_equal(dict(equal.metrics), dict(quantized.metrics))  # NaN == NaN here


def test_quantized_2d_keeps_n_bins_per_side_aligned_and_padded_after():
    """Pearson-CR and d-KL compare the two marginals bin by bin, so each
    quantized side keeps exactly n_bins bins at a whole-step width, bin 0
    at its own minimum minus half a step, and its empty bins at the END."""
    rng = np.random.default_rng(3)
    num = np.round(rng.normal(300.0, 40.0, 20_000)) + 1.0
    den = np.round(rng.normal(80.0, 9.0, 20_000)) + 1.0

    equal = compute_distribution_2d(num, den, "a", "b")
    quantized = compute_distribution_2d(num, den, "a", "b", bin_width_rule="quantized")
    assert quantized.counts.shape == equal.counts.shape == (150, 150)
    assert quantized.bin_width_rule == "quantized"

    for edges, side in ((quantized.bin_edges_num, num), (quantized.bin_edges_den, den)):
        widths = np.diff(edges)
        assert np.allclose(widths, widths[0]) and widths[0] == round(widths[0]) >= 1
        assert edges[0] == side.min() - 0.5
        marginal = np.histogram(side, bins=edges)[0]
        filled = np.nonzero(marginal)[0]
        assert filled[0] == 0 and (marginal[filled[-1] + 1 :] == 0).all()  # padding after

    # the denominator's ~80 levels over 150 equal bins leave alternate bins
    # empty -- the comb -- while the quantized side has no empty bin in its
    # dense core (the sparse tails can have genuinely unobserved levels)
    lo, hi = np.quantile(den, [0.01, 0.99])
    core = (quantized.bin_edges_den[:-1] >= lo) & (quantized.bin_edges_den[1:] <= hi)
    assert (quantized.counts.sum(axis=0)[core] > 0).all()
    equal_core = (equal.bin_edges_den[:-1] >= lo) & (equal.bin_edges_den[1:] <= hi)
    assert not (equal.counts.sum(axis=0)[equal_core] > 0).all()

    for name in ("Pearson-CR", "d-KL divergence"):
        assert math.isfinite(quantized.metrics[name])
    # raw-value metric and the stored fences do not move
    assert quantized.metrics["c-KL divergence"] == equal.metrics["c-KL divergence"]
    assert quantized.numerator_bounds == equal.numerator_bounds

    # panel B's display has no bins to line up: variable count, no padding
    display_den = quantized.display_counts.sum(axis=0)
    assert display_den.size < 150 and display_den[-1] > 0


def test_quantized_2d_truncates_a_side_that_needs_one_bin_too_many():
    """151 levels -- a range of exactly 150 steps, width exactly 1 -- need
    151 bins once the edges shift by half a step; the top level falls past
    the last edge and is left out of the joint histogram rather than the
    width doubling."""
    num = np.repeat(np.arange(1.0, 152.0), 20)  # levels 1..151
    den = np.tile(np.arange(1.0, 21.0), 151)
    distribution = compute_distribution_2d(num, den, "a", "b", bin_width_rule="quantized")
    assert distribution.bin_edges_num.size == 151
    assert np.diff(distribution.bin_edges_num)[0] == 1.0
    assert distribution.bin_edges_num[-1] == 150.5  # level 151 lies past it
    assert distribution.counts.sum() == np.sum(num <= 150.5) == num.size - 20


def test_quantized_2d_on_continuous_values_is_equal_exactly():
    rng = np.random.default_rng(4)
    num, den = rng.lognormal(0.0, 0.5, 5000), rng.lognormal(1.0, 0.3, 5000)
    equal = compute_distribution_2d(num, den, "a", "b")
    quantized = compute_distribution_2d(num, den, "a", "b", bin_width_rule="quantized")
    for field in ("counts", "bin_edges_num", "bin_edges_den", "display_counts"):
        assert np.array_equal(getattr(equal, field), getattr(quantized, field)), field
    np.testing.assert_equal(dict(equal.metrics), dict(quantized.metrics))


def test_gini_index_rejects_negative_input_not_just_a_negative_result():
    """1.1.0 guarded the result, so a mixed-sign array could return a
    plausible-looking number that is not a Gini coefficient of anything.
    Both of these used to pass straight through into stored results."""
    assert math.isnan(gini_index(np.array([-1.0, 2.0])))  # used to return 1.5
    assert math.isnan(gini_index(np.array([-0.5, 0.2, 3.0, 4.0])))  # used to return 0.61
    # non-negative input is untouched
    assert gini_index(np.array([1.0, 2.0, 3.0])) == pytest.approx(2 / 9)


def test_legacy_metric_name_still_resolves_and_warns():
    """The paper's own Zenodo scripts index this dict by literal name."""
    values = np.array([1.0, 2.0, 2.0, 3.0, 3.0, 3.0, 100.0])
    distribution = compute_distribution_1d(values)

    with pytest.warns(DeprecationWarning, match="1D Gini index"):
        legacy = distribution.metrics["Gini index"]
    assert legacy == distribution.metrics["1D Gini index (values)"]
    assert "Gini index" in distribution.metrics  # membership resolves too
    with pytest.raises(KeyError):
        distribution.metrics["No such metric"]


def test_metric_names_derive_from_the_specs():
    """A metric cannot exist without a version: the name lists are built from
    the specs, and `_validate_registry` has already checked at import that
    every spec has a producer and every producer a spec."""
    assert METRIC_NAMES_1D == [s.name for s in METRIC_SPECS if s.kind == "1d"]
    assert METRIC_NAMES_2D == [s.name for s in METRIC_SPECS if s.kind == "2d"]
    assert set(PINNED_METRIC_HASHES) <= set(METRIC_NAMES)


def test_metric_vocabulary_helpers_cover_every_kind():
    """Guards a silent-empty failure mode found during 1.2.0: a `kind` the
    helpers did not understand returned `{}`, which made every staleness
    comparison against it vacuously true -- a provenance check that always
    passes is worse than none."""
    assert len(metric_versions("all")) == len(METRIC_NAMES)
    assert len(metric_versions("1d")) == len(METRIC_NAMES_1D)
    assert len(metric_versions("2d")) == len(METRIC_NAMES_2D)
    assert len(metric_identity_hashes(BinningIdentity(), "all")) == len(METRIC_NAMES)
    with pytest.raises(MetricRegistryError, match="Unknown metric kind"):
        metric_versions("every")


# --------------------------------------------------------------------------
# Medcouple. The implementation never builds the O(n^2) kernel, so it is
# checked against one that does -- kept here, in the test, so it cannot be
# "fixed" alongside the implementation it exists to check.
# --------------------------------------------------------------------------


def _naive_medcouple(x: np.ndarray) -> float:
    """The definition, straight off the page: build the whole kernel and
    take its median. O(n^2) in time and memory, which is why it is not what
    ships."""
    x = np.asarray(x, dtype=np.float64)
    if x.size < 3:
        return 0.0
    z = np.sort(x - np.median(x))[::-1]
    zplus, zminus = z[z >= 0.0], z[z <= 0.0]
    p, q = zplus.size, zminus.size
    if p == 0 or q == 0:
        return 0.0
    k = int(np.sum(z == 0.0))
    a, b = zplus[:, None], zminus[None, :]
    with np.errstate(invalid="ignore", divide="ignore"):
        h = (a + b) / (a - b)
    if k:
        rows = np.arange(p)[:, None] - (p - k)
        cols = np.arange(q)[None, :]
        h = np.where((a == 0.0) & (b == 0.0), np.sign(k - 1 - rows - cols), h)
    return float(np.median(h))


def _medcouple_cases() -> dict[str, np.ndarray]:
    rng = np.random.default_rng(12345)
    return {
        "uniform": rng.random(201),
        "right_skew": rng.lognormal(0, 1.5, 201),
        "left_skew": -rng.lognormal(0, 1.5, 201),
        "heavy_ties": rng.integers(0, 4, 201).astype(float),
        "third_at_median": np.concatenate([np.full(67, 5.0), rng.normal(5, 2, 134)]),
        "even_n": rng.lognormal(0, 1.5, 200),
        # every pair falls on one side of the median: MC is exactly -1, the
        # boundary the bisection has to keep inside its bracket
        "two_valued": np.array([0.0] * 30 + [1.0] * 70),
        "constant": np.full(50, 3.0),
        "tiny": np.array([1.0, 2.0, 10.0]),
        "empty": np.array([]),
    }


@pytest.mark.parametrize("case", sorted(_medcouple_cases()))
@pytest.mark.parametrize("order", ["as_generated", "sorted", "reversed"])
def test_medcouple_matches_the_naive_definition(case: str, order: str):
    values = _medcouple_cases()[case]
    if order == "sorted":
        values = np.sort(values)
    elif order == "reversed":
        values = np.sort(values)[::-1]
    assert medcouple(values) == pytest.approx(_naive_medcouple(values), abs=1e-12)


def test_medcouple_properties_a_shared_misconception_would_not_satisfy():
    """Agreement with the reference only proves the two implementations
    match. These are properties of the medcouple itself, so they catch a
    definition both could have got wrong together."""
    rng = np.random.default_rng(7)
    data = rng.lognormal(0, 1.2, 777)

    assert medcouple(-data) == pytest.approx(-medcouple(data), abs=1e-12)  # antisymmetry
    assert medcouple(4 * data + 11) == pytest.approx(medcouple(data), abs=1e-12)  # affine
    assert medcouple(np.array([-3.0, -2.0, -1.0, 0.0, 1.0, 2.0, 3.0])) == 0.0  # symmetric
    assert -1.0 <= medcouple(data) <= 1.0

    # hand-computed: for [1, 2, 10] the median is 2, so z = [-1, 0, 8];
    # z+ = [8, 0], z- = [0, -1]. The kernel is
    #   H(8,0) = 8/8 = 1        H(8,-1) = 7/9
    #   H(0,0) = signum(k-1-0-0) = 0    H(0,-1) = -1/1 = -1
    # whose median is (7/9 + 0) / 2 = 7/18.
    assert medcouple(np.array([1.0, 2.0, 10.0])) == pytest.approx(7 / 18, abs=1e-12)


@pytest.mark.parametrize("name", ["medcouple", "tukey", "mean_8std", "median_8std"])
def test_new_methods_give_a_sane_window(name: str):
    rng = np.random.default_rng(3)
    values = rng.lognormal(0, 1.2, 2000)
    low, high = resolve_bin_range(values, BIN_RANGE_METHODS[name])
    assert values.min() <= low <= high <= values.max()
    assert resolve_bin_range(np.array([]), BIN_RANGE_METHODS[name]) == (0.0, 0.0)
