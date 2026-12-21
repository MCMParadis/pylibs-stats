"""What a stored distribution was computed by, and whether that still
matches what the code would compute now.

A stored metric value is only meaningful alongside its definition. Until
1.2.0 the only thing recorded was the feature's identity hash, so a changed
metric definition -- a version bump, a different bin range, a different bin
count -- left every stored value looking current. This module is the one
place that provenance block is written, read back and compared, shared by
both distribution steps, the bootstrap runner and the regression layer, so
they cannot drift into deciding staleness three different ways.

The comparison is deliberately over the WHOLE stamp, not just the metric
hashes. A 2D distribution has no range-dependent metric, so comparing only
metric hashes would let a changed range method leave a stored
`display_counts` built from the old window while the result claimed the new
method -- the figure and its provenance disagreeing is exactly the failure
this release exists to end.

Granularity note: at this layer staleness is per FEATURE, because all of a
feature's metrics live as attributes on one array, so one changed metric
recomputes that feature's distribution whole. That is cheap and already
per-feature. Per-metric granularity only pays off at the regression layer,
where one cell is one fit.
"""

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, cast

from pylibs_stats.core.logging import get_logger
from pylibs_stats.core.pipeline import metrics as metrics_module
from pylibs_stats.core.pipeline.bin_range import (
    BIN_RANGE_METHODS,
    BIN_WIDTH_RULES,
    DEFAULT_BIN_WIDTH_RULE,
    DEFAULT_N_BINS,
    BinningIdentity,
    bin_range_hash,
)

logger = get_logger(__name__)

# Bumped if the SHAPE of the stamp changes (a field added, a field's meaning
# changed) -- not when a metric or a range method changes, which the hashes
# inside it already carry. `attrs.get("stamp_version", 0)`: 0 means a result
# written before stamps existed.
STAMP_VERSION = 1

# What 1.1.0 binned with, always: `n_bins=150` was the only default and the
# range method was `window="skew"`. Used to reconstruct the stamp a pre-1.2.0
# result would have carried, so it can be compared like any other.
LEGACY_BINNING = BinningIdentity(
    n_bins=DEFAULT_N_BINS, bin_range=BIN_RANGE_METHODS["skewness_adaptive"]
)


@dataclass(frozen=True)
class DistributionStamp:
    """The provenance block of one stored distribution."""

    stamp_version: int
    metric_hashes: dict[str, str]
    metric_versions: dict[str, int]
    bin_range_method: str
    bin_range_version: int
    bin_range_hash: str
    n_bins: int
    legacy: bool  # synthesized for a pre-1.2.0 result rather than read
    # Added in 1.3.0 without a STAMP_VERSION bump: absent means `equal`, which
    # is what every earlier result was binned with, so it reads back as such.
    bin_width_rule: str = DEFAULT_BIN_WIDTH_RULE
    bin_width_rule_version: int = BIN_WIDTH_RULES[DEFAULT_BIN_WIDTH_RULE].version


def current_stamp(binning: BinningIdentity, kind: str) -> DistributionStamp:
    """The stamp a distribution computed now, under `binning`, would carry."""
    return DistributionStamp(
        stamp_version=STAMP_VERSION,
        metric_hashes=metrics_module.metric_identity_hashes(binning, kind),
        metric_versions=metrics_module.metric_versions(kind),
        bin_range_method=binning.bin_range.name,
        bin_range_version=binning.bin_range.version,
        bin_range_hash=bin_range_hash(binning.bin_range),
        n_bins=binning.n_bins,
        legacy=False,
        bin_width_rule=binning.bin_width_rule.name,
        bin_width_rule_version=binning.bin_width_rule.version,
    )


def stamp_attributes(binning: BinningIdentity, kind: str) -> dict[str, Any]:
    """The attributes a writer merges into its array's `attrs`."""
    stamp = current_stamp(binning, kind)
    return {
        "stamp_version": stamp.stamp_version,
        "metric_hashes": stamp.metric_hashes,
        "metric_versions": stamp.metric_versions,
        "bin_range_method": stamp.bin_range_method,
        "bin_range_version": stamp.bin_range_version,
        "bin_range_hash": stamp.bin_range_hash,
        "n_bins": stamp.n_bins,
        "bin_width_rule": stamp.bin_width_rule,
        "bin_width_rule_version": stamp.bin_width_rule_version,
    }


def _legacy_stamp(kind: str) -> DistributionStamp:
    """The stamp a 1.1.0 result would have carried, had stamps existed.

    Reconstructed from the frozen `METRIC_SPECS_1_1_0` snapshot under
    `LEGACY_BINNING`, under each metric's CURRENT name -- so a 1.1.0 "Gini
    index" is compared as "1D Gini index (values)" and comes out stale only
    because its version went 1 -> 2, which it genuinely did. The metric that
    did not exist then is simply absent, which reads as stale too, and
    correctly: the store has no value for it.
    """
    specs = [
        spec for spec in metrics_module.METRIC_SPECS_1_1_0 if kind == "all" or spec.kind == kind
    ]
    return DistributionStamp(
        stamp_version=0,
        metric_hashes={
            spec.name: metrics_module.metric_identity_hash(spec, LEGACY_BINNING) for spec in specs
        },
        metric_versions={spec.name: spec.version for spec in specs},
        bin_range_method=LEGACY_BINNING.bin_range.name,
        bin_range_version=LEGACY_BINNING.bin_range.version,
        bin_range_hash=bin_range_hash(LEGACY_BINNING.bin_range),
        n_bins=LEGACY_BINNING.n_bins,
        legacy=True,
    )


def read_stamp(attrs: Mapping[str, Any], kind: str) -> DistributionStamp:
    """The stamp of a stored result, synthesizing 1.1.0's where absent."""
    if int(cast(int, attrs.get("stamp_version", 0))) == 0:
        return _legacy_stamp(kind)
    return DistributionStamp(
        stamp_version=int(cast(int, attrs["stamp_version"])),
        metric_hashes=dict(cast(dict, attrs.get("metric_hashes", {}))),
        metric_versions=dict(cast(dict, attrs.get("metric_versions", {}))),
        bin_range_method=str(cast(str, attrs.get("bin_range_method", ""))),
        bin_range_version=int(cast(int, attrs.get("bin_range_version", 0))),
        bin_range_hash=str(cast(str, attrs.get("bin_range_hash", ""))),
        n_bins=int(cast(int, attrs.get("n_bins", 0))),
        legacy=False,
        bin_width_rule=str(cast(str, attrs.get("bin_width_rule", DEFAULT_BIN_WIDTH_RULE))),
        bin_width_rule_version=int(
            cast(
                int,
                attrs.get(
                    "bin_width_rule_version", BIN_WIDTH_RULES[DEFAULT_BIN_WIDTH_RULE].version
                ),
            )
        ),
    )


def stamp_differences(stored: DistributionStamp, expected: DistributionStamp) -> list[str]:
    """Human-readable reasons `stored` is not what `expected` describes.

    Empty means current. Phrased for a log line a user has to act on, so it
    names the metric and what about it changed, not just that something did.
    """
    reasons: list[str] = []
    if stored.bin_range_hash != expected.bin_range_hash:
        reasons.append(
            f"bin range {stored.bin_range_method} v{stored.bin_range_version} -> "
            f"{expected.bin_range_method} v{expected.bin_range_version}"
        )
    if stored.n_bins != expected.n_bins:
        reasons.append(f"n_bins {stored.n_bins} -> {expected.n_bins}")
    if (stored.bin_width_rule, stored.bin_width_rule_version) != (
        expected.bin_width_rule,
        expected.bin_width_rule_version,
    ):
        reasons.append(
            f"bin width rule {stored.bin_width_rule} v{stored.bin_width_rule_version} -> "
            f"{expected.bin_width_rule} v{expected.bin_width_rule_version}"
        )
    for name, digest in expected.metric_hashes.items():
        stored_digest = stored.metric_hashes.get(name)
        if stored_digest is None:
            reasons.append(f"{name} not computed in this result")
        elif stored_digest != digest:
            stored_version = stored.metric_versions.get(name)
            expected_version = expected.metric_versions.get(name)
            if stored_version != expected_version:
                reasons.append(f"{name} v{stored_version} -> v{expected_version}")
            else:
                reasons.append(f"{name} depends on binning that changed")
    return reasons


def is_stale(stored: DistributionStamp, expected: DistributionStamp) -> bool:
    return bool(stamp_differences(stored, expected))
