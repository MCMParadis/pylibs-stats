"""Every number release 1.2.0 is not supposed to change.

`tests/fixtures/golden_v1_1_0.json` holds every stored metric value,
regression scalar and bootstrap value produced by the reference workflow
(`tests/fixtures/golden_workflow.py`) under 1.1.0. This test reruns that
workflow and compares, so any milestone that moves a number it did not mean
to moves fails here, naming the exact cell.

This is the sanctioned exception to CLAUDE.md's "the test suite is
deliberately small" convention, approved for release 1.2.0: it is the only
thing that proves a release changes no number except where it means to. It is
also the only test that reads `data/dataset1` rather than
synthesising its own `.libs` files -- and it skips, rather than fails, when
that data is not present.

**Where a value is meant to change, add a rule to `EXPECTED` below with a
reason. Never regenerate the fixture to make this test pass** -- regenerating
discards the only evidence the release has. Every rule here is narrow on
purpose: "this metric may change" is a rule, "anything may change" is not.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import pytest

from tests.fixtures.golden_workflow import FIXTURE_PATH, SEP, data_available, run_workflow

RTOL = 1e-12
MAX_REPORTED = 20

# Old metric name -> new one. Applied to the metric field of every key.
RENAMED = {"Gini index": "1D Gini index (values)"}

VALUES_GINI = "1D Gini index (values)"
COUNTS_GINI = "1D Gini index (counts)"


def _metric_field(section: str) -> int:
    """Where the metric name sits in a key of this section.

    `regression::<column>::<metric>::<feature>::<field>` keeps the metric in
    the middle; every other section ends with it. Getting this wrong makes a
    rename look like thousands of deleted and added values.
    """
    return 2 if section == "regression" else -1


def _split(key: str) -> tuple[str, list[str]]:
    fields = key.split(SEP)
    return fields[0], fields


def _metric_of(key: str) -> str:
    section, fields = _split(key)
    return fields[_metric_field(section)]


def _rename(key: str) -> str:
    section, fields = _split(key)
    index = _metric_field(section)
    if fields[index] in RENAMED:
        fields[index] = RENAMED[fields[index]]
    return SEP.join(fields)


def _is_p_value(key: str) -> bool:
    return key.endswith(f"{SEP}p_value") or f"{SEP}mae_p_value{SEP}" in key


# --------------------------------------------------------------------------
# The three sanctioned changes of release 1.2.0. Each returns a reason when
# it accounts for a difference, else None.
# --------------------------------------------------------------------------


def _new_metric(key: str, old: Any, new: Any) -> str | None:
    """M2.4 adds a metric that has no 1.1.0 counterpart."""
    if _metric_of(key) == COUNTS_GINI:
        return "1D Gini index (counts) is new in 1.2.0"
    return None


def _gini_sign_guard(key: str, old: Any, new: Any) -> str | None:
    """M2.4 makes `gini_index` reject negative INPUT, not just a negative
    result. Features that can go negative (the log-ratio composites) used to
    get a number that was not a Gini coefficient of anything.

    Deliberately narrow: a stored 1D value may only turn INTO NaN. A
    values-Gini that merely moved, or one that appeared where there was NaN,
    is not explained by this rule and still fails.
    """
    if _metric_of(key) != VALUES_GINI:
        return None
    section = key.split(SEP)[0]
    if section in {"dist1d", "bootstrap"}:
        return "mixed-sign input now yields NaN" if new == "nan" else None
    # Regressions and correlations over that metric follow from the above:
    # a feature whose values-Gini is all-NaN drops out of the sweep entirely.
    return "downstream of the values-Gini sign guard"


def _permutation_seed(key: str, old: Any, new: Any) -> str | None:
    """M2.4 seeds each regression cell's permutation test from the cell's
    identity instead of its position in (columns x metrics x features).

    Adding a metric renumbered every cell and re-rolled every permutation
    test; so did registering a feature, on any existing project. Only
    p-values may move, and only for that reason -- the fit itself (slope,
    intercept, r, R^2, MAE) is not random and must be identical.
    """
    return "permutation seed is now content-addressed" if _is_p_value(key) else None


EXPECTED = (_new_metric, _gini_sign_guard, _permutation_seed)


def _explain(key: str, old: Any, new: Any) -> str | None:
    for rule in EXPECTED:
        reason = rule(key, old, new)
        if reason is not None:
            return reason
    return None


def _values_match(expected: Any, actual: Any) -> bool:
    if isinstance(expected, str) or isinstance(actual, str):
        return expected == actual  # "nan"/"inf"/"-inf", permutation_mode, ...
    if isinstance(expected, bool) or isinstance(actual, bool):
        return expected is actual
    if isinstance(expected, list) or isinstance(actual, list):
        return expected == actual
    return math.isclose(float(expected), float(actual), rel_tol=RTOL, abs_tol=0.0)


@pytest.mark.skipif(
    not data_available(),
    reason="data/dataset1 is not present -- the golden fixture cannot be reproduced",
)
@pytest.mark.skipif(
    not FIXTURE_PATH.is_file(),
    reason=f"{FIXTURE_PATH.name} is missing -- run tests/fixtures/generate_golden.py",
)
def test_golden_values_unchanged(tmp_path: Path) -> None:
    expected: dict[str, Any] = {
        _rename(key): value for key, value in json.loads(FIXTURE_PATH.read_text()).items()
    }
    actual = run_workflow(tmp_path / "golden")

    missing = sorted(
        k for k in set(expected) - set(actual) if _explain(k, expected[k], None) is None
    )
    added = sorted(k for k in set(actual) - set(expected) if _explain(k, None, actual[k]) is None)
    moved = sorted(
        f"{key}: {expected[key]!r} -> {actual[key]!r}"
        for key in set(expected) & set(actual)
        if not _values_match(expected[key], actual[key])
        and _explain(key, expected[key], actual[key]) is None
    )

    assert not missing, (
        f"{len(missing)} value(s) the 1.1.0 workflow stored are gone, and no rule in "
        f"EXPECTED accounts for them; first {MAX_REPORTED}: {missing[:MAX_REPORTED]}"
    )
    assert not added, (
        f"{len(added)} value(s) appeared that 1.1.0 did not store, and no rule in EXPECTED "
        f"accounts for them; first {MAX_REPORTED}: {added[:MAX_REPORTED]}"
    )
    assert not moved, (
        f"{len(moved)} value(s) changed that the release did not declare. Add a rule to "
        f"EXPECTED with a reason -- do not regenerate the fixture. First {MAX_REPORTED}:\n"
        + "\n".join(moved[:MAX_REPORTED])
    )
