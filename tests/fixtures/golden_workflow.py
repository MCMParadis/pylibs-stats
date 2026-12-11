"""The 1.1.0 reference workflow over `data/dataset1`, defined once.

`generate_golden.py` runs it to write `golden_v1_1_0.json`;
`tests/integration/test_golden_values.py` runs it again and compares. Both
import `run_workflow` from here, so there is exactly one definition of what
"the golden workflow" is and no way for the fixture and the test to drift
apart.

The workflow is the `examples/dataset1_example.sh` one, minus the reports
(this fixture is about numbers, not figures) and with two cheap parameters:
`N_PERMUTATIONS` is 200 rather than 10000, and each bootstrap run is 10
iterations rather than 50. Both are fixed constants with fixed seeds, so the
values are reproducible; neither is a statement about what a real run should
use. Changing either invalidates the fixture and is therefore a deliberate act,
not a tuning knob.

Every value is flattened to a `path -> number` mapping, because a flat
mapping diffs readably: a failure names the exact
`dist1d::sample003::feature007::Gini index` that moved, instead of reporting that
two nested structures are unequal. Non-finite floats are encoded as the
strings "nan"/"inf"/"-inf", since NaN has no JSON literal and
`json.dumps`' non-standard `NaN` output is not portable.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np

from pylibs_stats.core import api
from pylibs_stats.core.exceptions import PylibsError

REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = REPO_ROOT / "data" / "dataset1"
PEAK_TABLE = REPO_ROOT / "examples" / "peak_table.csv"
CSV_PATH = DATA_DIR / "dataset1_concentrations.csv"
FIXTURE_PATH = Path(__file__).resolve().parent / "golden_v1_1_0.json"

# Key separator. NOT "/": the external CSV's column names contain one
# ("c_B / wt%"), which would make a key impossible to parse back into its
# fields -- and M2's old-name-to-new-name mapping has to read the metric
# name off the end of every key.
SEP = "::"

PROJECT_NAME = "golden"
DESCRIPTION = "B and Ca in graphite"

# The 16 features of examples/dataset1_example.sh, in its order: bare peaks,
# ratios, normalized-ratio composites, and log/exp composites.
FEATURES = (
    "B249",
    "B345",
    "Ca393",
    "Ca396",
    "C229",
    "C247",
    "C251",
    "B249/C229",
    "Ca393/C229",
    "(Ca393)/(Ca393+C229)",
    "(B345)/(B345+C229)",
    "log((Ca393)/(Ca393+C229))",
    "exp((Ca393)/(Ca393+C229))",
    "log((B345)/(B345+C229))",
    "log(B249/C229)",
    "log(Ca393/C229)",
)

N_PERMUTATIONS = 200
RANDOM_SEED = 0
BOOTSTRAP_NPIX = 100  # must stay a perfect square: `local` draws a square block
BOOTSTRAP_ITERATIONS = 10
BOOTSTRAP_BASE_SEED = 0
BOOTSTRAP_METHODS = ("random", "local")
BOOTSTRAP_SAMPLE_ID = "sample001"

# Scalar regression fields worth pinning. The three group arrays are dumped
# separately, per sample position.
REGRESSION_SCALARS = (
    "slope",
    "intercept",
    "pearson_r",
    "r_squared",
    "mae",
    "p_value",
    "n",
    "x_mean",
    "ssxx",
    "residual_std",
    "x_min",
    "x_max",
    "n_permutations",
    "grouped",
    "n_groups",
    "n_acquisitions",
    "balanced",
    "permutation_mode",
    "n_permutations_used",
    "band_df",
    "inference_version",
)


def data_available() -> bool:
    """True when the dataset the fixture was built from is present."""
    return DATA_DIR.is_dir() and CSV_PATH.is_file() and any(DATA_DIR.glob("*.libs"))


def encode(value: Any) -> Any:
    """JSON-safe scalar. Non-finite floats become their names."""
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float):
        if math.isnan(value):
            return "nan"
        if math.isinf(value):
            return "inf" if value > 0 else "-inf"
    return value


def _build_project(project_root: Path) -> list[str]:
    """Create the project, register everything, process every sample."""
    api.create_project(project_name=PROJECT_NAME, root=project_root, description=DESCRIPTION)
    api.use_peak_table(project_name=PROJECT_NAME, peak_table=PEAK_TABLE, project_root=project_root)
    api.add_samples_from_dir(
        project_name=PROJECT_NAME, directory=DATA_DIR, project_root=project_root
    )
    for expression in FEATURES:
        api.add_feature(project_name=PROJECT_NAME, expression=expression, project_root=project_root)
    api.run_pipeline_batch(project_name=PROJECT_NAME, project_root=project_root, n_processes=1)
    return [sample.sample_id for sample in api.list_samples(PROJECT_NAME, project_root)]


def _dump_distributions(
    values: dict[str, Any], project_root: Path, sample_ids: list[str], feature_ids: list[str]
) -> None:
    for sample_id in sample_ids:
        for feature_id in feature_ids:
            d1 = api.get_distribution_1d(PROJECT_NAME, sample_id, feature_id, project_root)
            for name, value in d1.metrics.items():
                values[f"dist1d{SEP}{sample_id}{SEP}{feature_id}{SEP}{name}"] = encode(value)
            values[f"dist1d{SEP}{sample_id}{SEP}{feature_id}{SEP}zero_count"] = encode(
                d1.zero_count
            )
            try:
                d2 = api.get_distribution_2d(PROJECT_NAME, sample_id, feature_id, project_root)
            except PylibsError:
                continue  # not a ratio feature: no 2D distribution is stored
            for name, value in d2.metrics.items():
                values[f"dist2d{SEP}{sample_id}{SEP}{feature_id}{SEP}{name}"] = encode(value)
            values[f"dist2d{SEP}{sample_id}{SEP}{feature_id}{SEP}shannon_entropy"] = encode(
                d2.shannon_entropy
            )


def _dump_regressions(values: dict[str, Any], project_root: Path) -> None:
    for column in api.list_regressions(PROJECT_NAME, project_root):
        for regression in api.get_regression_results(
            PROJECT_NAME, column_name=column, project_root=project_root
        ):
            stem = (
                f"regression{SEP}{column}{SEP}{regression.metric_name}{SEP}{regression.feature_id}"
            )
            for field in REGRESSION_SCALARS:
                values[f"{stem}{SEP}{field}"] = encode(getattr(regression, field))
            values[f"{stem}{SEP}sample_names"] = list(regression.sample_names)
            for array_name in ("group_mean_x", "group_mean_y", "group_std_y"):
                array = getattr(regression, array_name)
                for index, item in enumerate(np.asarray(array).tolist()):
                    values[f"{stem}{SEP}{array_name}{SEP}{index}"] = encode(item)


def _dump_correlations(values: dict[str, Any], project_root: Path) -> None:
    for column in api.list_correlations(PROJECT_NAME, project_root):
        matrices = api.get_correlations(PROJECT_NAME, column, project_root)
        for matrix_name in ("pearson_r", "r_squared", "mae", "mae_p_value"):
            matrix = np.asarray(getattr(matrices, matrix_name))
            for i, feature_id in enumerate(matrices.feature_ids):
                for j, metric_name in enumerate(matrices.metric_names):
                    stem = f"correlations{SEP}{column}{SEP}{matrix_name}"
                    key = f"{stem}{SEP}{feature_id}{SEP}{metric_name}"
                    values[key] = encode(matrix[i, j])


def _dump_bootstrap(values: dict[str, Any], project_root: Path) -> None:
    for method in BOOTSTRAP_METHODS:
        config = api.add_bootstrap_config(
            project_name=PROJECT_NAME,
            method=method,
            npix=BOOTSTRAP_NPIX,
            n_iterations=BOOTSTRAP_ITERATIONS,
            base_seed=BOOTSTRAP_BASE_SEED,
            project_root=project_root,
        )
        api.run_bootstrap(
            project_name=PROJECT_NAME,
            sample_id=BOOTSTRAP_SAMPLE_ID,
            bootstrap_id=config.bootstrap_id,
            project_root=project_root,
        )
        results = api.get_bootstrap_results(
            PROJECT_NAME, BOOTSTRAP_SAMPLE_ID, config.bootstrap_id, project_root
        )
        stem = f"bootstrap{SEP}{method}{SEP}{BOOTSTRAP_SAMPLE_ID}"
        for iteration in range(results.values.shape[0]):
            values[f"{stem}{SEP}completed{SEP}{iteration}"] = bool(results.completed[iteration])
            for i, feature_id in enumerate(results.feature_ids):
                for j, metric_name in enumerate(results.metric_names):
                    key = f"{stem}{SEP}{iteration}{SEP}{feature_id}{SEP}{metric_name}"
                    values[key] = encode(results.values[iteration, i, j])


def run_workflow(project_root: Path) -> dict[str, Any]:
    """Run the whole reference workflow under `project_root` and return every
    stored metric value, regression scalar and bootstrap value, flattened."""
    sample_ids = _build_project(project_root)
    feature_ids = [f.feature_id for f in api.list_features(PROJECT_NAME, project_root)]

    api.compute_regressions(
        project_name=PROJECT_NAME,
        csv_path=CSV_PATH,
        project_root=project_root,
        metric=None,  # the all-metrics sweep
        n_permutations=N_PERMUTATIONS,
        random_seed=RANDOM_SEED,
    )
    api.compute_correlations(
        project_name=PROJECT_NAME, csv_path=CSV_PATH, project_root=project_root
    )

    values: dict[str, Any] = {}
    _dump_distributions(values, project_root, sample_ids, feature_ids)
    _dump_regressions(values, project_root)
    _dump_correlations(values, project_root)
    _dump_bootstrap(values, project_root)
    return values
