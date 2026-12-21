from datetime import UTC, datetime
from pathlib import Path

from pydantic import BaseModel, Field, field_serializer


class ProjectConfig(BaseModel):
    name: str
    # Runtime only, excluded from the JSON: a project must stay movable as a
    # whole, and a stored root is wrong the moment the directory is copied to
    # another machine or opened from a different working directory. The
    # loader fills it in from the directory it actually opened. Pre-1.2.0
    # registries carry a "root" key, which Pydantic ignores on the way in.
    root: Path = Field(exclude=True)
    created_at_utc: datetime = Field(default_factory=lambda: datetime.now(UTC))
    created_at_dst: datetime = Field(
        default_factory=lambda: datetime.now().astimezone(),
        description="created_at_utc, expressed in the creating machine's local time.",
    )
    updated_at_utc: datetime = Field(default_factory=lambda: datetime.now(UTC))
    updated_at_dst: datetime = Field(
        default_factory=lambda: datetime.now().astimezone(),
        description="updated_at_utc, expressed in the creating machine's local time.",
    )
    description: str | None = None

    @field_serializer(
        "created_at_utc", "created_at_dst", "updated_at_utc", "updated_at_dst", when_used="json"
    )
    def _serialize_datetime(self, value: datetime) -> str:
        """Always use an explicit UTC offset (+00:00), never Pydantic's default 'Z'."""
        return value.isoformat()


def resolved_sample_path(path: Path | str) -> Path:
    """A sample path as an absolute, comparable path.

    `expanduser` first, and that is the load-bearing part: a pre-1.2.0
    registry can hold a literal "~/..." string, and `Path.resolve()` alone
    turns that into "<cwd>/~/..." rather than the home directory. Comparing
    one of those against a freshly normalised path never matches, so
    re-registering the same file would silently add a duplicate sample and
    opening it would fail with the file sitting right there.
    """
    return Path(path).expanduser().resolve()


class SampleConfig(BaseModel):
    sample_id: str
    path: Path
    sample_name: str | None = None
    sample_stem: str | None = None
    # every other field a filename scheme captured (see project.filename_scheme),
    # e.g. {"layer": "2"} -- empty for a sample registered without a scheme
    name_parts: dict[str, str] = {}
    results_path: Path | None = None
    # sha256 of the raw file's bytes, computed once at first processing.
    # A checksum, not one of the blake2b identity hashes: it answers "are
    # these the same bytes", which is what detects a file replaced in place.
    raw_sha256: str | None = None
    raw_size: int | None = None
    processed_at_utc: datetime | None = None
    processed_at_dst: datetime | None = None

    @field_serializer("processed_at_utc", "processed_at_dst", when_used="json")
    def _serialize_processed_at(self, value: datetime | None) -> str | None:
        """Always use an explicit UTC offset (+00:00), never Pydantic's default 'Z'."""
        return value.isoformat() if value is not None else None


class FeatureConfig(BaseModel):
    feature_id: str
    expression: str
    feature_name: str | None = None


class BootstrapConfig(BaseModel):
    bootstrap_id: str
    method: str
    npix: int | None = None
    pct: float | None = None
    n_iterations: int
    base_seed: int
    shuffle: bool = False
    # Part of the run's IDENTITY (see Registry.add_bootstrap_config), so two
    # methods get two bootstrap ids rather than overwriting each other. The
    # default must stay "skewness_adaptive": it is what every pre-1.2.0
    # registry implicitly used, so an old config deserialises to the same
    # identity it had and keeps its existing run.
    bin_range_method: str = "skewness_adaptive"
    # Also part of the identity, and for the same reason defaulted to what
    # every earlier registry implicitly used ("equal", 1.2.0's binning), so
    # an existing config keeps its id and its run.
    bin_width_rule: str = "equal"
