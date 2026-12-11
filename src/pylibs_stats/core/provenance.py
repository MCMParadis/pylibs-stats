"""What produced a result: the package, the code it was running, and the
environment around it.

The hashes elsewhere in this package answer "is this still the same
definition". This answers the different question "what actually ran", which
no hash can: the same feature and metric definitions give different numbers
under a different NumPy, and a result from an editable checkout with
uncommitted changes is not reproducible from any commit.

INVARIANT: git state is read from the PACKAGE SOURCE directory, never the
current working directory. `io.pack` used to record `_git_provenance(Path.
cwd())`, which describes whatever repository the user happened to launch
from -- with a project outside the repo, that is some unrelated repo, or
none. Where the code lives is what matters.

`environment_hash` deliberately excludes `hostname` and `recorded_at_utc`,
so two machines running the same code in the same environment produce the
same hash and a project's provenance block stays small. Both fields are
still kept in the record itself, where they identify one particular run.
"""

import platform
import socket
import subprocess
from datetime import UTC, datetime
from functools import lru_cache
from importlib import metadata
from pathlib import Path
from typing import Any

from pylibs_stats.core.hashing import content_hash
from pylibs_stats.core.logging import get_logger

logger = get_logger(__name__)

DISTRIBUTION_NAME = "pylibs-stats"
# Dependencies whose version can move a stored number. Not the whole
# environment: a lock file is the tool for that, and a record that changes
# whenever any unrelated package is upgraded would make every run look new.
TRACKED_DEPENDENCIES = ("numpy", "scipy", "zarr", "pydantic", "matplotlib")

# Excluded from the hash: they identify a run, not an environment.
_UNHASHED_FIELDS = frozenset({"hostname", "recorded_at_utc"})


def package_source_dir() -> Path:
    """The directory the package itself is imported from."""
    return Path(__file__).resolve().parent.parent


def _git_state(source_dir: Path) -> dict[str, Any]:
    """`sha`, `dirty` and `branch` of the repository the package lives in.

    Best-effort: an installed wheel is not in a repository and gets None for
    all three, which is the honest answer rather than an error.
    """
    state: dict[str, Any] = {"git_sha": None, "git_dirty": None, "git_branch": None}
    commands = {
        "git_sha": ["git", "rev-parse", "HEAD"],
        "git_branch": ["git", "rev-parse", "--abbrev-ref", "HEAD"],
    }
    try:
        for key, command in commands.items():
            result = subprocess.run(
                command, cwd=source_dir, capture_output=True, text=True, check=False
            )
            if result.returncode != 0:
                return state
            state[key] = result.stdout.strip()
        status = subprocess.run(
            ["git", "status", "--porcelain"],
            cwd=source_dir,
            capture_output=True,
            text=True,
            check=False,
        )
        state["git_dirty"] = bool(status.stdout.strip()) if status.returncode == 0 else None
    except (FileNotFoundError, OSError):  # git absent, or not executable here
        return {"git_sha": None, "git_dirty": None, "git_branch": None}
    return state


def _install_mode(source_dir: Path) -> str:
    """ "editable" when the package is imported from a source checkout,
    "wheel" when it is inside a site-packages tree, else "unknown"."""
    parts = source_dir.parts
    if "site-packages" in parts or "dist-packages" in parts:
        return "wheel"
    if (source_dir.parent.parent / "pyproject.toml").is_file():
        return "editable"
    return "unknown"


def _version_of(name: str) -> str | None:
    try:
        return metadata.version(name)
    except metadata.PackageNotFoundError:
        return None


@lru_cache(maxsize=1)
def _static_record() -> dict[str, Any]:
    """Everything that cannot change within one process, computed once.

    Subprocess calls to git are not free, and a batch run stamps every
    result group it writes.
    """
    source_dir = package_source_dir()
    record: dict[str, Any] = {
        "pylibs_stats_version": _version_of(DISTRIBUTION_NAME),
        "install_mode": _install_mode(source_dir),
        "python_version": platform.python_version(),
        "platform": platform.platform(),
    }
    record.update(_git_state(source_dir))
    record.update({name: _version_of(name) for name in TRACKED_DEPENDENCIES})
    return record


def environment_record() -> dict[str, Any]:
    """What is running, now. See the module docstring for what is and is not
    in it, and why."""
    return {
        **_static_record(),
        "hostname": socket.gethostname(),
        "recorded_at_utc": datetime.now(UTC).isoformat(),
    }


def environment_hash(record: dict[str, Any] | None = None) -> str:
    """Identity of an environment: the record without the two fields that
    identify a particular run."""
    source = record if record is not None else environment_record()
    return content_hash({k: v for k, v in source.items() if k not in _UNHASHED_FIELDS})


def file_sha256(path: Path, chunk_size: int = 1 << 20) -> str:
    """sha256 of a file, read in chunks.

    A real acquisition is tens of megabytes and a batch has twenty of them,
    so this never loads a whole file. Note this is a CHECKSUM of bytes, not
    one of the blake2b identity hashes elsewhere in the package -- it
    answers "are these the same bytes", not "is this the same definition".
    """
    import hashlib

    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        while chunk := handle.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()
