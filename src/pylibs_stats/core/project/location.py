"""Where a project lives, decided in one place.

Every project-scoped `core.api` function used to inline the same two lines
-- `DEFAULT_PROJECTS_DIR / project_name` -- about forty times, which made
the default silently cwd-relative: the same command run from a different
directory addressed a different project, and a project moved to another
machine could not be found at all. This module is the single answer to
"which directory is this project in", so the rule can be stated, logged and
changed in one place.

Resolution order, first match wins:

1. an explicit path -- the `project_root` argument, the CLI's `--root`, the
   DSL's `project_root`. Always obeyed, never second-guessed;
2. the `PYLIBS_STATS_PROJECTS_DIR` environment variable, as the parent
   directory of named projects. This is the knob for a shared or mounted
   projects directory, and for a Snakemake rule that must address the same
   project from whatever working directory a job happens to start in;
3. `<repo>/projects/<name>` when the package is running from a git checkout
   (an editable install), detected from the package's own location rather
   than the cwd, so `pylibs-stats project ...` means the same project from
   anywhere in the repo;
4. `./projects/<name>`, the historical behaviour, for an installed wheel.

The resolved path is NOT recorded inside the project: a project directory
has to stay movable as a whole (see `ProjectConfig.root`, which is now a
runtime field rather than a stored one).
"""

import os
from pathlib import Path

from pylibs_stats.core.logging import get_logger

logger = get_logger(__name__)

PROJECTS_DIR_ENV_VAR = "PYLIBS_STATS_PROJECTS_DIR"
DEFAULT_PROJECTS_DIRNAME = "projects"


def repo_projects_dir() -> Path | None:
    """`<repo>/projects` when this package is an editable install from a git
    checkout, else None.

    Detected from the package's own path -- `<repo>/src/pylibs_stats/core/
    project/location.py` -- and confirmed by a `.git` entry, so an installed
    wheel inside a site-packages tree never matches. `.git` may be a file
    rather than a directory inside a worktree, which `exists` covers.
    """
    repo_root = Path(__file__).resolve().parents[4]
    if (repo_root / ".git").exists() and (repo_root / "src" / "pylibs_stats").is_dir():
        return repo_root / DEFAULT_PROJECTS_DIRNAME
    return None


def resolve_project_root(project_name: str, project_root: Path | str | None = None) -> Path:
    """The directory `project_name` lives in. See this module's docstring
    for the order; the rule that fired is logged at DEBUG.

    That DEBUG line reaches the console only, and only under `--debug`: it
    is emitted before `Project.load` has pointed the file handler at the
    project, so it cannot appear in that project's own `pylibs_stats.log`.
    """
    if project_root is not None:
        resolved = Path(project_root)
        logger.debug("Project %r root from an explicit argument: %s", project_name, resolved)
        return resolved

    from_env = os.environ.get(PROJECTS_DIR_ENV_VAR)
    if from_env:
        resolved = Path(from_env) / project_name
        logger.debug("Project %r root from %s: %s", project_name, PROJECTS_DIR_ENV_VAR, resolved)
        return resolved

    repo_dir = repo_projects_dir()
    if repo_dir is not None:
        resolved = repo_dir / project_name
        logger.debug("Project %r root from the git checkout: %s", project_name, resolved)
        return resolved

    resolved = Path(DEFAULT_PROJECTS_DIRNAME) / project_name
    logger.debug("Project %r root relative to the working directory: %s", project_name, resolved)
    return resolved


# Filesystem types where flock may be local to one host, or unsupported.
_NETWORK_FILESYSTEMS = frozenset({"nfs", "nfs4", "cifs", "smb3", "smbfs", "fuse.sshfs", "afs"})
_WARNED_NETWORK_ROOTS: set[str] = set()


def warn_if_network_filesystem(project_root: Path) -> str | None:
    """Warn once per root if it looks like a network mount.

    `Registry._locked_update` serialises concurrent writers with `flock`.
    On NFS or SMB that lock may be advisory only within one host, or absent
    entirely, so two machines writing one project can lose each other's
    updates -- `save()` rewrites the whole file. The locking is deliberately
    NOT redesigned here: this says so out loud instead of failing silently.

    Best-effort and Linux-only: it reads /proc/mounts, and returns the
    filesystem type it warned about, or None. Anywhere without /proc/mounts
    it simply says nothing rather than guessing.
    """
    mounts = Path("/proc/mounts")
    if not mounts.exists():
        return None
    try:
        resolved = Path(project_root).expanduser().resolve()
        entries = []
        for line in mounts.read_text().splitlines():
            parts = line.split()
            if len(parts) >= 3:
                entries.append((Path(parts[1]), parts[2]))
    except OSError:
        return None

    # the longest mount point that is a parent of the root is the one it is on
    best: tuple[Path, str] | None = None
    for mount_point, fs_type in entries:
        if resolved == mount_point or resolved.is_relative_to(mount_point):
            if best is None or len(str(mount_point)) > len(str(best[0])):
                best = (mount_point, fs_type)
    if best is None or best[1] not in _NETWORK_FILESYSTEMS:
        return None

    key = str(resolved)
    if key not in _WARNED_NETWORK_ROOTS:
        _WARNED_NETWORK_ROOTS.add(key)
        logger.warning(
            "Project %s is on a %s mount. The registry lock (flock) may not be honoured "
            "across hosts there, so concurrent writers on different machines can lose each "
            "other's updates. Run concurrent work on one host, or use snapshots.",
            resolved,
            best[1],
        )
    return best[1]
