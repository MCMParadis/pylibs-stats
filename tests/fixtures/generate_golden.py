"""Write `golden_v1_1_0.json` from the reference workflow.

    python tests/fixtures/generate_golden.py [--out PATH] [--work-dir DIR]

Run once, against 1.1.0 code, before release 1.2.0 touches anything. It is
kept in the tree so the fixture is reproducible, NOT so it can be re-run to
make a failing comparison pass: a value that moves is either a bug or a
sanctioned change that `test_golden_values.py` maps old name to new name
explicitly. Regenerating instead of mapping destroys the only evidence the
release has that it changed nothing it did not mean to.

Not collected by pytest: the filename does not match `test_*.py`.
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from tests.fixtures.golden_workflow import (  # noqa: E402  (needs the path above)
    FIXTURE_PATH,
    data_available,
    run_workflow,
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=FIXTURE_PATH)
    parser.add_argument(
        "--work-dir",
        type=Path,
        default=None,
        help="Where to build the throwaway project. Defaults to a temp directory.",
    )
    args = parser.parse_args()

    if not data_available():
        print("data/dataset1 is not present -- nothing to generate.", file=sys.stderr)
        return 1

    with tempfile.TemporaryDirectory() as tmp:
        project_root = (args.work_dir or Path(tmp)) / "golden"
        values = run_workflow(project_root)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(values, indent=1, sort_keys=True, allow_nan=False) + "\n")
    print(f"Wrote {args.out} ({len(values)} values, {args.out.stat().st_size / 1e6:.1f} MB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
