"""The one canonical-JSON + blake2b incantation, shared by every identity
hash in the package: `features.identity.feature_identity_hash`,
`pipeline.bin_range.bin_range_hash` and `pipeline.metrics.metric_identity_hash`.

Three subsystems need the same thing -- a short, deterministic digest of a
small JSON-able payload -- and they must agree on *how* it is computed, not
just that each does something hash-shaped. Hence one module at `core/`
level rather than a helper inside any of them.

INVARIANT: `canonical_json` uses `json.dumps`' DEFAULT separators (", " and
": "). They are part of the stored schema, not a style choice. Passing
`separators=(",", ":")` to produce compacter JSON changes the bytes being
hashed, and therefore every digest ever written: every feature in every
existing project would read as stale and the whole pipeline would re-run on
upgrade. `tests/unit/test_distributions.py` pins real digests against this.

A digest here is an identity, never a checksum of file contents -- it says
"this is the same definition", not "these are the same bytes". File
checksums are sha256 and live elsewhere (`core.io.pack`, and the sample
`raw_sha256`).
"""

import hashlib
import json
from typing import Any

DIGEST_SIZE = 16


def canonical_json(payload: Any) -> str:
    """`payload` as JSON with sorted keys, the exact string that gets hashed.

    Separate from `content_hash` so a caller can log or test the bytes that
    produced a digest -- debugging a hash mismatch means looking at what went
    in, and a 32-character digest says nothing on its own.
    """
    return json.dumps(payload, sort_keys=True)


def content_hash(payload: Any) -> str:
    """A 32-character blake2b digest of `canonical_json(payload)`."""
    return hashlib.blake2b(canonical_json(payload).encode(), digest_size=DIGEST_SIZE).hexdigest()
