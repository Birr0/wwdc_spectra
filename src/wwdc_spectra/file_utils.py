"""Shared file utilities for preparation, training and analysis."""

import hashlib
from pathlib import Path


def file_sha256(path):
    """Return a file's SHA-256 fingerprint, reading it in 1 MiB blocks."""
    h = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()
