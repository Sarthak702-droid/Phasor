"""Crash- and reader-safe model artifact writes (artifacts live on a volume shared by the API and ML worker)."""

from __future__ import annotations

import os
import tempfile
from pathlib import Path
from typing import Any

import joblib


def atomic_joblib_dump(obj: Any, path: str | Path, **kwargs: Any) -> Path:
    """Write to a temp file in the same directory, fsync, then os.replace().

    Readers see either the old or the new file, never a truncated one.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "wb") as fh:
            joblib.dump(obj, fh, **kwargs)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise
    return path
