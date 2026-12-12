# Copyright NEXTGGTECH. Elastic License 2.0.

from __future__ import annotations

import errno
import json
import os
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import monotonic, sleep, time
from typing import Any

# Bridge requests run in separate processes, so the cleanup interval is recorded on disk.
MAX_AGE_SECONDS = 12 * 60 * 60
PRUNE_INTERVAL_SECONDS = 60 * 60


# Use short waits on Windows so parallel document requests do not sleep a full second on each collision.
def _lock_windows(fd: int) -> None:
    import msvcrt

    deadline = monotonic() + 10
    while True:
        try:
            msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
            return
        except OSError as exc:
            if exc.errno != errno.EACCES or monotonic() >= deadline:
                raise
            sleep(0.01)


# Serialize expiry checks and file replacement so a cleanup cannot unlink a concurrent refresh.
@contextmanager
def _lock(directory: Path) -> Iterator[None]:
    with (directory / ".lock").open("a+b") as stream:
        if os.name == "nt":
            stream.seek(0)
            _lock_windows(stream.fileno())
        else:
            import fcntl

            fcntl.flock(stream.fileno(), fcntl.LOCK_EX)
        yield


# Remove a file whose write time belongs to an expired snapshot.
def _discard_expired(path: Path, cutoff: float) -> bool:
    try:
        if path.stat().st_mtime > cutoff:
            return False
        path.unlink(missing_ok=True)
    except FileNotFoundError:
        # A missing entry is already unavailable to readers.
        pass
    return True


# Read a fresh snapshot without renewing its lifetime on access.
def read_json(path: Path) -> dict[str, Any] | None:
    try:
        with _lock(path.parent):
            if _discard_expired(path, time() - MAX_AGE_SECONDS):
                return None
            data = json.loads(path.read_text(encoding="utf-8"))
            return data if isinstance(data, dict) else None
    except (OSError, ValueError):
        # Treat unavailable or damaged snapshots as misses so a live response can replace them.
        return None


# Publish a complete file and use its write time as the start of the new cache lifetime.
def write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    scratch = None
    try:
        with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, suffix=".tmp", delete=False) as stream:
            scratch = Path(stream.name)
            stream.write(text)
        with _lock(path.parent):
            scratch.replace(path)
    finally:
        if scratch is not None:
            scratch.unlink(missing_ok=True)


# Keep a rendered preview recently handed to the host without changing the catalog snapshot's age.
def reuse_preview(path: Path) -> bool:
    try:
        with _lock(path.parent):
            if not path.is_file():
                return False
            os.utime(path, None)
        return True
    except OSError:
        # Missing or unusable previews can be regenerated from a fresh provider response.
        return False


# Sweep old entries, including abandoned queries, at most once per hour for this directory.
def prune(
    directory: Path,
    pattern: str,
    max_age: int = MAX_AGE_SECONDS,
    *,
    keep: Callable[[], set[Path]] | None = None,
) -> None:
    try:
        with _lock(directory):
            stamp = directory / ".last-prune"
            now = time()
            if stamp.exists() and stamp.stat().st_mtime > now - PRUNE_INTERVAL_SECONDS:
                return
            protected = keep() if keep else set()
            for path in directory.glob(pattern):
                if path in protected:
                    continue
                try:
                    _discard_expired(path, now - max_age)
                except OSError:
                    # A busy entry can be retried on its next access or sweep.
                    continue
            stamp.touch()
    except OSError:
        # Cache cleanup is optional when a directory is missing or inaccessible.
        return
