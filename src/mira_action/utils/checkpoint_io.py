"""Transactional checkpoint writes for shared filesystems."""

import logging
import os
from pathlib import Path
import tempfile
import time

import torch

logger = logging.getLogger(__name__)


class _ChunkedWriter:
    """Handle short writes and bound requests sent to the filesystem."""

    def __init__(self, file):
        self.file = file

    def write(self, data):
        view = memoryview(data)
        offset = 0
        while offset < len(view):
            written = self.file.write(view[offset : offset + 8 * 1024 * 1024])
            if written is None or written <= 0:
                raise OSError("Checkpoint write made no progress")
            offset += written
        return offset

    def flush(self):
        self.file.flush()


def atomic_torch_save(payload, path, *, attempts=3, zipfile_serialization=True):
    """Write to a private temporary file and publish the checkpoint atomically."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    for attempt in range(attempts):
        fd, temporary = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
        try:
            with os.fdopen(fd, "wb", buffering=0) as file:
                torch.save(
                    payload,
                    _ChunkedWriter(file),
                    _use_new_zipfile_serialization=zipfile_serialization,
                )
                file.flush()
                os.fsync(file.fileno())
            os.replace(temporary, path)
            return
        except (OSError, RuntimeError) as exc:
            logger.warning(
                "Checkpoint write attempt %d/%d failed for %s: %r", attempt + 1, attempts, path, exc
            )
            if attempt + 1 == attempts:
                raise
            time.sleep(attempt + 1)
        finally:
            if os.path.exists(temporary):
                os.unlink(temporary)
