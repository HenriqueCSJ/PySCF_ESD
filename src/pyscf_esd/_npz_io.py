"""Atomic persistence for prepared numerical inputs."""

import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np


def _atomic_savez(path, **arrays):
    """Finish writing the archive before replacing its destination."""
    path = Path(path)
    temporary = None
    try:
        with NamedTemporaryFile(dir=path.parent, prefix=".pyscf-esd-", suffix=".npz", delete=False) as stream:
            temporary = Path(stream.name)
            np.savez_compressed(stream, **arrays)
            stream.flush()
            os.fsync(stream.fileno())
        temporary.replace(path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
