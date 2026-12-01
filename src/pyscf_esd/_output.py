"""Plain-text, stream-safe progress for the command-line workflows."""

from contextlib import contextmanager
from contextvars import ContextVar
import sys
from time import perf_counter


def add_verbosity_argument(parser):
    parser.add_argument(
        "--verbosity", type=int, choices=range(4), metavar="0–3", default=1,
        help="0 final results only, 1 timed stages (default), 2 iteration details, 3 native PySCF logs",
    )


class Progress:
    def __init__(self, verbosity: int, title: str):
        self.verbosity = verbosity
        self.started = perf_counter()
        if verbosity:
            print(f"\nPySCF ESD  |  {title}\n{'─' * 52}", file=sys.stderr, flush=True)

    @property
    def elapsed(self) -> float:
        return perf_counter() - self.started

    def __call__(self, message: str, level: int = 1):
        if self.verbosity >= level:
            print(f"  {self.elapsed:8.2f} s  {'· ' if level > 1 else ''}{message}",
                  file=sys.stderr, flush=True)

    def done(self, message: str = "Completed"):
        self(f"{message}  |  total wall time {self.elapsed:.2f} s")


_ACTIVE_PROGRESS = ContextVar("pyscf_esd_progress", default=None)


@contextmanager
def using_progress(progress):
    """Bind CLI presentation to this run without changing electronic settings."""
    token = _ACTIVE_PROGRESS.set(progress)
    try:
        yield
    finally:
        _ACTIVE_PROGRESS.reset(token)


def report_progress(message: str, level: int = 1):
    progress = _ACTIVE_PROGRESS.get()
    if progress is not None:
        progress(message, level)


def configure_pyscf_logging(mol):
    progress = _ACTIVE_PROGRESS.get()
    if progress is not None and progress.verbosity >= 3:
        # PySCF objects inherit both fields from Mole. Keep native logs on
        # stderr so redirected stdout still contains the final result.
        mol.stdout = sys.stderr
        mol.verbose = 4
