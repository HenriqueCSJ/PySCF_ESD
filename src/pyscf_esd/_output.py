"""Timed CLI progress on stderr, separate from final output on stdout."""

from contextlib import contextmanager
from contextvars import ContextVar
import sys
from time import perf_counter


def add_verbosity_argument(parser):
    """Add the four shared CLI verbosity levels, defaulting to timed stages."""
    parser.add_argument(
        "--verbosity", type=int, choices=range(4), metavar="0–3", default=1,
        help="0 final results only, 1 timed stages (default), 2 iteration details, 3 native PySCF logs",
    )


class Progress:
    """Write elapsed-time events to stderr at the selected verbosity level."""

    def __init__(self, verbosity: int, title: str):
        self.verbosity = verbosity
        self.started = perf_counter()
        if verbosity:
            print(f"\nPySCF ESD  |  {title}\n{'─' * 52}", file=sys.stderr, flush=True)

    @property
    def elapsed(self) -> float:
        """Return monotonic wall time in seconds since progress was started."""
        return perf_counter() - self.started

    def __call__(self, message: str, level: int = 1):
        if self.verbosity >= level:
            print(f"  {self.elapsed:8.2f} s  {'· ' if level > 1 else ''}{message}",
                  file=sys.stderr, flush=True)

    def done(self, message: str = "Completed"):
        """Write the final stage message and total wall time at levels 1–3."""
        self(f"{message}  |  total wall time {self.elapsed:.2f} s")


_ACTIVE_PROGRESS = ContextVar("pyscf_esd_progress", default=None)


@contextmanager
def using_progress(progress):
    """Bind progress to downstream calls and restore the previous context on exit."""
    token = _ACTIVE_PROGRESS.set(progress)
    try:
        yield
    finally:
        _ACTIVE_PROGRESS.reset(token)


def report_progress(message: str, level: int = 1):
    """Emit an event to the active CLI reporter, if one is bound."""
    progress = _ACTIVE_PROGRESS.get()
    if progress is not None:
        progress(message, level)


def configure_pyscf_logging(mol):
    """Enable native PySCF logging on stderr for CLI level 3."""
    progress = _ACTIVE_PROGRESS.get()
    if progress is not None and progress.verbosity >= 3:
        # PySCF objects inherit both fields from Mole. Keep native logs on
        # stderr so redirected stdout still contains the final result.
        mol.stdout = sys.stderr
        mol.verbose = 4
