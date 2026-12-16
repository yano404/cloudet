"""Keep the selected device local to one Measure worker calculation."""

from contextvars import ContextVar


_backend = ContextVar("measure_compute_backend", default="auto")


def measure_compute_backend() -> str:
    """Return the device requested for new fits in the current Measure worker."""
    return _backend.get()


def with_measure_compute_backend(backend, calculate):
    """Bind a captured device while the supplied calculation runs."""
    def run(*args, **kwargs):
        previous = _backend.set(backend)
        try:
            return calculate(*args, **kwargs)
        finally:
            _backend.reset(previous)

    return run
