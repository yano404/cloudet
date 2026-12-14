"""Publish unexpected GUI exceptions with their tracebacks to registered listeners."""

from __future__ import annotations

import threading
import traceback
from typing import Callable

from cloudet.core.calculation_errors import CalculationRefused

__all__ = ["EXPECTED", "UserError", "add_listener", "report_exception"]

Listener = Callable[[str, BaseException], None]

_listeners: list[Listener] = []
_lock = threading.Lock()


class UserError(CalculationRefused):
    """A refusal shown to the user ("select a group first"); not a bug, so not
    reported. A ValueError, so code that catches those keeps catching it."""

    def __init__(self, message, *, details=""):
        super().__init__(message)
        self.details = details


# Shown to the user without a traceback; not a bug of cloudet.
EXPECTED = (CalculationRefused, OSError, MemoryError)


def add_listener(fn: Listener) -> Callable[[], None]:
    """Call ``fn(where, exc)`` for every reported exception; returns the remover."""
    with _lock:
        _listeners.append(fn)

    def remove() -> None:
        with _lock:
            if fn in _listeners:
                _listeners.remove(fn)

    return remove


def report_exception(exc: BaseException, where: str = "") -> None:
    """Print ``exc`` with its traceback and tell the listeners (any thread).

    An :data:`EXPECTED` exception is neither printed nor reported."""
    if isinstance(exc, EXPECTED):
        return
    traceback.print_exception(type(exc), exc, exc.__traceback__)
    with _lock:
        listeners = list(_listeners)
    for fn in listeners:
        fn(where, exc)
