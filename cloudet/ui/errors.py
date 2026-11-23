"""One place where the GUI reports an unexpected exception.

A user action runs under :meth:`CloudetAppWindow._guard` (or a dialog's own
slot wrapper); an exception there must not kill the window, so it is caught,
printed and shown in the status bar. Caught that way it would also pass
unnoticed in a test, so every such site calls :func:`report_exception`, and
the test suite listens (``tests/conftest.py``) and fails the test.

:class:`UserError` is the exception for a refusal meant for the user ("not a
multi-scan project", "select a group first"), and :class:`OSError` /
:class:`MemoryError` ones the computer raises (disk full, file gone, out of
memory): these are shown, not reported.
"""

from __future__ import annotations

import threading
import traceback
from typing import Callable

__all__ = ["EXPECTED", "UserError", "add_listener", "report_exception"]

Listener = Callable[[str, BaseException], None]

_listeners: list[Listener] = []
_lock = threading.Lock()


class UserError(ValueError):
    """A refusal shown to the user ("select a group first"); not a bug, so not
    reported. A ValueError, so code that catches those keeps catching it."""


# Shown to the user without a traceback; not a bug of cloudet.
EXPECTED = (UserError, OSError, MemoryError)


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
