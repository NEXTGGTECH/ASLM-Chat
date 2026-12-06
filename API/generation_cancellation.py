# Copyright NEXTGGTECH. Elastic License 2.0.

from contextlib import contextmanager
from contextvars import ContextVar
from threading import Event

_generation_stop: ContextVar[Event | None] = ContextVar("generation_stop", default=None)


# Use a job's own stop flag throughout its adapter calls, including title generation.
@contextmanager
def cancellation_scope(stop: Event):
    token = _generation_stop.set(stop)
    try:
        yield
    finally:
        _generation_stop.reset(token)


# Adapter cancellation shared by legacy callers and scoped to individual background turns.
class CancellationSignal:
    # Keep the legacy flag available to calls that do not have a job scope.
    def __init__(self) -> None:
        self._legacy_stop = Event()

    # Read the flag owned by the current caller.
    def is_set(self) -> bool:
        return (_generation_stop.get() or self._legacy_stop).is_set()

    # Set the legacy flag from its explicit abort route.
    def set(self) -> None:
        self._legacy_stop.set()

    # Reset the legacy flag at adapter entry. A job's cancel request survives adapter setup.
    def clear(self) -> None:
        if _generation_stop.get() is None:
            self._legacy_stop.clear()
