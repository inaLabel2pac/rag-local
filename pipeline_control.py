"""Cooperative request cancellation and factual stage events (no invented progress)."""
import threading
import time
from contextlib import contextmanager
from contextvars import ContextVar

_CURRENT = ContextVar("pipeline_control", default=None)


def current_control():
    return _CURRENT.get()


@contextmanager
def use_control(control):
    token = _CURRENT.set(control)
    try:
        yield
    finally:
        _CURRENT.reset(token)


class PipelineCancelled(Exception):
    pass


class PipelineControl:
    def __init__(self, emit=None, timeout=600):
        self.emit = emit or (lambda event: None)
        self.cancelled = threading.Event()
        self.started = time.monotonic()
        self.deadline = self.started + timeout

    def check(self):
        if self.cancelled.is_set():
            raise PipelineCancelled("Запрос отменён")
        if time.monotonic() >= self.deadline:
            raise PipelineCancelled("Истёк бюджет времени запроса")

    def stage(self, name):
        self.check()
        self.emit({"type": "stage", "stage": name,
                   "elapsed_ms": round((time.monotonic() - self.started) * 1000, 3)})
        self.check()


def stage(control, name):
    if control is not None:
        control.stage(name)
