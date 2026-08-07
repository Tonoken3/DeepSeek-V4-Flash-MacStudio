"""Bounded single-worker queue for MLX inference requests."""

from dataclasses import dataclass, field
from queue import Full, Queue
from threading import Event, Lock, Thread
from typing import Any, Callable, Optional


class QueueBusyError(RuntimeError):
    """Raised when no pending inference slot is available."""


class QueueWaitTimeoutError(TimeoutError):
    """Raised when a request waits too long for inference completion."""


@dataclass
class _InferenceJob:
    function: Callable[[], Any]
    done: Event = field(default_factory=Event)
    cancelled: Event = field(default_factory=Event)
    result: Any = None
    error: Optional[BaseException] = None


class InferenceQueue:
    """Accept concurrent callers while running exactly one inference at a time."""

    def __init__(self, *, max_pending: int, wait_timeout: float):
        if max_pending < 1:
            raise ValueError("max_pending must be at least 1")
        if wait_timeout <= 0:
            raise ValueError("wait_timeout must be positive")

        self.max_pending = max_pending
        self.wait_timeout = wait_timeout
        self._queue = Queue(maxsize=max_pending)
        self._state_lock = Lock()
        self._busy = False
        self._shutdown = Event()
        self._worker = Thread(
            target=self._run,
            name="mlx-inference-worker",
            daemon=True,
        )
        self._worker.start()

    def submit(self, function: Callable[[], Any], *, timeout: Optional[float] = None):
        job = _InferenceJob(function=function)
        try:
            self._queue.put_nowait(job)
        except Full as exc:
            raise QueueBusyError("inference queue is full") from exc

        wait_timeout = self.wait_timeout if timeout is None else timeout
        if not job.done.wait(wait_timeout):
            job.cancelled.set()
            raise QueueWaitTimeoutError("timed out waiting for inference")
        if job.error is not None:
            raise job.error
        return job.result

    def snapshot(self):
        with self._state_lock:
            busy = self._busy
        return {
            "busy": busy,
            "queue_depth": self._queue.qsize(),
            "queue_capacity": self.max_pending,
        }

    def shutdown(self, *, timeout: float = 5):
        self._shutdown.set()
        try:
            self._queue.put_nowait(None)
        except Full:
            pass
        self._worker.join(timeout)

    def _run(self):
        while not self._shutdown.is_set():
            job = self._queue.get()
            try:
                if job is None:
                    return
                if job.cancelled.is_set():
                    job.done.set()
                    continue
                with self._state_lock:
                    self._busy = True
                try:
                    job.result = job.function()
                except BaseException as exc:
                    job.error = exc
                finally:
                    with self._state_lock:
                        self._busy = False
                    job.done.set()
            finally:
                self._queue.task_done()
