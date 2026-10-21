from __future__ import annotations

import math
import queue
import threading
from concurrent.futures import CancelledError, Future, ThreadPoolExecutor
from dataclasses import dataclass
from typing import Any, Callable, Optional


class JobCancelled(CancelledError):
    pass


class CancellationToken:
    def __init__(self) -> None:
        self._event = threading.Event()

    @property
    def cancelled(self) -> bool:
        return self._event.is_set()

    def is_cancelled(self) -> bool:
        return self.cancelled

    def cancel(self) -> None:
        self._event.set()

    def raise_if_cancelled(self) -> None:
        if self.cancelled:
            raise JobCancelled()

    throw_if_cancelled = raise_if_cancelled


@dataclass(frozen=True)
class JobState:
    busy: bool
    progress: Optional[float]


@dataclass
class _ActiveJob:
    generation: int
    token: CancellationToken
    future: Optional[Future[Any]] = None


Scheduler = Callable[[int, Callable[[], None]], Any]
ProgressCallback = Callable[[float], None]
Work = Callable[[CancellationToken, ProgressCallback], Any]


class MainThreadCallbackQueue:
    def __init__(self) -> None:
        self._callbacks: queue.SimpleQueue[Callable[[], None]] = queue.SimpleQueue()

    def schedule(self, delay: int, callback: Callable[[], None]) -> None:
        if delay != 0:
            raise ValueError("queued callbacks support zero delay only")
        self._callbacks.put(callback)

    def drain(self, limit: int = 100) -> int:
        if limit < 1:
            raise ValueError("drain limit must be positive")
        count = 0
        while count < limit:
            try:
                callback = self._callbacks.get_nowait()
            except queue.Empty:
                break
            callback()
            count += 1
        return count

    def clear(self) -> int:
        count = 0
        while True:
            try:
                self._callbacks.get_nowait()
            except queue.Empty:
                return count
            count += 1


class BackgroundJobController:
    def __init__(
        self,
        scheduler: Scheduler,
        *,
        max_workers: int = 1,
        on_state_change: Optional[Callable[[JobState], None]] = None,
        thread_name_prefix: str = "mirrorsuite",
    ) -> None:
        if max_workers < 1:
            raise ValueError("max_workers must be at least one")
        self._scheduler = scheduler
        self._on_state_change = on_state_change
        self._executor = ThreadPoolExecutor(
            max_workers=max_workers, thread_name_prefix=thread_name_prefix
        )
        self._lock = threading.RLock()
        self._generation = 0
        self._active: Optional[_ActiveJob] = None
        self._busy = False
        self._progress: Optional[float] = None
        self._closed = False

    @property
    def busy(self) -> bool:
        with self._lock:
            return self._busy

    @property
    def progress(self) -> Optional[float]:
        with self._lock:
            return self._progress

    @property
    def state(self) -> JobState:
        with self._lock:
            return JobState(self._busy, self._progress)

    @property
    def closed(self) -> bool:
        with self._lock:
            return self._closed

    def submit(
        self,
        work: Work,
        *,
        on_success: Optional[Callable[[Any], None]] = None,
        on_error: Optional[Callable[[BaseException], None]] = None,
        on_cancelled: Optional[Callable[[], None]] = None,
        on_progress: Optional[ProgressCallback] = None,
    ) -> Future[Any]:
        with self._lock:
            if self._closed:
                raise RuntimeError("background job controller is shut down")
            if self._active is not None:
                self._active.token.cancel()
                if self._active.future is not None:
                    self._active.future.cancel()
            self._generation += 1
            generation = self._generation
            active = _ActiveJob(generation, CancellationToken())
            self._active = active
            self._busy = True
            self._progress = None

            def report_progress(value: float) -> None:
                numeric_value = float(value)
                if not math.isfinite(numeric_value):
                    raise ValueError("progress must be finite")
                if active.token.cancelled:
                    return
                self._schedule(
                    lambda: self._deliver_progress(
                        generation, numeric_value, on_progress
                    )
                )

            future = self._executor.submit(work, active.token, report_progress)
            active.future = future
            future.add_done_callback(
                lambda completed: self._schedule(
                    lambda: self._finish(
                        generation,
                        completed,
                        on_success,
                        on_error,
                        on_cancelled,
                    )
                )
            )
            self._schedule_state(generation)
            return future

    start = submit

    def cancel(self) -> bool:
        with self._lock:
            active = self._active
            if active is None or active.token.cancelled:
                return False
            active.token.cancel()
            if active.future is not None:
                active.future.cancel()
            return True

    def shutdown(self, wait: bool = True) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
            self._generation += 1
            if self._active is not None:
                self._active.token.cancel()
                if self._active.future is not None:
                    self._active.future.cancel()
            self._active = None
            self._busy = False
            self._progress = None
        self._executor.shutdown(wait=wait, cancel_futures=True)

    close = shutdown

    def __enter__(self) -> BackgroundJobController:
        return self

    def __exit__(self, *args: object) -> None:
        self.shutdown()

    def _schedule(self, callback: Callable[[], None]) -> None:
        with self._lock:
            if self._closed:
                return
            self._scheduler(0, callback)

    def _is_current(self, generation: int) -> bool:
        return (
            not self._closed
            and self._active is not None
            and self._active.generation == generation
        )

    def _deliver_progress(
        self,
        generation: int,
        value: float,
        callback: Optional[ProgressCallback],
    ) -> None:
        with self._lock:
            if not self._is_current(generation):
                return
            active = self._active
            if active is None or active.token.cancelled:
                return
            self._progress = value
            state = JobState(self._busy, self._progress)
        if callback is not None:
            callback(value)
        if self._on_state_change is not None:
            self._on_state_change(state)

    def _finish(
        self,
        generation: int,
        future: Future[Any],
        on_success: Optional[Callable[[Any], None]],
        on_error: Optional[Callable[[BaseException], None]],
        on_cancelled: Optional[Callable[[], None]],
    ) -> None:
        with self._lock:
            if not self._is_current(generation):
                return
            active = self._active
            cancelled = active is not None and active.token.cancelled
            self._active = None
            self._busy = False
            self._progress = None
            state = JobState(False, None)
        if future.cancelled():
            cancelled = True
            error: Optional[BaseException] = None
        else:
            error = future.exception()
            if isinstance(error, CancelledError):
                cancelled = True
            result = None if error is not None else future.result()
        if cancelled:
            if on_cancelled is not None:
                on_cancelled()
        elif error is not None:
            if on_error is not None:
                on_error(error)
        elif on_success is not None:
            on_success(result)
        if self._on_state_change is not None:
            self._on_state_change(state)

    def _schedule_state(self, generation: int) -> None:
        if self._on_state_change is None:
            return

        def deliver() -> None:
            with self._lock:
                if not self._is_current(generation):
                    return
                state = JobState(self._busy, self._progress)
            if self._on_state_change is not None:
                self._on_state_change(state)

        self._schedule(deliver)
