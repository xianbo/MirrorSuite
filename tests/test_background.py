import threading
import time
from collections import deque

import pytest

from mirrorsuite.background import BackgroundJobController, JobCancelled, JobState, MainThreadCallbackQueue


class Scheduler:
    def __init__(self) -> None:
        self.callbacks = deque()
        self.calling_threads = []

    def __call__(self, delay, callback) -> None:
        assert delay == 0
        self.calling_threads.append(threading.get_ident())
        self.callbacks.append(callback)

    def run(self) -> None:
        while self.callbacks:
            self.callbacks.popleft()()


def wait_for_callbacks(scheduler: Scheduler, count: int = 1) -> None:
    deadline = time.monotonic() + 2
    while len(scheduler.callbacks) < count and time.monotonic() < deadline:
        time.sleep(0.001)
    assert len(scheduler.callbacks) >= count


def test_success_and_progress_are_delivered_by_scheduler() -> None:
    scheduler = Scheduler()
    results = []
    progress = []
    states = []
    controller = BackgroundJobController(scheduler, on_state_change=states.append)

    future = controller.submit(
        lambda token, report: (report(0.25), token.cancelled, 42)[-1],
        on_success=results.append,
        on_progress=progress.append,
    )
    assert controller.busy
    assert controller.progress is None
    assert future.result(timeout=2) == 42
    wait_for_callbacks(scheduler, 3)
    assert results == []

    scheduler.run()

    assert results == [42]
    assert progress == [0.25]
    assert JobState(True, 0.25) in states
    assert states[-1] == JobState(False, None)
    assert not controller.busy
    assert controller.progress is None
    controller.shutdown()


def test_replacement_cancels_old_job_and_suppresses_stale_callbacks() -> None:
    scheduler = Scheduler()
    release = threading.Event()
    started = threading.Event()
    callbacks = []

    def old_job(token, report):
        started.set()
        release.wait(2)
        report(0.9)
        token.raise_if_cancelled()

    controller = BackgroundJobController(scheduler, max_workers=2)
    old_future = controller.submit(old_job, on_cancelled=lambda: callbacks.append("old"))
    assert started.wait(2)
    new_future = controller.submit(
        lambda token, report: "new", on_success=callbacks.append
    )
    release.set()
    assert new_future.result(timeout=2) == "new"
    with pytest.raises(JobCancelled):
        old_future.result(timeout=2)
    wait_for_callbacks(scheduler)

    scheduler.run()

    assert callbacks == ["new"]
    assert not controller.busy
    controller.shutdown()


def test_cooperative_cancellation_reports_cancelled() -> None:
    scheduler = Scheduler()
    started = threading.Event()
    release = threading.Event()
    cancelled = []

    def work(token, report):
        started.set()
        release.wait(2)
        token.raise_if_cancelled()

    controller = BackgroundJobController(scheduler)
    future = controller.submit(work, on_cancelled=lambda: cancelled.append(True))
    assert started.wait(2)
    assert controller.cancel()
    assert not controller.cancel()
    release.set()
    with pytest.raises(JobCancelled):
        future.result(timeout=2)
    wait_for_callbacks(scheduler)
    assert controller.busy

    scheduler.run()

    assert cancelled == [True]
    assert not controller.busy
    controller.shutdown()


def test_worker_exception_is_marshaled_to_error_callback() -> None:
    scheduler = Scheduler()
    errors = []

    def fail(token, report):
        raise ValueError("bad input")

    controller = BackgroundJobController(scheduler)
    future = controller.submit(fail, on_error=errors.append)
    with pytest.raises(ValueError, match="bad input"):
        future.result(timeout=2)
    wait_for_callbacks(scheduler)
    assert errors == []

    scheduler.run()

    assert len(errors) == 1
    assert str(errors[0]) == "bad input"
    controller.shutdown()


def test_shutdown_cancels_work_and_rejects_new_jobs() -> None:
    scheduler = Scheduler()
    started = threading.Event()

    def work(token, report):
        started.set()
        while not token.cancelled:
            time.sleep(0.001)
        token.raise_if_cancelled()

    controller = BackgroundJobController(scheduler)
    future = controller.submit(work)
    assert started.wait(2)
    controller.shutdown()

    assert controller.closed
    assert not controller.busy
    with pytest.raises(JobCancelled):
        future.result(timeout=2)
    with pytest.raises(RuntimeError, match="shut down"):
        controller.submit(lambda token, report: None)
    scheduler.run()


def test_main_thread_callback_queue_defers_worker_callback() -> None:
    callbacks = MainThreadCallbackQueue()
    called_threads = []
    worker_thread = []

    def worker() -> None:
        worker_thread.append(threading.get_ident())
        callbacks.schedule(0, lambda: called_threads.append(threading.get_ident()))

    thread = threading.Thread(target=worker)
    thread.start()
    thread.join()

    assert called_threads == []
    assert callbacks.drain() == 1
    assert called_threads == [threading.get_ident()]
    assert called_threads[0] != worker_thread[0]


def test_main_thread_callback_queue_clear_suppresses_callbacks() -> None:
    callbacks = MainThreadCallbackQueue()
    called = []
    callbacks.schedule(0, lambda: called.append(True))

    assert callbacks.clear() == 1
    assert callbacks.drain() == 0
    assert called == []
