"""Bounded asynchronous frame pipeline with latest-frame semantics.

Video swapping is naturally pipelined: detection / retargeting / parsing for
frame *n+1* can overlap the neural swap of frame *n*.  A naive queue, however,
grows without bound when the producer is a camera and the consumer is slower
than real time.

This runner keeps at most ``max_pending`` frames.  When the producer gets ahead,
the oldest pending frame is dropped and counted instead of blocking the camera
thread.  Results keep their submission sequence number, so the caller can still
render in order (or deliberately show only the newest result)::

    pipeline = AsyncPipeline(process_frame, max_pending=2)
    for frame in camera:
        pipeline.submit(frame)
        for done in pipeline.drain():
            if done.error is None:
                show(done.value)
    pipeline.close()
"""

from __future__ import annotations

import queue
import threading
import time
from collections import deque
from dataclasses import dataclass
from typing import Callable, Deque, Generic, List, Optional, TypeVar

T = TypeVar("T")
R = TypeVar("R")


@dataclass
class ProcessedFrame(Generic[R]):
    """One completed (or failed) item from :class:`AsyncPipeline`."""

    sequence: int
    value: Optional[R] = None
    error: Optional[BaseException] = None
    dropped_before: int = 0

    def result(self) -> R:
        """Return the value, re-raising the worker exception if there was one."""
        if self.error is not None:
            raise self.error
        return self.value  # type: ignore[return-value]

    @property
    def ok(self) -> bool:
        return self.error is None


class AsyncPipeline(Generic[T, R]):
    """Single-worker, bounded, drop-oldest pipeline.

    Ordering is preserved for frames that are not dropped: results carry the
    submission sequence.  The worker does not stop on an exception; it stores it
    in :class:`ProcessedFrame` so one bad frame cannot kill a live stream.
    """

    def __init__(
        self,
        process: Callable[[T], R],
        *,
        max_pending: int = 2,
        result_history: int = 8,
        name: str = "flame-async",
    ) -> None:
        if not callable(process):
            raise TypeError("process must be callable")
        if max_pending < 1:
            raise ValueError("max_pending must be >= 1")
        if result_history < 1:
            raise ValueError("result_history must be >= 1")

        self._process = process
        self._max_pending = int(max_pending)
        self._result_history = int(result_history)
        self._condition = threading.Condition()
        self._pending: Deque[tuple[int, T]] = deque()
        self._results: Deque[ProcessedFrame[R]] = deque()
        self._stopped = False
        self._dropped = 0
        self._next_sequence = 0
        self._name = name
        self._thread = threading.Thread(
            target=self._run, name=name, daemon=True
        )
        self._thread.start()

    # ------------------------------------------------------------------ #
    # producer / consumer API
    # ------------------------------------------------------------------ #
    def submit(self, item: T) -> int:
        """Queue ``item``, dropping the oldest pending frame if necessary."""
        with self._condition:
            if self._stopped:
                raise RuntimeError("pipeline is closed")
            if len(self._pending) >= self._max_pending:
                self._pending.popleft()
                self._dropped += 1
            sequence = self._next_sequence
            self._next_sequence += 1
            self._pending.append((sequence, item))
            self._condition.notify()
            return sequence

    def get(self, timeout: Optional[float] = None) -> ProcessedFrame[R]:
        """Return the next completed frame or raise :class:`queue.Empty`."""
        deadline = None if timeout is None else time.monotonic() + timeout
        with self._condition:
            while not self._results:
                if self._stopped and not self._pending and not self._thread.is_alive():
                    raise queue.Empty("pipeline is closed and has no results")
                if deadline is None:
                    self._condition.wait()
                else:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        raise queue.Empty("no processed frame within the timeout")
                    self._condition.wait(remaining)
            return self._results.popleft()

    def drain(self) -> List[ProcessedFrame[R]]:
        """Return all currently available results without blocking."""
        with self._condition:
            results = list(self._results)
            self._results.clear()
            return results

    def close(self, wait: bool = True) -> None:
        """Stop accepting work and (by default) join the worker."""
        with self._condition:
            self._stopped = True
            self._condition.notify_all()
        if wait:
            self._thread.join()

    # ------------------------------------------------------------------ #
    # state
    # ------------------------------------------------------------------ #
    @property
    def closed(self) -> bool:
        return self._stopped

    @property
    def dropped(self) -> int:
        with self._condition:
            return self._dropped

    @property
    def pending_count(self) -> int:
        with self._condition:
            return len(self._pending)

    @property
    def result_count(self) -> int:
        with self._condition:
            return len(self._results)

    @property
    def name(self) -> str:
        return self._name

    def __enter__(self) -> "AsyncPipeline[T, R]":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close(wait=True)

    # ------------------------------------------------------------------ #
    # worker
    # ------------------------------------------------------------------ #
    def _run(self) -> None:
        while True:
            with self._condition:
                while not self._pending and not self._stopped:
                    self._condition.wait()
                if self._stopped and not self._pending:
                    return
                sequence, item = self._pending.popleft()
                dropped = self._dropped

            value: Optional[R] = None
            error: Optional[BaseException] = None
            try:
                value = self._process(item)
            except BaseException as exc:  # noqa: BLE001 - reported to the caller
                error = exc

            with self._condition:
                self._results.append(
                    ProcessedFrame(
                        sequence=sequence,
                        value=value,
                        error=error,
                        dropped_before=dropped,
                    )
                )
                while len(self._results) > self._result_history:
                    self._results.popleft()
                self._condition.notify_all()
