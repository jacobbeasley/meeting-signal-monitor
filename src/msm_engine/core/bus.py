"""Bounded drop-oldest queues and thread-safe observer bus for msm_engine."""

from __future__ import annotations

from collections import deque
from collections.abc import Callable
from threading import Condition, RLock
from typing import Generic, TypeVar

T = TypeVar("T")


class DropOldestQueue(Generic[T]):
    """Thread-safe bounded queue that drops the oldest item when full.

    Guarantees bounded memory for high-rate video frames and metric packets
    so backpressure never causes unbounded RAM growth or UI lag.
    """

    def __init__(self, maxsize: int = 2) -> None:
        if maxsize < 1:
            raise ValueError("maxsize must be >= 1.")
        self._maxsize = maxsize
        self._deque: deque[T] = deque()
        self._cond = Condition()
        self._dropped_count = 0
        self._closed = False

    @property
    def maxsize(self) -> int:
        return self._maxsize

    @property
    def dropped_count(self) -> int:
        with self._cond:
            return self._dropped_count

    def __len__(self) -> int:
        with self._cond:
            return len(self._deque)

    def put(self, item: T) -> bool:
        """Push an item; drops oldest if full. Returns False if queue is closed."""
        with self._cond:
            if self._closed:
                return False
            if len(self._deque) >= self._maxsize:
                self._deque.popleft()
                self._dropped_count += 1
            self._deque.append(item)
            self._cond.notify()
            return True

    def get(self, timeout: float | None = None) -> T | None:
        """Pop the oldest available item, waiting up to `timeout` seconds."""
        with self._cond:
            if not self._deque and not self._closed:
                self._cond.wait(timeout=timeout)
            if not self._deque:
                return None
            return self._deque.popleft()

    def get_nowait(self) -> T | None:
        """Pop immediately if available, else return None."""
        with self._cond:
            if not self._deque:
                return None
            return self._deque.popleft()

    def clear(self) -> None:
        with self._cond:
            self._deque.clear()

    def close(self) -> None:
        with self._cond:
            self._closed = True
            self._cond.notify_all()


class EventBus:
    """Thread-safe topic-based pub/sub bus decoupled from Qt/UI frameworks."""

    def __init__(self) -> None:
        self._lock = RLock()
        self._subscribers: dict[str, list[Callable[[object], None]]] = {}

    def subscribe(self, topic: str, callback: Callable[[object], None]) -> Callable[[], None]:
        """Register a callback for `topic` and return an unsubscribe handle."""
        with self._lock:
            subs = self._subscribers.setdefault(topic, [])
            if callback not in subs:
                subs.append(callback)

        def _unsubscribe() -> None:
            with self._lock:
                if topic in self._subscribers and callback in self._subscribers[topic]:
                    self._subscribers[topic].remove(callback)

        return _unsubscribe

    def publish(self, topic: str, payload: object) -> None:
        """Deliver `payload` to all current subscribers of `topic`."""
        with self._lock:
            callbacks = list(self._subscribers.get(topic, ()))
        for cb in callbacks:
            cb(payload)
