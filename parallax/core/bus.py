"""In-process publish and subscribe bus.

The live pipeline publishes track updates, events, verdicts, alerts and activity summaries;
the API forwards them to browsers over WebSocket. Subscribers get a bounded queue, so a slow
browser drops old messages instead of slowing the pipeline. A Redis Streams implementation
can replace this class without touching publishers, since both expose ``publish`` and
``subscribe``.
"""

from __future__ import annotations

import queue
import threading
from typing import Any


class Bus:
    def __init__(self, maxsize: int = 500):
        self._subs: list[queue.Queue] = []
        self._lock = threading.Lock()
        self._maxsize = maxsize
        self.counters: dict[str, int] = {}

    def subscribe(self) -> queue.Queue:
        q: queue.Queue = queue.Queue(maxsize=self._maxsize)
        with self._lock:
            self._subs.append(q)
        return q

    def unsubscribe(self, q: queue.Queue) -> None:
        with self._lock:
            if q in self._subs:
                self._subs.remove(q)

    def publish(self, topic: str, data: Any) -> None:
        msg = {"topic": topic, "data": data}
        with self._lock:
            self.counters[topic] = self.counters.get(topic, 0) + 1
            subs = list(self._subs)
        for q in subs:
            try:
                q.put_nowait(msg)
            except queue.Full:
                try:
                    q.get_nowait()
                    q.put_nowait(msg)
                except (queue.Empty, queue.Full):
                    pass
