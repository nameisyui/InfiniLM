"""Thread-safe stable priority queue for requests waiting on the static cache."""

import heapq
import itertools
import queue
import threading


class PriorityWaitingQueue:
    """Higher numeric priority first; FIFO order is preserved within a class."""

    def __init__(self):
        self._heap = []
        self._sequence = itertools.count()
        self._lock = threading.Lock()

    @property
    def sync_q(self):
        """Preserve the static scheduler's synchronous queue call sites."""
        return self

    def put(self, request):
        priority = getattr(request, "priority", 0)
        if isinstance(priority, bool) or not isinstance(priority, int) or priority not in (0, 1):
            raise ValueError("request priority must be integer 0 or 1")
        with self._lock:
            heapq.heappush(self._heap, (-priority, next(self._sequence), request))

    def get_nowait(self):
        with self._lock:
            if not self._heap:
                raise queue.Empty
            return heapq.heappop(self._heap)[2]

    def qsize(self):
        with self._lock:
            return len(self._heap)
