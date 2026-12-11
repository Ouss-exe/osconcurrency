"""Textbook counting semaphore and binary mutex primitives with FIFO wait queues.

Unlike busy-waiting spinlocks, these synchronization primitives maintain an
explicit FIFO `collections.deque` of waiting process IDs so every blocked
thread can be rendered directly in the GUI and woken up fairly in arrival order.
"""

from __future__ import annotations

from collections import deque
from typing import Optional

from core.models import SemaphoreSnapshot


class CountingSemaphore:
    """Dijkstra counting semaphore (P / wait and V / signal) with FIFO wakeup.

    Uses direct permit handoff on `signal()`: if one or more processes are
    waiting in the FIFO queue, the oldest waiter is popped and receives the
    permit directly while `value` stays at 0. This prevents newly arriving
    threads from barging ahead of queued waiters and guarantees bounded waiting.
    """

    def __init__(
        self,
        name: str,
        initial: int,
        max_value: int,
        waiting_queue: Optional[deque[str]] = None,
        holder_id: Optional[str] = None,
        last_op: str = "",
    ) -> None:
        if max_value < 0:
            raise ValueError(f"max_value must be non-negative, got {max_value}")
        if initial < 0 or initial > max_value:
            raise ValueError(
                f"initial value {initial} must be within [0, {max_value}]"
            )
        self.name: str = name
        self.value: int = initial
        self.max_value: int = max_value
        self.waiting_queue: deque[str] = (
            deque(waiting_queue) if waiting_queue is not None else deque()
        )
        self.holder_id: Optional[str] = holder_id
        self.last_op: str = last_op

    def wait(self, pid: str) -> bool:
        """Perform atomic P / wait(S) for `pid`.

        Returns:
            True if a permit was available and acquired immediately.
            False if `value == 0` and `pid` was appended to the FIFO wait queue.
        """
        if self.value > 0:
            self.value -= 1
            self.last_op = f"wait({self.name}) acquired by {pid} -> {self.value}"
            return True

        if pid not in self.waiting_queue:
            self.waiting_queue.append(pid)
        self.last_op = f"wait({self.name}) blocked {pid} (queue={len(self.waiting_queue)})"
        return False

    def signal(self, actor_id: str) -> Optional[str]:
        """Perform atomic V / signal(S) by `actor_id`.

        Returns:
            The woken thread ID if a queued waiter received the permit,
            otherwise None (and `value` is incremented up to `max_value`).

        Raises:
            OverflowError: If no thread is waiting and `value >= max_value`.
        """
        if self.waiting_queue:
            woken_pid = self.waiting_queue.popleft()
            self.last_op = f"signal({self.name}) by {actor_id} -> woke {woken_pid}"
            return woken_pid

        if self.value >= self.max_value:
            raise OverflowError(
                f"{self.name} semaphore cannot exceed max_value={self.max_value}"
            )

        self.value += 1
        self.last_op = f"signal({self.name}) by {actor_id} -> {self.value}"
        return None

    def remove_waiter(self, pid: str) -> bool:
        """Remove `pid` from the FIFO waiting queue if present."""
        try:
            self.waiting_queue.remove(pid)
            return True
        except ValueError:
            return False

    def snapshot(self) -> SemaphoreSnapshot:
        """Create a frozen `SemaphoreSnapshot` for immutable history storage."""
        return SemaphoreSnapshot(
            name=self.name,
            value=self.value,
            max_value=self.max_value,
            waiting_queue=tuple(self.waiting_queue),
            holder_id=self.holder_id,
            last_op=self.last_op,
        )

    def clone(self) -> CountingSemaphore:
        """Return an independent deep copy of this semaphore."""
        return CountingSemaphore(
            name=self.name,
            initial=self.value,
            max_value=self.max_value,
            waiting_queue=deque(self.waiting_queue),
            holder_id=self.holder_id,
            last_op=self.last_op,
        )


class BinaryMutex(CountingSemaphore):
    """Binary mutual-exclusion lock (`value` in {0, 1}) with explicit ownership.

    Unlike a general counting semaphore, `BinaryMutex` records `holder_id` so
    the visualizer and deadlock detector always know exactly which thread holds
    the critical-section lock.
    """

    def __init__(
        self,
        name: str = "mutex",
        initial: int = 1,
        waiting_queue: Optional[deque[str]] = None,
        holder_id: Optional[str] = None,
        last_op: str = "",
    ) -> None:
        super().__init__(
            name=name,
            initial=initial,
            max_value=1,
            waiting_queue=waiting_queue,
            holder_id=holder_id,
            last_op=last_op,
        )

    def wait(self, pid: str) -> bool:
        """Acquire the mutex lock for `pid`, or enqueue `pid` in FIFO order."""
        if self.value > 0:
            self.value = 0
            self.holder_id = pid
            self.last_op = f"wait({self.name}) locked by {pid}"
            return True

        if pid != self.holder_id and pid not in self.waiting_queue:
            self.waiting_queue.append(pid)
        self.last_op = (
            f"wait({self.name}) blocked {pid} (held by {self.holder_id or '?'})"
        )
        return False

    def signal(self, actor_id: str) -> Optional[str]:
        """Release the mutex lock and hand ownership directly to the next FIFO waiter.

        Raises:
            PermissionError: If a thread other than `holder_id` (or `"system"`) attempts to unlock.
        """
        if (
            self.holder_id is not None
            and actor_id != self.holder_id
            and actor_id != "system"
        ):
            raise PermissionError(
                f"{actor_id} cannot signal mutex held by {self.holder_id}"
            )

        if self.waiting_queue:
            woken_pid = self.waiting_queue.popleft()
            self.value = 0
            self.holder_id = woken_pid
            self.last_op = f"signal({self.name}) by {actor_id} -> handed to {woken_pid}"
            return woken_pid

        self.value = 1
        self.holder_id = None
        self.last_op = f"signal({self.name}) by {actor_id} -> free"
        return None

    def clone(self) -> BinaryMutex:
        """Return an independent deep copy of this mutex."""
        return BinaryMutex(
            name=self.name,
            initial=self.value,
            waiting_queue=deque(self.waiting_queue),
            holder_id=self.holder_id,
            last_op=self.last_op,
        )
