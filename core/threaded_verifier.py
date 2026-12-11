"""Real multi-threaded Python `threading.Semaphore` verification benchmark.

While `ConcurrencyEngine` uses a deterministic discrete-event scheduler so
students can pause, inspect, and rewind step-by-step, this module runs genuine
OS threads (`threading.Thread`) synchronized with `threading.Semaphore` to
empirically verify mutual exclusion, boundedness, and exact item conservation.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import threading
import time
from typing import Any, Optional

_SENTINEL = object()


@dataclass(frozen=True)
class ThreadingVerificationResult:
    """Empirical safety and throughput report from a real multi-threaded run."""

    passed: bool
    num_producers: int
    num_consumers: int
    buffer_capacity: int
    items_per_producer: int
    expected_items: int
    total_produced: int
    total_consumed: int
    unique_items_consumed: int
    max_occupancy: int
    max_concurrent_cs: int
    race_conditions: int
    overflows: int
    underflows: int
    missing_items: int
    duplicate_items: int
    elapsed_ms: float
    summary: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def run_threaded_verification(
    num_producers: int = 3,
    num_consumers: int = 3,
    buffer_capacity: int = 6,
    items_per_producer: int = 40,
) -> ThreadingVerificationResult:
    """Run real Producer & Consumer OS threads synchronized by `threading.Semaphore`.

    Every thread uses the exact textbook semaphore protocol:
      Producer: wait(empty) -> wait(mutex) -> write buffer[in] -> signal(mutex) -> signal(full)
      Consumer: wait(full)  -> wait(mutex) -> read buffer[out] -> signal(mutex) -> signal(empty)

    An independent instrumentation lock monitors (without blocking the protocol)
    whether two threads ever enter the critical section simultaneously or touch
    an invalid buffer slot.
    """
    num_producers = max(1, int(num_producers))
    num_consumers = max(1, int(num_consumers))
    buffer_capacity = max(1, int(buffer_capacity))
    items_per_producer = max(1, int(items_per_producer))
    expected_items = num_producers * items_per_producer

    # Textbook OS semaphores
    empty_sem = threading.Semaphore(buffer_capacity)
    full_sem = threading.Semaphore(0)
    mutex_sem = threading.Semaphore(1)

    # Shared circular bounded buffer
    buffer: list[Optional[Any]] = [None] * buffer_capacity
    in_ptr = 0
    out_ptr = 0

    # Independent verification telemetry (never used for buffer synchronization)
    stats_lock = threading.Lock()
    active_in_cs = 0
    max_concurrent_cs = 0
    occupancy = 0
    max_occupancy = 0
    race_conditions = 0
    overflows = 0
    underflows = 0
    produced_items: list[str] = []
    consumed_items: list[str] = []

    def enter_cs_probe() -> None:
        nonlocal active_in_cs, max_concurrent_cs, race_conditions
        with stats_lock:
            active_in_cs += 1
            if active_in_cs > max_concurrent_cs:
                max_concurrent_cs = active_in_cs
            if active_in_cs > 1:
                race_conditions += 1

    def exit_cs_probe() -> None:
        nonlocal active_in_cs
        with stats_lock:
            active_in_cs -= 1

    def producer_worker(prod_idx: int) -> None:
        nonlocal in_ptr, occupancy, max_occupancy, overflows
        for seq in range(items_per_producer):
            item = f"P{prod_idx}-{seq}"

            empty_sem.acquire()
            mutex_sem.acquire()
            try:
                enter_cs_probe()
                # Yield to encourage real OS thread interleaving inside CS.
                time.sleep(0)

                if buffer[in_ptr] is not None:
                    with stats_lock:
                        overflows += 1

                buffer[in_ptr] = item
                in_ptr = (in_ptr + 1) % buffer_capacity

                with stats_lock:
                    occupancy += 1
                    if occupancy > max_occupancy:
                        max_occupancy = occupancy
                    produced_items.append(item)
            finally:
                exit_cs_probe()
                mutex_sem.release()
            full_sem.release()

    def consumer_worker() -> None:
        nonlocal out_ptr, occupancy, underflows
        while True:
            full_sem.acquire()
            mutex_sem.acquire()
            try:
                enter_cs_probe()
                time.sleep(0)

                item = buffer[out_ptr]
                if item is None:
                    with stats_lock:
                        underflows += 1
                buffer[out_ptr] = None
                out_ptr = (out_ptr + 1) % buffer_capacity

                with stats_lock:
                    if item is not None:
                        occupancy -= 1
            finally:
                exit_cs_probe()
                mutex_sem.release()
            empty_sem.release()

            if item is _SENTINEL:
                break
            if isinstance(item, str):
                with stats_lock:
                    consumed_items.append(item)

    start_ns = time.perf_counter_ns()

    producers = [
        threading.Thread(
            target=producer_worker,
            args=(i + 1,),
            name=f"VerifierProducer-{i + 1}",
            daemon=True,
        )
        for i in range(num_producers)
    ]
    consumers = [
        threading.Thread(
            target=consumer_worker,
            name=f"VerifierConsumer-{i + 1}",
            daemon=True,
        )
        for i in range(num_consumers)
    ]

    for t in consumers:
        t.start()
    for t in producers:
        t.start()

    for t in producers:
        t.join(timeout=10.0)

    # Enqueue one poison pill per consumer using the exact same semaphore protocol.
    for _ in range(num_consumers):
        empty_sem.acquire()
        mutex_sem.acquire()
        try:
            buffer[in_ptr] = _SENTINEL
            in_ptr = (in_ptr + 1) % buffer_capacity
            with stats_lock:
                occupancy += 1
        finally:
            mutex_sem.release()
        full_sem.release()

    for t in consumers:
        t.join(timeout=10.0)

    elapsed_ms = round((time.perf_counter_ns() - start_ns) / 1_000_000.0, 2)

    produced_set = set(produced_items)
    consumed_set = set(consumed_items)
    missing_items = len(produced_set - consumed_set)
    duplicate_items = len(consumed_items) - len(consumed_set)

    passed = (
        race_conditions == 0
        and overflows == 0
        and underflows == 0
        and len(produced_items) == expected_items
        and len(consumed_items) == expected_items
        and missing_items == 0
        and duplicate_items == 0
        and max_occupancy <= buffer_capacity
        and max_concurrent_cs <= 1
    )

    status = "PASSED" if passed else "FAILED"
    summary = (
        f"{status}: {len(consumed_items)}/{expected_items} items conserved across "
        f"{num_producers}P/{num_consumers}C threads (cap={buffer_capacity}) in "
        f"{elapsed_ms:.2f} ms — races={race_conditions}, overflows={overflows}, "
        f"underflows={underflows}, max_cs={max_concurrent_cs}, max_occ={max_occupancy}."
    )

    return ThreadingVerificationResult(
        passed=passed,
        num_producers=num_producers,
        num_consumers=num_consumers,
        buffer_capacity=buffer_capacity,
        items_per_producer=items_per_producer,
        expected_items=expected_items,
        total_produced=len(produced_items),
        total_consumed=len(consumed_items),
        unique_items_consumed=len(consumed_set),
        max_occupancy=max_occupancy,
        max_concurrent_cs=max_concurrent_cs,
        race_conditions=race_conditions,
        overflows=overflows,
        underflows=underflows,
        missing_items=missing_items,
        duplicate_items=duplicate_items,
        elapsed_ms=elapsed_ms,
        summary=summary,
    )
