"""Core data models and immutable snapshot types for the OS Concurrency Visualizer.

Every simulation step produces a frozen `SimSnapshot`. Because snapshots are
immutable value objects, the UI can safely read them, and the engine can store
an exact history timeline for instant Rewind, Step-Backward, and Seek.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Optional


class ProcessState(str, Enum):
    """Visual 3-color thread state key: Running (Green) / Ready (Yellow) / Blocked (Red)."""

    RUNNING = "running"
    READY = "ready"
    BLOCKED = "blocked"


class ProcessRole(str, Enum):
    """Role of a worker thread in the Producer-Consumer problem."""

    PRODUCER = "producer"
    CONSUMER = "consumer"


class ScenarioMode(str, Enum):
    """Built-in concurrency scenarios for live classroom demonstrations."""

    SYNCHRONIZED = "synchronized"
    PRODUCER_HEAVY = "producer_heavy"
    CONSUMER_HEAVY = "consumer_heavy"
    UNSYNCHRONIZED = "unsynchronized"
    DEADLOCK_SWAP = "deadlock_swap"


SCENARIO_LABELS: dict[ScenarioMode, str] = {
    ScenarioMode.SYNCHRONIZED: "Synchronized (Safe Semaphores)",
    ScenarioMode.PRODUCER_HEAVY: "Fast Producers — Overflow Protection",
    ScenarioMode.CONSUMER_HEAVY: "Fast Consumers — Underflow Protection",
    ScenarioMode.UNSYNCHRONIZED: "Unsynchronized — Race / Overflow / Underflow",
    ScenarioMode.DEADLOCK_SWAP: "Deadlock Demo — Swapped wait(mutex)/wait(empty)",
}

SCENARIO_DESCRIPTIONS: dict[ScenarioMode, str] = {
    ScenarioMode.SYNCHRONIZED: (
        "Balanced textbook Producer-Consumer threads using counting semaphores "
        "`empty` and `full` plus a binary `mutex` lock. Shows Running (Green), "
        "Ready (Yellow), and Blocked (Red) states with zero overflows, zero "
        "underflows, and zero races."
    ),
    ScenarioMode.PRODUCER_HEAVY: (
        "Producer threads run much faster than consumer threads (2.2x vs 0.6x). "
        "The buffer fills up and `wait(empty)` safely moves excess producers to "
        "Blocked (Red) while runnable threads cycle through Ready (Yellow) and "
        "Running (Green), preventing buffer overflow."
    ),
    ScenarioMode.CONSUMER_HEAVY: (
        "Consumer threads run much faster than producer threads (2.2x vs 0.6x). "
        "The buffer drains and `wait(full)` safely moves waiting consumers to "
        "Blocked (Red) while runnable threads cycle through Ready (Yellow) and "
        "Running (Green), preventing buffer underflow."
    ),
    ScenarioMode.UNSYNCHRONIZED: (
        "Semaphores and mutex locks are disabled. Multiple Producer and Consumer "
        "threads enter the shared buffer simultaneously (staying Running/Ready "
        "with conflict alerts), exposing real pointer races, buffer overflows, "
        "and underflows."
    ),
    ScenarioMode.DEADLOCK_SWAP: (
        "Classic OS wait-order bug: producer threads call `wait(mutex)` BEFORE "
        "`wait(empty)`. Once the buffer fills, a producer blocks (Red) on `empty=0` "
        "while still holding `mutex`, blocking all consumer threads and sealing a "
        "permanent circular-wait deadlock."
    ),
}


class AlertSeverity(str, Enum):
    """Severity level for simulation events and diagnostic banners."""

    INFO = "info"
    WARNING = "warning"
    CRITICAL = "critical"


@dataclass(frozen=True)
class BufferItem:
    """A single data item produced into and consumed from the bounded buffer."""

    item_id: int
    label: str
    producer_id: str
    created_step: int
    color_index: int


@dataclass(frozen=True)
class SemaphoreSnapshot:
    """Immutable view of a counting semaphore or binary mutex at a single step."""

    name: str
    value: int
    max_value: int
    waiting_queue: tuple[str, ...]
    holder_id: Optional[str] = None
    last_op: str = ""
    disabled: bool = False


@dataclass(frozen=True)
class ProcessSnapshot:
    """Immutable view of a Producer or Consumer thread at a single step."""

    pid: str
    name: str
    role: ProcessRole
    state: ProcessState
    state_detail: str
    in_critical_section: bool
    holding_mutex: bool
    blocked_on: Optional[str]
    pc: int
    pc_label: str
    speed: float
    progress: float
    items_processed: int
    wait_steps: int
    current_item: Optional[BufferItem] = None
    paused: bool = False
    deadlocked: bool = False
    conflict: bool = False


@dataclass(frozen=True)
class TransferAnimation:
    """Describes an item moving between a worker thread and a buffer slot."""

    item: BufferItem
    source_id: str
    target_id: str
    slot_index: int
    kind: str  # "produce" or "consume"
    step: int


@dataclass(frozen=True)
class SimEvent:
    """One chronological log entry emitted by the simulation engine."""

    step: int
    actor_id: str
    kind: str
    message: str
    severity: AlertSeverity = AlertSeverity.INFO


@dataclass(frozen=True)
class MetricsSnapshot:
    """Aggregate safety and throughput telemetry at a single simulation step."""

    total_produced: int
    total_consumed: int
    buffer_occupancy: int
    buffer_capacity: int
    race_conditions: int
    overflows: int
    underflows: int
    deadlock_detected: bool
    active_cs_holders: tuple[str, ...]
    avg_wait_steps: float
    occupancy_history: tuple[int, ...]


@dataclass(frozen=True)
class SimSnapshot:
    """Complete immutable state of the entire simulation at one discrete step."""

    step: int
    scenario: ScenarioMode
    buffer_capacity: int
    buffer_slots: tuple[Optional[BufferItem], ...]
    in_ptr: int
    out_ptr: int
    semaphores: dict[str, SemaphoreSnapshot]
    processes: tuple[ProcessSnapshot, ...]
    recent_events: tuple[SimEvent, ...]
    latest_transfer: Optional[TransferAnimation]
    metrics: MetricsSnapshot
    producer_speed: float
    consumer_speed: float
    alert_banner: Optional[str] = None
    active_pid: Optional[str] = None
    ready_queue: tuple[str, ...] = ()
