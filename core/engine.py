"""Deterministic discrete-event Producer-Consumer simulation engine.

This engine models the textbook Bounded Buffer problem step-by-step using
explicit counting semaphores (`empty`, `full`), a binary `mutex` lock, and a
deterministic Weighted Round-Robin scheduler.

Every step saves a deep checkpoint alongside a frozen `SimSnapshot`, enabling:
  * Exact deterministic Rewind (`step_backward`), Seek (`seek`), and Step Forward.
  * Clean timeline branching when live parameters are edited after rewinding.
  * Textbook OS thread lifecycle states: Running (Green), Ready (Yellow), Blocked (Red).
"""

from __future__ import annotations

from dataclasses import dataclass, field
import threading
from typing import Any, Optional

from core.models import (
    AlertSeverity,
    BufferItem,
    MetricsSnapshot,
    ProcessRole,
    ProcessSnapshot,
    ProcessState,
    SCENARIO_LABELS,
    ScenarioMode,
    SemaphoreSnapshot,
    SimEvent,
    SimSnapshot,
    TransferAnimation,
)
from core.pseudocode import get_pc_label, get_pseudocode
from core.semaphores import BinaryMutex, CountingSemaphore

MIN_WORKERS = 1
MAX_WORKERS = 6
MIN_BUFFER_CAPACITY = 2
MAX_BUFFER_CAPACITY = 12
MIN_SPEED = 0.2
MAX_SPEED = 3.0
MAX_HISTORY_STEPS = 2000
MAX_RECENT_EVENTS_IN_SNAPSHOT = 50
MAX_STORED_EVENTS = 500
MAX_OCCUPANCY_HISTORY = 120

# Default speed presets per scenario so each classroom demo works out of the box.
_SCENARIO_SPEED_DEFAULTS: dict[ScenarioMode, tuple[float, float]] = {
    ScenarioMode.SYNCHRONIZED: (1.0, 1.0),
    ScenarioMode.PRODUCER_HEAVY: (2.2, 0.6),
    ScenarioMode.CONSUMER_HEAVY: (0.6, 2.2),
    ScenarioMode.UNSYNCHRONIZED: (1.2, 1.1),
    ScenarioMode.DEADLOCK_SWAP: (2.4, 0.5),
}


@dataclass
class _ProcessRuntime:
    """Mutable internal state for a single Producer or Consumer thread."""

    pid: str
    name: str
    number: int
    role: ProcessRole
    pc: int = 0
    speed: float = 1.0
    credit: float = 0.0
    last_run_step: int = -1
    in_critical_section: bool = False
    holding_mutex: bool = False
    blocked_on: Optional[str] = None
    items_processed: int = 0
    wait_steps: int = 0
    current_item: Optional[BufferItem] = None
    paused: bool = False
    deadlocked: bool = False
    conflict: bool = False
    has_empty_permit: bool = False
    has_full_permit: bool = False
    wrote_item_pending_signal: bool = False
    read_item_pending_signal: bool = False
    pending_mutex_wake: bool = False
    pending_empty_wake: bool = False
    pending_full_wake: bool = False
    cached_slot: Optional[int] = None
    state_detail: str = "Ready"

    def clone(self) -> _ProcessRuntime:
        return _ProcessRuntime(
            pid=self.pid,
            name=self.name,
            number=self.number,
            role=self.role,
            pc=self.pc,
            speed=self.speed,
            credit=self.credit,
            last_run_step=self.last_run_step,
            in_critical_section=self.in_critical_section,
            holding_mutex=self.holding_mutex,
            blocked_on=self.blocked_on,
            items_processed=self.items_processed,
            wait_steps=self.wait_steps,
            current_item=self.current_item,
            paused=self.paused,
            deadlocked=self.deadlocked,
            conflict=self.conflict,
            has_empty_permit=self.has_empty_permit,
            has_full_permit=self.has_full_permit,
            wrote_item_pending_signal=self.wrote_item_pending_signal,
            read_item_pending_signal=self.read_item_pending_signal,
            pending_mutex_wake=self.pending_mutex_wake,
            pending_empty_wake=self.pending_empty_wake,
            pending_full_wake=self.pending_full_wake,
            cached_slot=self.cached_slot,
            state_detail=self.state_detail,
        )


@dataclass
class _EngineState:
    """Complete mutable checkpoint cloned at every timeline step."""

    step: int
    scenario: ScenarioMode
    buffer_capacity: int
    buffer_slots: list[Optional[BufferItem]]
    in_ptr: int
    out_ptr: int
    empty_sem: CountingSemaphore
    full_sem: CountingSemaphore
    mutex: BinaryMutex
    processes: list[_ProcessRuntime]
    producer_speed: float
    consumer_speed: float
    next_item_id: int = 1
    total_produced: int = 0
    total_consumed: int = 0
    race_conditions: int = 0
    overflows: int = 0
    underflows: int = 0
    deadlock_detected: bool = False
    alert_banner: Optional[str] = None
    latest_transfer: Optional[TransferAnimation] = None
    events: list[SimEvent] = field(default_factory=list)
    occupancy_history: list[int] = field(default_factory=list)
    active_pid: Optional[str] = None
    ready_queue: list[str] = field(default_factory=list)

    def clone(self) -> _EngineState:
        return _EngineState(
            step=self.step,
            scenario=self.scenario,
            buffer_capacity=self.buffer_capacity,
            buffer_slots=list(self.buffer_slots),
            in_ptr=self.in_ptr,
            out_ptr=self.out_ptr,
            empty_sem=self.empty_sem.clone(),
            full_sem=self.full_sem.clone(),
            mutex=self.mutex.clone(),
            processes=[p.clone() for p in self.processes],
            producer_speed=self.producer_speed,
            consumer_speed=self.consumer_speed,
            next_item_id=self.next_item_id,
            total_produced=self.total_produced,
            total_consumed=self.total_consumed,
            race_conditions=self.race_conditions,
            overflows=self.overflows,
            underflows=self.underflows,
            deadlock_detected=self.deadlock_detected,
            alert_banner=self.alert_banner,
            latest_transfer=self.latest_transfer,
            events=list(self.events),
            occupancy_history=list(self.occupancy_history),
            active_pid=self.active_pid,
            ready_queue=list(self.ready_queue),
        )


@dataclass(frozen=True)
class _HistoryEntry:
    """Pairs an immutable UI snapshot with its exact resumable engine checkpoint."""

    state: _EngineState
    snapshot: SimSnapshot


def _clamp_int(value: int, low: int, high: int) -> int:
    return max(low, min(high, int(value)))


def _clamp_speed(value: float) -> float:
    return round(max(MIN_SPEED, min(MAX_SPEED, float(value))), 2)


class ConcurrencyEngine:
    """Deterministic Producer-Consumer simulation engine with full rewind history."""

    def __init__(
        self,
        num_producers: int = 3,
        num_consumers: int = 3,
        buffer_capacity: Optional[int] = None,
        scenario: ScenarioMode = ScenarioMode.SYNCHRONIZED,
        seed: int = 42,
    ) -> None:
        self._lock = threading.RLock()
        self._seed: int = int(seed)
        self._num_producers: int = _clamp_int(num_producers, MIN_WORKERS, MAX_WORKERS)
        self._num_consumers: int = _clamp_int(num_consumers, MIN_WORKERS, MAX_WORKERS)
        default_cap = 3 if scenario == ScenarioMode.DEADLOCK_SWAP else 6
        effective_cap = _clamp_int(
            default_cap if buffer_capacity is None else buffer_capacity,
            MIN_BUFFER_CAPACITY,
            MAX_BUFFER_CAPACITY,
        )
        self._preferred_capacity: int = _clamp_int(
            6 if buffer_capacity is None else buffer_capacity,
            MIN_BUFFER_CAPACITY,
            MAX_BUFFER_CAPACITY,
        )
        self._scenario: ScenarioMode = scenario

        self._state: _EngineState = self._build_initial_state(
            num_producers=self._num_producers,
            num_consumers=self._num_consumers,
            buffer_capacity=effective_cap,
            scenario=self._scenario,
        )
        initial_snapshot = self._snapshot_from_state(self._state)
        self._history: list[_HistoryEntry] = [
            _HistoryEntry(state=self._state.clone(), snapshot=initial_snapshot)
        ]
        self._history_offset: int = 0
        self._cursor: int = 0

    # ------------------------------------------------------------------
    # Read-only inspection API
    # ------------------------------------------------------------------

    @property
    def current_step(self) -> int:
        """Index of the currently active step on the timeline (0-based)."""
        with self._lock:
            return self._history_offset + self._cursor

    @property
    def total_steps(self) -> int:
        """Highest recorded step index currently stored in history."""
        with self._lock:
            return self._history_offset + len(self._history) - 1

    def can_step_back(self) -> bool:
        """Return True when at least one earlier step exists in history."""
        with self._lock:
            return self._cursor > 0

    def can_step_forward(self) -> bool:
        """Return True because the engine can always replay or compute the next step."""
        with self._lock:
            return True

    def current_snapshot(self) -> SimSnapshot:
        """Return the immutable `SimSnapshot` at `current_step`."""
        with self._lock:
            return self._history[self._cursor].snapshot

    def get_snapshot(self, step: int) -> SimSnapshot:
        """Return the immutable `SimSnapshot` recorded at `step`."""
        with self._lock:
            idx = step - self._history_offset
            if idx < 0 or idx >= len(self._history):
                raise IndexError(
                    f"Step {step} out of range [{self._history_offset}, {self.total_steps}]"
                )
            return self._history[idx].snapshot

    def get_events(self, last_n: int = 20) -> list[SimEvent]:
        """Return up to `last_n` most recent events at the current timeline position."""
        with self._lock:
            if last_n <= 0:
                return []
            return list(self._state.events[-last_n:])

    def get_process(self, pid: str) -> Optional[ProcessSnapshot]:
        """Look up a thread snapshot by ID (e.g. `'P1'` or `'c2'`)."""
        with self._lock:
            normalized = pid.strip().upper()
            for proc in self.current_snapshot().processes:
                if proc.pid.upper() == normalized:
                    return proc
            return None

    def get_pseudocode(self, role: ProcessRole) -> list[tuple[int, str, str]]:
        """Return the 6-step pseudocode for `role` in the active scenario."""
        with self._lock:
            return get_pseudocode(role, self._state.scenario)

    def build_telemetry_summary(self) -> dict[str, Any]:
        """Build a compact JSON-serializable summary of live state for AI diagnostics."""
        with self._lock:
            snap = self.current_snapshot()
            return {
                "step": snap.step,
                "total_steps": self.total_steps,
                "scenario": snap.scenario.value,
                "scenario_label": SCENARIO_LABELS[snap.scenario],
                "active_pid": snap.active_pid,
                "ready_queue": list(snap.ready_queue),
                "buffer_occupancy": snap.metrics.buffer_occupancy,
                "buffer_capacity": snap.buffer_capacity,
                "in_ptr": snap.in_ptr,
                "out_ptr": snap.out_ptr,
                "producer_speed": snap.producer_speed,
                "consumer_speed": snap.consumer_speed,
                "num_producers": sum(
                    1 for p in snap.processes if p.role == ProcessRole.PRODUCER
                ),
                "num_consumers": sum(
                    1 for p in snap.processes if p.role == ProcessRole.CONSUMER
                ),
                "semaphores": {
                    name: {
                        "value": sem.value,
                        "max_value": sem.max_value,
                        "waiting_queue": list(sem.waiting_queue),
                        "holder_id": sem.holder_id,
                        "last_op": sem.last_op,
                        "disabled": sem.disabled,
                    }
                    for name, sem in snap.semaphores.items()
                },
                "processes": [
                    {
                        "pid": p.pid,
                        "name": p.name,
                        "role": p.role.value,
                        "state": p.state.value,
                        "state_detail": p.state_detail,
                        "in_critical_section": p.in_critical_section,
                        "holding_mutex": p.holding_mutex,
                        "blocked_on": p.blocked_on,
                        "pc": p.pc,
                        "pc_label": p.pc_label,
                        "speed": p.speed,
                        "items_processed": p.items_processed,
                        "wait_steps": p.wait_steps,
                        "paused": p.paused,
                        "deadlocked": p.deadlocked,
                        "conflict": p.conflict,
                    }
                    for p in snap.processes
                ],
                "metrics": {
                    "total_produced": snap.metrics.total_produced,
                    "total_consumed": snap.metrics.total_consumed,
                    "buffer_occupancy": snap.metrics.buffer_occupancy,
                    "buffer_capacity": snap.metrics.buffer_capacity,
                    "race_conditions": snap.metrics.race_conditions,
                    "overflows": snap.metrics.overflows,
                    "underflows": snap.metrics.underflows,
                    "deadlock_detected": snap.metrics.deadlock_detected,
                    "active_cs_holders": list(snap.metrics.active_cs_holders),
                    "avg_wait_steps": snap.metrics.avg_wait_steps,
                },
                "alert_banner": snap.alert_banner,
                "recent_events": [
                    {
                        "step": ev.step,
                        "actor_id": ev.actor_id,
                        "kind": ev.kind,
                        "message": ev.message,
                        "severity": ev.severity.value,
                    }
                    for ev in snap.recent_events[-10:]
                ],
            }

    # ------------------------------------------------------------------
    # Timeline transport API (Step Forward / Rewind / Seek / Reset)
    # ------------------------------------------------------------------

    def step_forward(self) -> SimSnapshot:
        """Advance one step: replay future history if rewound, else simulate a new step."""
        with self._lock:
            if self._cursor < len(self._history) - 1:
                self._cursor += 1
                self._state = self._history[self._cursor].state.clone()
                return self._history[self._cursor].snapshot

            self._advance_one_step()
            snapshot = self._snapshot_from_state(self._state)
            self._history.append(
                _HistoryEntry(state=self._state.clone(), snapshot=snapshot)
            )
            if len(self._history) > MAX_HISTORY_STEPS:
                excess = len(self._history) - MAX_HISTORY_STEPS
                del self._history[:excess]
                self._history_offset += excess
            self._cursor = len(self._history) - 1
            return snapshot

    def step_backward(self, steps: int = 1) -> SimSnapshot:
        """Rewind the simulation by `steps` (clamped at oldest retained step)."""
        with self._lock:
            target = max(
                self._history_offset, self.current_step - max(0, int(steps))
            )
            return self.seek(target)

    def seek(self, step: int) -> SimSnapshot:
        """Jump instantaneously to any recorded step in `[oldest, total_steps]`."""
        with self._lock:
            min_step = self._history_offset
            max_step = self._history_offset + len(self._history) - 1
            target = _clamp_int(step, min_step, max_step)
            self._cursor = target - self._history_offset
            self._state = self._history[self._cursor].state.clone()
            return self._history[self._cursor].snapshot

    def reset(self, scenario: Optional[ScenarioMode] = None) -> SimSnapshot:
        """Reset simulation history to step 0 (optionally switching scenario)."""
        with self._lock:
            if scenario is not None:
                self._scenario = scenario
            capacity = (
                3
                if self._scenario == ScenarioMode.DEADLOCK_SWAP
                and scenario == ScenarioMode.DEADLOCK_SWAP
                else self._state.buffer_capacity
            )
            if scenario is not None and scenario != ScenarioMode.DEADLOCK_SWAP:
                capacity = self._preferred_capacity

            self._num_producers = sum(
                1 for p in self._state.processes if p.role == ProcessRole.PRODUCER
            )
            self._num_consumers = sum(
                1 for p in self._state.processes if p.role == ProcessRole.CONSUMER
            )

            self._state = self._build_initial_state(
                num_producers=self._num_producers,
                num_consumers=self._num_consumers,
                buffer_capacity=capacity,
                scenario=self._scenario,
            )
            snapshot = self._snapshot_from_state(self._state)
            self._history = [
                _HistoryEntry(state=self._state.clone(), snapshot=snapshot)
            ]
            self._history_offset = 0
            self._cursor = 0
            return snapshot

    def set_scenario(self, mode: ScenarioMode) -> SimSnapshot:
        """Switch to `mode`, applying its classroom speed/capacity preset and resetting."""
        with self._lock:
            return self.reset(scenario=mode)

    # ------------------------------------------------------------------
    # Live parameter mutation API (truncates future history if rewound)
    # ------------------------------------------------------------------

    def set_producer_speed(self, speed: float) -> SimSnapshot:
        """Update the speed multiplier for all Producer threads."""
        with self._lock:
            clamped = _clamp_speed(speed)
            if abs(clamped - self._state.producer_speed) < 1e-6:
                return self.current_snapshot()
            self._truncate_future_history()
            self._state.producer_speed = clamped
            for proc in self._state.processes:
                if proc.role == ProcessRole.PRODUCER:
                    proc.speed = clamped
            self._record_event(
                "system",
                "config",
                f"Producer speed set to {clamped:.2f}x",
            )
            return self._commit_current_mutation()

    def set_consumer_speed(self, speed: float) -> SimSnapshot:
        """Update the speed multiplier for all Consumer threads."""
        with self._lock:
            clamped = _clamp_speed(speed)
            if abs(clamped - self._state.consumer_speed) < 1e-6:
                return self.current_snapshot()
            self._truncate_future_history()
            self._state.consumer_speed = clamped
            for proc in self._state.processes:
                if proc.role == ProcessRole.CONSUMER:
                    proc.speed = clamped
            self._record_event(
                "system",
                "config",
                f"Consumer speed set to {clamped:.2f}x",
            )
            return self._commit_current_mutation()

    def set_process_speed(self, pid: str, speed: float) -> SimSnapshot:
        """Update the speed multiplier for a single thread by ID."""
        with self._lock:
            proc = self._find_runtime_process(pid)
            if proc is None:
                return self.current_snapshot()
            clamped = _clamp_speed(speed)
            if abs(clamped - proc.speed) < 1e-6:
                return self.current_snapshot()
            self._truncate_future_history()
            proc = self._find_runtime_process(pid)
            assert proc is not None
            proc.speed = clamped
            self._record_event(
                proc.pid,
                "config",
                f"{proc.name} ({proc.pid}) speed set to {clamped:.2f}x",
            )
            return self._commit_current_mutation()

    def set_process_paused(self, pid: str, paused: bool) -> SimSnapshot:
        """Pause or resume a single worker thread."""
        with self._lock:
            proc = self._find_runtime_process(pid)
            target_paused = bool(paused)
            if proc is None or proc.paused == target_paused:
                return self.current_snapshot()
            self._truncate_future_history()
            proc = self._find_runtime_process(pid)
            assert proc is not None
            proc.paused = target_paused
            if proc.paused and self._state.active_pid == proc.pid:
                self._state.active_pid = None
            if not proc.paused and self._state.deadlock_detected:
                self._clear_deadlock_flags_if_runnable()
            proc.state_detail = "Paused manually" if proc.paused else "Resumed -> Ready"
            action = "paused" if proc.paused else "resumed"
            self._record_event(
                proc.pid,
                "config",
                f"{proc.name} ({proc.pid}) {action}",
            )
            self._sync_ready_queue()
            return self._commit_current_mutation()

    def add_producer(self) -> SimSnapshot:
        """Add a new Producer thread (up to 6 total)."""
        with self._lock:
            producers = [
                p for p in self._state.processes if p.role == ProcessRole.PRODUCER
            ]
            if len(producers) >= MAX_WORKERS:
                return self.current_snapshot()

            self._truncate_future_history()
            used_numbers = {
                p.number
                for p in self._state.processes
                if p.role == ProcessRole.PRODUCER
            }
            next_num = next(n for n in range(1, MAX_WORKERS + 1) if n not in used_numbers)
            new_proc = _ProcessRuntime(
                pid=f"P{next_num}",
                name=f"Producer {next_num}",
                number=next_num,
                role=ProcessRole.PRODUCER,
                speed=self._state.producer_speed,
                last_run_step=self._state.step - 1,
            )
            self._insert_process_sorted(new_proc)
            self._num_producers = sum(
                1 for p in self._state.processes if p.role == ProcessRole.PRODUCER
            )
            self._record_event(
                new_proc.pid,
                "config",
                f"Added {new_proc.name} ({new_proc.pid})",
            )
            self._sync_ready_queue()
            return self._commit_current_mutation()

    def remove_producer(self) -> SimSnapshot:
        """Remove the highest-numbered Producer thread (down to 1 minimum)."""
        with self._lock:
            producers = [
                p for p in self._state.processes if p.role == ProcessRole.PRODUCER
            ]
            if len(producers) <= MIN_WORKERS:
                return self.current_snapshot()

            self._truncate_future_history()
            producers = [
                p for p in self._state.processes if p.role == ProcessRole.PRODUCER
            ]
            target = max(producers, key=lambda p: p.number)
            self._safely_remove_process(target)
            self._num_producers = sum(
                1 for p in self._state.processes if p.role == ProcessRole.PRODUCER
            )
            self._record_event(
                target.pid,
                "config",
                f"Removed {target.name} ({target.pid})",
            )
            self._sync_ready_queue()
            return self._commit_current_mutation()

    def add_consumer(self) -> SimSnapshot:
        """Add a new Consumer thread (up to 6 total)."""
        with self._lock:
            consumers = [
                p for p in self._state.processes if p.role == ProcessRole.CONSUMER
            ]
            if len(consumers) >= MAX_WORKERS:
                return self.current_snapshot()

            self._truncate_future_history()
            used_numbers = {
                p.number
                for p in self._state.processes
                if p.role == ProcessRole.CONSUMER
            }
            next_num = next(n for n in range(1, MAX_WORKERS + 1) if n not in used_numbers)
            new_proc = _ProcessRuntime(
                pid=f"C{next_num}",
                name=f"Consumer {next_num}",
                number=next_num,
                role=ProcessRole.CONSUMER,
                speed=self._state.consumer_speed,
                last_run_step=self._state.step - 1,
            )
            self._insert_process_sorted(new_proc)
            self._num_consumers = sum(
                1 for p in self._state.processes if p.role == ProcessRole.CONSUMER
            )
            self._record_event(
                new_proc.pid,
                "config",
                f"Added {new_proc.name} ({new_proc.pid})",
            )
            self._sync_ready_queue()
            return self._commit_current_mutation()

    def remove_consumer(self) -> SimSnapshot:
        """Remove the highest-numbered Consumer thread (down to 1 minimum)."""
        with self._lock:
            consumers = [
                p for p in self._state.processes if p.role == ProcessRole.CONSUMER
            ]
            if len(consumers) <= MIN_WORKERS:
                return self.current_snapshot()

            self._truncate_future_history()
            consumers = [
                p for p in self._state.processes if p.role == ProcessRole.CONSUMER
            ]
            target = max(consumers, key=lambda p: p.number)
            self._safely_remove_process(target)
            self._num_consumers = sum(
                1 for p in self._state.processes if p.role == ProcessRole.CONSUMER
            )
            self._record_event(
                target.pid,
                "config",
                f"Removed {target.name} ({target.pid})",
            )
            self._sync_ready_queue()
            return self._commit_current_mutation()

    def set_buffer_capacity(self, capacity: int) -> SimSnapshot:
        """Resize the bounded buffer to `capacity` in `[2, 12]` preserving invariants."""
        with self._lock:
            new_cap = _clamp_int(capacity, MIN_BUFFER_CAPACITY, MAX_BUFFER_CAPACITY)
            old_cap = self._state.buffer_capacity
            if new_cap == old_cap:
                self._preferred_capacity = new_cap
                return self.current_snapshot()

            self._truncate_future_history()
            live_items = self._extract_fifo_items()

            if self._state.scenario == ScenarioMode.UNSYNCHRONIZED:
                if new_cap < len(live_items):
                    self._record_event(
                        "system",
                        "config",
                        (
                            f"Cannot shrink buffer from {old_cap} to {new_cap}: "
                            f"{len(live_items)} items currently in buffer"
                        ),
                        AlertSeverity.WARNING,
                    )
                    self._sync_ready_queue()
                    return self._commit_current_mutation()

                self._preferred_capacity = new_cap
                self._state.buffer_capacity = new_cap
                self._state.buffer_slots = live_items + [None] * (new_cap - len(live_items))
                self._state.out_ptr = 0
                self._state.in_ptr = len(live_items) % new_cap
                for p in self._state.processes:
                    if p.cached_slot is not None:
                        p.cached_slot = p.cached_slot % new_cap
                self._sync_unsynchronized_semaphores()
                self._record_event(
                    "system",
                    "config",
                    f"Buffer capacity resized from {old_cap} to {new_cap}",
                )
                self._sync_ready_queue()
                return self._commit_current_mutation()

            if new_cap > old_cap:
                # Growing the buffer adds extra empty permits and can wake blocked producers.
                self._preferred_capacity = new_cap
                delta = new_cap - old_cap
                self._state.buffer_capacity = new_cap
                self._state.buffer_slots = live_items + [None] * (new_cap - len(live_items))
                self._state.out_ptr = 0
                self._state.in_ptr = len(live_items) % new_cap
                self._state.empty_sem.max_value = new_cap
                self._state.full_sem.max_value = new_cap
                for _ in range(delta):
                    woken_pid = self._state.empty_sem.signal("system")
                    if woken_pid is not None:
                        self._wake_from_empty(woken_pid)
                if self._state.deadlock_detected:
                    self._clear_deadlock_flags_if_runnable()
                self._record_event(
                    "system",
                    "config",
                    f"Buffer expanded from {old_cap} to {new_cap} slots (+{delta} empty)",
                )
            elif (
                self._state.empty_sem.value >= (old_cap - new_cap)
                and len(live_items) <= new_cap
            ):
                # Enough free empty permits exist to shrink cleanly without dropping items or reservations.
                self._preferred_capacity = new_cap
                delta = old_cap - new_cap
                self._state.buffer_capacity = new_cap
                self._state.buffer_slots = live_items + [None] * (new_cap - len(live_items))
                self._state.out_ptr = 0
                self._state.in_ptr = len(live_items) % new_cap
                self._state.empty_sem.value -= delta
                self._state.empty_sem.max_value = new_cap
                self._state.full_sem.max_value = new_cap
                self._record_event(
                    "system",
                    "config",
                    f"Buffer shrunk from {old_cap} to {new_cap} slots",
                )
            else:
                # Refuse shrinking below current occupancy or active in-transit reservations.
                self._record_event(
                    "system",
                    "config",
                    (
                        f"Cannot shrink buffer from {old_cap} to {new_cap}: "
                        f"occupancy={len(live_items)}, empty={self._state.empty_sem.value} "
                        f"(need {old_cap - new_cap} free slots without active reservations)"
                    ),
                    AlertSeverity.WARNING,
                )

            self._sync_ready_queue()
            return self._commit_current_mutation()

    # ------------------------------------------------------------------
    # Core discrete-event scheduler & step execution
    # ------------------------------------------------------------------

    def _build_initial_state(
        self,
        num_producers: int,
        num_consumers: int,
        buffer_capacity: int,
        scenario: ScenarioMode,
    ) -> _EngineState:
        prod_speed, cons_speed = _SCENARIO_SPEED_DEFAULTS[scenario]
        processes: list[_ProcessRuntime] = []

        for idx in range(1, num_producers + 1):
            processes.append(
                _ProcessRuntime(
                    pid=f"P{idx}",
                    name=f"Producer {idx}",
                    number=idx,
                    role=ProcessRole.PRODUCER,
                    speed=prod_speed,
                    last_run_step=idx - (num_producers + num_consumers + 2),
                )
            )
        for idx in range(1, num_consumers + 1):
            processes.append(
                _ProcessRuntime(
                    pid=f"C{idx}",
                    name=f"Consumer {idx}",
                    number=idx,
                    role=ProcessRole.CONSUMER,
                    speed=cons_speed,
                    last_run_step=(
                        num_producers + idx - (num_producers + num_consumers + 2)
                    ),
                )
            )

        if scenario == ScenarioMode.UNSYNCHRONIZED:
            empty_sem = CountingSemaphore(
                "empty",
                0,
                buffer_capacity,
                last_op="DISABLED (Unsynchronized mode)",
            )
            full_sem = CountingSemaphore(
                "full",
                0,
                buffer_capacity,
                last_op="DISABLED (Unsynchronized mode)",
            )
            mutex = BinaryMutex(
                "mutex",
                initial=0,
                last_op="DISABLED (Unsynchronized mode)",
            )
        else:
            empty_sem = CountingSemaphore("empty", buffer_capacity, buffer_capacity)
            full_sem = CountingSemaphore("full", 0, buffer_capacity)
            mutex = BinaryMutex("mutex")

        initial_banner: Optional[str] = None
        if scenario == ScenarioMode.UNSYNCHRONIZED:
            initial_banner = (
                "UNSYNCHRONIZED MODE: Semaphores and mutex disabled — "
                "watch for race conditions, overflows, and underflows."
            )

        state = _EngineState(
            step=0,
            scenario=scenario,
            buffer_capacity=buffer_capacity,
            buffer_slots=[None] * buffer_capacity,
            in_ptr=0,
            out_ptr=0,
            empty_sem=empty_sem,
            full_sem=full_sem,
            mutex=mutex,
            processes=processes,
            producer_speed=prod_speed,
            consumer_speed=cons_speed,
            alert_banner=initial_banner,
            events=[
                SimEvent(
                    step=0,
                    actor_id="system",
                    kind="init",
                    message=(
                        f"Initialized {SCENARIO_LABELS[scenario]} "
                        f"({num_producers}P / {num_consumers}C, buffer={buffer_capacity})"
                    ),
                )
            ],
            occupancy_history=[0],
            active_pid=None,
            ready_queue=[p.pid for p in processes],
        )
        return state

    def _advance_one_step(self) -> None:
        """Execute a single deterministic tick of the simulation."""
        st = self._state
        st.step += 1
        st.latest_transfer = None

        # 1. Track wait steps for every actively blocked (non-paused) thread.
        for proc in st.processes:
            if not proc.paused and proc.blocked_on is not None:
                proc.wait_steps += 1

        # 2. Identify runnable threads (neither paused nor blocked on a semaphore).
        runnable = [
            p for p in st.processes if not p.paused and p.blocked_on is None
        ]

        # 3. Handle stalled / deadlocked states when no thread can run.
        if not runnable:
            st.active_pid = None
            st.ready_queue = []
            self._handle_no_runnable_processes()
            self._append_occupancy()
            return

        # 4. Weighted Round-Robin selection: dispatch a single thread onto the CPU.
        total_weight = sum(p.speed for p in runnable)
        for proc in runnable:
            proc.credit += proc.speed

        chosen = max(
            runnable,
            key=lambda p: (
                round(p.credit, 6),
                -p.last_run_step,
                0 if p.role == ProcessRole.PRODUCER else 1,
                -p.number,
            ),
        )
        chosen.credit -= total_weight
        chosen.last_run_step = st.step
        st.active_pid = chosen.pid

        # 5. Execute the chosen thread's current pseudocode instruction.
        if st.scenario == ScenarioMode.UNSYNCHRONIZED:
            self._execute_unsynchronized(chosen)
        elif st.scenario == ScenarioMode.DEADLOCK_SWAP:
            self._execute_deadlock_swap(chosen)
        else:
            self._execute_synchronized(chosen)

        # 6. Check immediately if that step sealed a circular-wait deadlock.
        if st.scenario == ScenarioMode.DEADLOCK_SWAP:
            remaining_runnable = [
                p for p in st.processes if not p.paused and p.blocked_on is None
            ]
            if not remaining_runnable:
                self._handle_no_runnable_processes()

        if chosen.paused or chosen.deadlocked or chosen.blocked_on is not None:
            st.active_pid = None

        self._sync_ready_queue()
        self._append_occupancy()

    def _execute_synchronized(self, proc: _ProcessRuntime) -> None:
        """Execute one instruction in SYNCHRONIZED / PRODUCER_HEAVY / CONSUMER_HEAVY."""
        st = self._state

        if proc.role == ProcessRole.PRODUCER:
            if proc.pc == 0:
                item = self._create_item(proc)
                proc.current_item = item
                proc.pc = 1
                proc.state_detail = f"Produced {item.label}"
                self._record_event(
                    proc.pid, "produce_item", f"{proc.pid} created item {item.label}"
                )

            elif proc.pc == 1:
                # wait(empty)
                if proc.pending_empty_wake:
                    proc.pending_empty_wake = False
                    proc.has_empty_permit = True
                    proc.pc = 2
                    proc.state_detail = "Acquired empty slot permit"
                    self._record_event(
                        proc.pid,
                        "wait_empty",
                        f"{proc.pid} resumed wait(empty) with handed-off permit",
                    )
                elif st.empty_sem.wait(proc.pid):
                    proc.has_empty_permit = True
                    proc.pc = 2
                    proc.state_detail = "Acquired empty slot permit"
                    self._record_event(
                        proc.pid,
                        "wait_empty",
                        f"{proc.pid} wait(empty) acquired (empty={st.empty_sem.value})",
                    )
                else:
                    proc.blocked_on = "empty"
                    proc.state_detail = "Waiting on empty (buffer full)"
                    self._record_event(
                        proc.pid,
                        "blocked_empty",
                        f"{proc.pid} blocked on wait(empty) — buffer full",
                        AlertSeverity.WARNING,
                    )

            elif proc.pc == 2:
                # wait(mutex)
                if proc.pending_mutex_wake:
                    proc.pending_mutex_wake = False
                    proc.holding_mutex = True
                    proc.in_critical_section = True
                    proc.pc = 3
                    proc.state_detail = "Entered Critical Section (holds mutex)"
                    self._record_event(
                        proc.pid,
                        "wait_mutex",
                        f"{proc.pid} resumed with mutex and entered Critical Section",
                    )
                elif st.mutex.wait(proc.pid):
                    proc.holding_mutex = True
                    proc.in_critical_section = True
                    proc.pc = 3
                    proc.state_detail = "Entered Critical Section (holds mutex)"
                    self._record_event(
                        proc.pid,
                        "wait_mutex",
                        f"{proc.pid} acquired mutex and entered Critical Section",
                    )
                else:
                    proc.blocked_on = "mutex"
                    holder = st.mutex.holder_id or "?"
                    proc.state_detail = f"Blocked on mutex (held by {holder})"
                    self._record_event(
                        proc.pid,
                        "blocked_mutex",
                        f"{proc.pid} blocked on wait(mutex) — held by {holder}",
                        AlertSeverity.WARNING,
                    )

            elif proc.pc == 3:
                # CRITICAL SECTION: buffer[in] = item; in = (in+1)%N
                slot = st.in_ptr
                item = proc.current_item or self._create_item(proc)
                st.buffer_slots[slot] = item
                st.in_ptr = (slot + 1) % st.buffer_capacity
                st.total_produced += 1
                proc.items_processed += 1
                proc.current_item = None
                proc.has_empty_permit = False
                proc.wrote_item_pending_signal = True
                proc.pc = 4
                proc.state_detail = f"Wrote {item.label} to slot {slot}"
                st.latest_transfer = TransferAnimation(
                    item=item,
                    source_id=proc.pid,
                    target_id=f"slot-{slot}",
                    slot_index=slot,
                    kind="produce",
                    step=st.step,
                )
                self._record_event(
                    proc.pid,
                    "buffer_write",
                    f"{proc.pid} wrote {item.label} -> buffer[{slot}] (in={(slot + 1) % st.buffer_capacity})",
                )

            elif proc.pc == 4:
                # signal(mutex)
                proc.holding_mutex = False
                proc.in_critical_section = False
                proc.pc = 5
                woken_pid = st.mutex.signal(proc.pid)
                if woken_pid is not None:
                    self._wake_from_mutex(woken_pid)
                    proc.state_detail = f"Released mutex -> {woken_pid}"
                    self._record_event(
                        proc.pid,
                        "signal_mutex",
                        f"{proc.pid} signal(mutex) -> handed lock to {woken_pid}",
                    )
                else:
                    proc.state_detail = "Released mutex (free)"
                    self._record_event(
                        proc.pid,
                        "signal_mutex",
                        f"{proc.pid} signal(mutex) -> mutex is free",
                    )

            elif proc.pc == 5:
                # signal(full)
                proc.wrote_item_pending_signal = False
                proc.pc = 0
                woken_pid = st.full_sem.signal(proc.pid)
                if woken_pid is not None:
                    self._wake_from_full(woken_pid)
                    proc.state_detail = f"Signaled full -> woke {woken_pid}"
                    self._record_event(
                        proc.pid,
                        "signal_full",
                        f"{proc.pid} signal(full) -> woke waiting {woken_pid}",
                    )
                else:
                    proc.state_detail = "Signaled full"
                    self._record_event(
                        proc.pid,
                        "signal_full",
                        f"{proc.pid} signal(full) -> full={st.full_sem.value}",
                    )

        else:
            # CONSUMER
            if proc.pc == 0:
                # wait(full)
                if proc.pending_full_wake:
                    proc.pending_full_wake = False
                    proc.has_full_permit = True
                    proc.pc = 1
                    proc.state_detail = "Acquired full slot permit"
                    self._record_event(
                        proc.pid,
                        "wait_full",
                        f"{proc.pid} resumed wait(full) with handed-off permit",
                    )
                elif st.full_sem.wait(proc.pid):
                    proc.has_full_permit = True
                    proc.pc = 1
                    proc.state_detail = "Acquired full slot permit"
                    self._record_event(
                        proc.pid,
                        "wait_full",
                        f"{proc.pid} wait(full) acquired (full={st.full_sem.value})",
                    )
                else:
                    proc.blocked_on = "full"
                    proc.state_detail = "Waiting on full (buffer empty)"
                    self._record_event(
                        proc.pid,
                        "blocked_full",
                        f"{proc.pid} blocked on wait(full) — buffer empty",
                        AlertSeverity.WARNING,
                    )

            elif proc.pc == 1:
                # wait(mutex)
                if proc.pending_mutex_wake:
                    proc.pending_mutex_wake = False
                    proc.holding_mutex = True
                    proc.in_critical_section = True
                    proc.pc = 2
                    proc.state_detail = "Entered Critical Section (holds mutex)"
                    self._record_event(
                        proc.pid,
                        "wait_mutex",
                        f"{proc.pid} resumed with mutex and entered Critical Section",
                    )
                elif st.mutex.wait(proc.pid):
                    proc.holding_mutex = True
                    proc.in_critical_section = True
                    proc.pc = 2
                    proc.state_detail = "Entered Critical Section (holds mutex)"
                    self._record_event(
                        proc.pid,
                        "wait_mutex",
                        f"{proc.pid} acquired mutex and entered Critical Section",
                    )
                else:
                    proc.blocked_on = "mutex"
                    holder = st.mutex.holder_id or "?"
                    proc.state_detail = f"Blocked on mutex (held by {holder})"
                    self._record_event(
                        proc.pid,
                        "blocked_mutex",
                        f"{proc.pid} blocked on wait(mutex) — held by {holder}",
                        AlertSeverity.WARNING,
                    )

            elif proc.pc == 2:
                # CRITICAL SECTION: item = buffer[out]; out = (out+1)%N
                slot = st.out_ptr
                item = st.buffer_slots[slot]
                st.buffer_slots[slot] = None
                st.out_ptr = (slot + 1) % st.buffer_capacity
                st.total_consumed += 1
                proc.items_processed += 1
                proc.current_item = item
                proc.has_full_permit = False
                proc.read_item_pending_signal = True
                proc.pc = 3
                label = item.label if item is not None else "?"
                proc.state_detail = f"Read {label} from slot {slot}"
                if item is not None:
                    st.latest_transfer = TransferAnimation(
                        item=item,
                        source_id=f"slot-{slot}",
                        target_id=proc.pid,
                        slot_index=slot,
                        kind="consume",
                        step=st.step,
                    )
                self._record_event(
                    proc.pid,
                    "buffer_read",
                    f"{proc.pid} read {label} <- buffer[{slot}] (out={(slot + 1) % st.buffer_capacity})",
                )

            elif proc.pc == 3:
                # signal(mutex)
                proc.holding_mutex = False
                proc.in_critical_section = False
                proc.pc = 4
                woken_pid = st.mutex.signal(proc.pid)
                if woken_pid is not None:
                    self._wake_from_mutex(woken_pid)
                    proc.state_detail = f"Released mutex -> {woken_pid}"
                    self._record_event(
                        proc.pid,
                        "signal_mutex",
                        f"{proc.pid} signal(mutex) -> handed lock to {woken_pid}",
                    )
                else:
                    proc.state_detail = "Released mutex (free)"
                    self._record_event(
                        proc.pid,
                        "signal_mutex",
                        f"{proc.pid} signal(mutex) -> mutex is free",
                    )

            elif proc.pc == 4:
                # signal(empty)
                proc.read_item_pending_signal = False
                proc.pc = 5
                woken_pid = st.empty_sem.signal(proc.pid)
                if woken_pid is not None:
                    self._wake_from_empty(woken_pid)
                    proc.state_detail = f"Signaled empty -> woke {woken_pid}"
                    self._record_event(
                        proc.pid,
                        "signal_empty",
                        f"{proc.pid} signal(empty) -> woke waiting {woken_pid}",
                    )
                else:
                    proc.state_detail = "Signaled empty"
                    self._record_event(
                        proc.pid,
                        "signal_empty",
                        f"{proc.pid} signal(empty) -> empty={st.empty_sem.value}",
                    )

            elif proc.pc == 5:
                # consume_item(item)
                label = proc.current_item.label if proc.current_item else "item"
                proc.current_item = None
                proc.pc = 0
                proc.state_detail = f"Consumed {label}"
                self._record_event(
                    proc.pid, "consume_item", f"{proc.pid} finished consuming {label}"
                )

    def _execute_deadlock_swap(self, proc: _ProcessRuntime) -> None:
        """Execute one instruction in DEADLOCK_SWAP (Producer swaps wait(mutex)/wait(empty))."""
        st = self._state

        if proc.role == ProcessRole.CONSUMER:
            # Consumers run the normal textbook sequence.
            self._execute_synchronized(proc)
            return

        # Producer with SWAPPED lines 1 & 2:
        # 1: wait(mutex)  <-- locks mutex FIRST!
        # 2: wait(empty)  <-- blocks while STILL holding mutex when buffer is full!
        if proc.pc == 0:
            item = self._create_item(proc)
            proc.current_item = item
            proc.pc = 1
            proc.state_detail = f"Produced {item.label}"
            self._record_event(
                proc.pid, "produce_item", f"{proc.pid} created item {item.label}"
            )

        elif proc.pc == 1:
            # BUG: wait(mutex) BEFORE wait(empty)!
            if proc.pending_mutex_wake:
                proc.pending_mutex_wake = False
                proc.holding_mutex = True
                proc.in_critical_section = False
                proc.pc = 2
                proc.state_detail = "Holds mutex BEFORE checking empty!"
                self._record_event(
                    proc.pid,
                    "wait_mutex",
                    f"{proc.pid} resumed with mutex BEFORE wait(empty) [unsafe order]",
                    AlertSeverity.WARNING,
                )
            elif st.mutex.wait(proc.pid):
                proc.holding_mutex = True
                proc.in_critical_section = False
                proc.pc = 2
                proc.state_detail = "Holds mutex BEFORE checking empty!"
                self._record_event(
                    proc.pid,
                    "wait_mutex",
                    f"{proc.pid} acquired mutex BEFORE wait(empty) [unsafe order]",
                    AlertSeverity.WARNING,
                )
            else:
                proc.blocked_on = "mutex"
                holder = st.mutex.holder_id or "?"
                proc.state_detail = f"Blocked on mutex (held by {holder})"
                self._record_event(
                    proc.pid,
                    "blocked_mutex",
                    f"{proc.pid} blocked on wait(mutex) — held by {holder}",
                    AlertSeverity.WARNING,
                )

        elif proc.pc == 2:
            # wait(empty) while STILL holding mutex!
            if proc.pending_empty_wake:
                proc.pending_empty_wake = False
                proc.has_empty_permit = True
                proc.in_critical_section = True
                proc.pc = 3
                proc.state_detail = "Entered Critical Section (holds mutex)"
                self._record_event(
                    proc.pid,
                    "wait_empty",
                    f"{proc.pid} resumed wait(empty) with handed-off permit",
                )
            elif st.empty_sem.wait(proc.pid):
                proc.has_empty_permit = True
                proc.in_critical_section = True
                proc.pc = 3
                proc.state_detail = "Entered Critical Section (holds mutex)"
                self._record_event(
                    proc.pid,
                    "wait_empty",
                    f"{proc.pid} wait(empty) acquired (empty={st.empty_sem.value})",
                )
            else:
                proc.blocked_on = "empty"
                proc.in_critical_section = False
                proc.state_detail = "Blocked on empty WHILE HOLDING mutex!"
                self._record_event(
                    proc.pid,
                    "blocked_empty",
                    f"{proc.pid} blocked on wait(empty) WHILE HOLDING mutex! Circular wait forming!",
                    AlertSeverity.CRITICAL,
                )

        else:
            # Lines 3, 4, 5 match the standard producer sequence.
            self._execute_synchronized(proc)

    def _execute_unsynchronized(self, proc: _ProcessRuntime) -> None:
        """Execute one instruction in UNSYNCHRONIZED mode (no locks -> pointer races/overflows/underflows)."""
        st = self._state

        if proc.role == ProcessRole.PRODUCER:
            if proc.pc == 0:
                proc.conflict = False
                proc.cached_slot = None
                item = self._create_item(proc)
                proc.current_item = item
                proc.pc = 1
                proc.state_detail = f"Produced {item.label}"
                self._record_event(
                    proc.pid, "produce_item", f"{proc.pid} created {item.label}"
                )
            elif proc.pc == 1:
                proc.pc = 2
                proc.state_detail = "Skipped wait(empty) — unsafe!"
            elif proc.pc == 2:
                proc.cached_slot = st.in_ptr
                proc.in_critical_section = True
                proc.pc = 3
                proc.state_detail = (
                    f"Entered CS WITHOUT mutex (read in={proc.cached_slot})"
                )
                self._check_unsynchronized_race(proc)
            elif proc.pc == 3:
                slot = (
                    proc.cached_slot
                    if proc.cached_slot is not None
                    else st.in_ptr
                ) % st.buffer_capacity
                proc.cached_slot = None
                item = proc.current_item or self._create_item(proc)
                existing = st.buffer_slots[slot]
                if existing is not None:
                    # Real buffer overflow / lost-update overwrite: unread item overwritten!
                    st.overflows += 1
                    proc.conflict = True
                    proc.state_detail = f"OVERFLOW at slot {slot}!"
                    msg = (
                        f"BUFFER OVERFLOW: {proc.pid} overwrote unread "
                        f"{existing.label} at slot {slot} with {item.label}!"
                    )
                    st.alert_banner = msg
                    self._record_event(
                        proc.pid, "overflow", msg, AlertSeverity.CRITICAL
                    )
                else:
                    proc.state_detail = f"Unprotected write -> slot {slot}"
                    self._record_event(
                        proc.pid,
                        "buffer_write",
                        f"{proc.pid} wrote {item.label} -> buffer[{slot}] (NO LOCK)",
                    )
                st.buffer_slots[slot] = item
                st.in_ptr = (slot + 1) % st.buffer_capacity
                st.total_produced += 1
                proc.items_processed += 1
                proc.current_item = None
                proc.pc = 4
                st.latest_transfer = TransferAnimation(
                    item=item,
                    source_id=proc.pid,
                    target_id=f"slot-{slot}",
                    slot_index=slot,
                    kind="produce",
                    step=st.step,
                )
                self._check_unsynchronized_race(proc)
            elif proc.pc == 4:
                proc.in_critical_section = False
                proc.conflict = False
                proc.pc = 5
                proc.state_detail = "Exited buffer (no mutex)"
            elif proc.pc == 5:
                proc.pc = 0
                proc.state_detail = "Skipped signal(full)"

        else:
            # Unsynchronized consumer
            if proc.pc == 0:
                proc.conflict = False
                proc.cached_slot = None
                proc.pc = 1
                proc.state_detail = "Skipped wait(full) — unsafe!"
            elif proc.pc == 1:
                proc.cached_slot = st.out_ptr
                proc.in_critical_section = True
                proc.pc = 2
                proc.state_detail = (
                    f"Entered CS WITHOUT mutex (read out={proc.cached_slot})"
                )
                self._check_unsynchronized_race(proc)
            elif proc.pc == 2:
                slot = (
                    proc.cached_slot
                    if proc.cached_slot is not None
                    else st.out_ptr
                ) % st.buffer_capacity
                proc.cached_slot = None
                item = st.buffer_slots[slot]
                if item is None:
                    # Real buffer underflow: reading an empty slot (or stale pointer)!
                    st.underflows += 1
                    proc.conflict = True
                    proc.state_detail = f"UNDERFLOW at slot {slot}!"
                    msg = (
                        f"BUFFER UNDERFLOW: {proc.pid} attempted to read empty "
                        f"slot {slot} (no data available)!"
                    )
                    st.alert_banner = msg
                    self._record_event(
                        proc.pid, "underflow", msg, AlertSeverity.CRITICAL
                    )
                else:
                    st.buffer_slots[slot] = None
                    st.total_consumed += 1
                    proc.items_processed += 1
                    proc.current_item = item
                    proc.state_detail = f"Unprotected read <- slot {slot}"
                    st.latest_transfer = TransferAnimation(
                        item=item,
                        source_id=f"slot-{slot}",
                        target_id=proc.pid,
                        slot_index=slot,
                        kind="consume",
                        step=st.step,
                    )
                    self._record_event(
                        proc.pid,
                        "buffer_read",
                        f"{proc.pid} read {item.label} <- buffer[{slot}] (NO LOCK)",
                    )
                st.out_ptr = (slot + 1) % st.buffer_capacity
                proc.pc = 3
                self._check_unsynchronized_race(proc)
            elif proc.pc == 3:
                proc.in_critical_section = False
                proc.conflict = False
                proc.pc = 4
                proc.state_detail = "Exited buffer (no mutex)"
            elif proc.pc == 4:
                proc.pc = 5
                proc.state_detail = "Skipped signal(empty)"
            elif proc.pc == 5:
                proc.current_item = None
                proc.pc = 0
                proc.state_detail = "Finished cycle"

        self._sync_unsynchronized_semaphores()

    def _check_unsynchronized_race(self, actor: _ProcessRuntime) -> None:
        """Detect simultaneous Critical Section occupancy when mutex is disabled."""
        st = self._state
        holders = [p for p in st.processes if p.in_critical_section]
        if len(holders) >= 2:
            st.race_conditions += 1
            names = ", ".join(p.pid for p in holders)
            for p in holders:
                p.conflict = True
                p.state_detail = f"RACE CONDITION with {names}"
            msg = (
                f"RACE CONDITION: {names} entered the Critical Section "
                f"simultaneously without mutex protection!"
            )
            st.alert_banner = msg
            self._record_event(
                actor.pid, "race_condition", msg, AlertSeverity.CRITICAL
            )

    def _handle_no_runnable_processes(self) -> None:
        """Check whether zero runnable threads means circular-wait deadlock or user pause."""
        st = self._state
        active = [p for p in st.processes if not p.paused]
        if not active:
            return

        holder_pid = st.mutex.holder_id
        holder = self._find_runtime_process(holder_pid) if holder_pid else None

        # Classic circular wait: mutex holder is itself blocked on a counting semaphore
        # (`empty` or `full`), and no other active thread can run to signal it.
        is_circular_deadlock = holder is not None and holder.blocked_on is not None

        if is_circular_deadlock:
            assert holder is not None
            first_detection = not st.deadlock_detected
            st.deadlock_detected = True
            wait_target = holder.blocked_on
            holder_label = holder.pid
            st.alert_banner = (
                f"DEADLOCK DETECTED (Circular Wait): {holder_label} holds mutex "
                f"while blocked on {wait_target}=0; waiting consumers require "
                f"mutex before they can call signal({wait_target})."
            )
            for p in active:
                p.deadlocked = True
                if p.pid == holder_label:
                    p.state_detail = (
                        f"DEADLOCKED: holds mutex, blocked on {wait_target}=0"
                    )
                else:
                    p.state_detail = (
                        f"DEADLOCKED: blocked on {p.blocked_on} (held by {holder_label})"
                    )
            if first_detection:
                self._record_event(
                    holder_label,
                    "deadlock",
                    st.alert_banner,
                    AlertSeverity.CRITICAL,
                )

    # ------------------------------------------------------------------
    # Semaphore wakeup & invariant-preserving mutation helpers
    # ------------------------------------------------------------------

    def _wake_from_empty(self, pid: str) -> None:
        proc = self._find_runtime_process(pid)
        if proc is None:
            return
        proc.blocked_on = None
        proc.has_empty_permit = True
        proc.pending_empty_wake = True
        proc.credit = min(proc.credit, 0.0)
        proc.state_detail = "Woken -> Ready queue"

    def _wake_from_full(self, pid: str) -> None:
        proc = self._find_runtime_process(pid)
        if proc is None:
            return
        proc.blocked_on = None
        proc.has_full_permit = True
        proc.pending_full_wake = True
        proc.credit = min(proc.credit, 0.0)
        proc.state_detail = "Woken -> Ready queue"

    def _wake_from_mutex(self, pid: str) -> None:
        proc = self._find_runtime_process(pid)
        if proc is None:
            return
        proc.blocked_on = None
        proc.holding_mutex = True
        proc.pending_mutex_wake = True
        proc.in_critical_section = False
        proc.credit = min(proc.credit, 0.0)
        proc.state_detail = "Woken -> Ready queue"

    def _safely_remove_process(self, proc: _ProcessRuntime) -> None:
        """Remove `proc` while releasing any held locks/permits so invariants stay intact."""
        st = self._state
        if st.active_pid == proc.pid:
            st.active_pid = None
        st.empty_sem.remove_waiter(proc.pid)
        st.full_sem.remove_waiter(proc.pid)
        st.mutex.remove_waiter(proc.pid)

        if proc.holding_mutex or st.mutex.holder_id == proc.pid:
            proc.holding_mutex = False
            proc.in_critical_section = False
            proc.pending_mutex_wake = False
            woken_pid = st.mutex.signal(proc.pid)
            if woken_pid is not None:
                self._wake_from_mutex(woken_pid)

        if st.scenario != ScenarioMode.UNSYNCHRONIZED:
            if proc.has_empty_permit:
                proc.has_empty_permit = False
                proc.pending_empty_wake = False
                woken = st.empty_sem.signal(proc.pid)
                if woken is not None:
                    self._wake_from_empty(woken)
            if proc.wrote_item_pending_signal:
                proc.wrote_item_pending_signal = False
                woken = st.full_sem.signal(proc.pid)
                if woken is not None:
                    self._wake_from_full(woken)
            if proc.has_full_permit:
                proc.has_full_permit = False
                proc.pending_full_wake = False
                woken = st.full_sem.signal(proc.pid)
                if woken is not None:
                    self._wake_from_full(woken)
            if proc.read_item_pending_signal:
                proc.read_item_pending_signal = False
                woken = st.empty_sem.signal(proc.pid)
                if woken is not None:
                    self._wake_from_empty(woken)

        st.processes = [p for p in st.processes if p.pid != proc.pid]
        self._clear_deadlock_flags_if_runnable()
        self._sync_ready_queue()

    def _clear_deadlock_flags_if_runnable(self) -> None:
        st = self._state
        if any(not p.paused and p.blocked_on is None for p in st.processes):
            st.deadlock_detected = False
            if st.scenario == ScenarioMode.DEADLOCK_SWAP:
                st.alert_banner = None
            for p in st.processes:
                p.deadlocked = False

    def _extract_fifo_items(self) -> list[BufferItem]:
        """Return currently occupied buffer items in circular FIFO order."""
        st = self._state
        cap = st.buffer_capacity
        items: list[BufferItem] = []
        for offset in range(cap):
            item = st.buffer_slots[(st.out_ptr + offset) % cap]
            if item is not None:
                items.append(item)
        return items

    def _sync_unsynchronized_semaphores(self) -> None:
        """Keep semaphore displays disabled (value=0) in UNSYNCHRONIZED mode."""
        st = self._state
        st.empty_sem = CountingSemaphore(
            "empty",
            0,
            st.buffer_capacity,
            last_op="DISABLED (Unsynchronized mode)",
        )
        st.full_sem = CountingSemaphore(
            "full",
            0,
            st.buffer_capacity,
            last_op="DISABLED (Unsynchronized mode)",
        )
        st.mutex = BinaryMutex(
            "mutex",
            initial=0,
            last_op="DISABLED (Unsynchronized mode)",
        )

    def _sync_ready_queue(self) -> None:
        """Recompute the ordered Ready queue from current runnable threads."""
        st = self._state
        st.ready_queue = [
            p.pid
            for p in st.processes
            if not p.paused
            and not p.deadlocked
            and p.blocked_on is None
            and p.pid != st.active_pid
        ]

    def _create_item(self, proc: _ProcessRuntime) -> BufferItem:
        item_id = self._state.next_item_id
        self._state.next_item_id += 1
        return BufferItem(
            item_id=item_id,
            label=f"I{item_id:02d}",
            producer_id=proc.pid,
            created_step=self._state.step,
            color_index=(proc.number - 1) % 6,
        )

    def _find_runtime_process(self, pid: str) -> Optional[_ProcessRuntime]:
        normalized = pid.strip().upper()
        for proc in self._state.processes:
            if proc.pid.upper() == normalized:
                return proc
        return None

    def _insert_process_sorted(self, new_proc: _ProcessRuntime) -> None:
        self._state.processes.append(new_proc)
        self._state.processes.sort(
            key=lambda p: (0 if p.role == ProcessRole.PRODUCER else 1, p.number)
        )

    def _truncate_future_history(self) -> None:
        """Drop any future steps beyond `current_step` when mutating after a rewind."""
        if self._cursor < len(self._history) - 1:
            del self._history[self._cursor + 1 :]

    def _commit_current_mutation(self) -> SimSnapshot:
        """Update the current history slot after an in-place live configuration change."""
        snapshot = self._snapshot_from_state(self._state)
        self._history[self._cursor] = _HistoryEntry(
            state=self._state.clone(), snapshot=snapshot
        )
        return snapshot

    def _record_event(
        self,
        actor_id: str,
        kind: str,
        message: str,
        severity: AlertSeverity = AlertSeverity.INFO,
    ) -> None:
        self._state.events.append(
            SimEvent(
                step=self._state.step,
                actor_id=actor_id,
                kind=kind,
                message=message,
                severity=severity,
            )
        )
        if len(self._state.events) > MAX_STORED_EVENTS:
            del self._state.events[: len(self._state.events) - MAX_STORED_EVENTS]

    def _append_occupancy(self) -> None:
        occ = sum(1 for slot in self._state.buffer_slots if slot is not None)
        self._state.occupancy_history.append(occ)
        if len(self._state.occupancy_history) > MAX_OCCUPANCY_HISTORY:
            del self._state.occupancy_history[
                : len(self._state.occupancy_history) - MAX_OCCUPANCY_HISTORY
            ]

    def _classify_process_state(
        self, proc: _ProcessRuntime, active_pid: Optional[str]
    ) -> ProcessState:
        """Map runtime thread flags onto Running (Green) / Ready (Yellow) / Blocked (Red)."""
        if proc.paused or proc.deadlocked or proc.blocked_on is not None:
            return ProcessState.BLOCKED
        if active_pid is not None and proc.pid == active_pid:
            return ProcessState.RUNNING
        return ProcessState.READY

    def _snapshot_from_state(self, st: _EngineState) -> SimSnapshot:
        """Freeze `_EngineState` into an immutable `SimSnapshot`."""
        process_snaps = tuple(
            ProcessSnapshot(
                pid=p.pid,
                name=p.name,
                role=p.role,
                state=self._classify_process_state(p, st.active_pid),
                state_detail=p.state_detail,
                in_critical_section=p.in_critical_section,
                holding_mutex=p.holding_mutex,
                blocked_on=p.blocked_on,
                pc=p.pc,
                pc_label=get_pc_label(p.role, st.scenario, p.pc),
                speed=p.speed,
                progress=round(p.pc / 5.0, 2),
                items_processed=p.items_processed,
                wait_steps=p.wait_steps,
                current_item=p.current_item,
                paused=p.paused,
                deadlocked=p.deadlocked,
                conflict=p.conflict,
            )
            for p in st.processes
        )

        occupancy = sum(1 for s in st.buffer_slots if s is not None)
        cs_holders = tuple(p.pid for p in process_snaps if p.in_critical_section)
        avg_wait = (
            round(
                sum(p.wait_steps for p in process_snaps) / len(process_snaps), 2
            )
            if process_snaps
            else 0.0
        )

        metrics = MetricsSnapshot(
            total_produced=st.total_produced,
            total_consumed=st.total_consumed,
            buffer_occupancy=occupancy,
            buffer_capacity=st.buffer_capacity,
            race_conditions=st.race_conditions,
            overflows=st.overflows,
            underflows=st.underflows,
            deadlock_detected=st.deadlock_detected,
            active_cs_holders=cs_holders,
            avg_wait_steps=avg_wait,
            occupancy_history=tuple(st.occupancy_history),
        )

        if st.scenario == ScenarioMode.UNSYNCHRONIZED:
            semaphores = {
                "empty": SemaphoreSnapshot(
                    name="empty",
                    value=0,
                    max_value=st.buffer_capacity,
                    waiting_queue=(),
                    holder_id=None,
                    last_op="DISABLED (Unsynchronized mode)",
                    disabled=True,
                ),
                "mutex": SemaphoreSnapshot(
                    name="mutex",
                    value=0,
                    max_value=1,
                    waiting_queue=(),
                    holder_id=None,
                    last_op="DISABLED (Unsynchronized mode)",
                    disabled=True,
                ),
                "full": SemaphoreSnapshot(
                    name="full",
                    value=0,
                    max_value=st.buffer_capacity,
                    waiting_queue=(),
                    holder_id=None,
                    last_op="DISABLED (Unsynchronized mode)",
                    disabled=True,
                ),
            }
        else:
            semaphores = {
                "empty": st.empty_sem.snapshot(),
                "mutex": st.mutex.snapshot(),
                "full": st.full_sem.snapshot(),
            }

        ready_queue = tuple(
            p.pid for p in process_snaps if p.state == ProcessState.READY
        )

        return SimSnapshot(
            step=st.step,
            scenario=st.scenario,
            buffer_capacity=st.buffer_capacity,
            buffer_slots=tuple(st.buffer_slots),
            in_ptr=st.in_ptr,
            out_ptr=st.out_ptr,
            semaphores=semaphores,
            processes=process_snaps,
            recent_events=tuple(st.events[-MAX_RECENT_EVENTS_IN_SNAPSHOT:]),
            latest_transfer=st.latest_transfer,
            metrics=metrics,
            producer_speed=st.producer_speed,
            consumer_speed=st.consumer_speed,
            alert_banner=st.alert_banner,
            active_pid=st.active_pid,
            ready_queue=ready_queue,
        )
