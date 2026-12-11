"""Comprehensive automated tests for the core OS concurrency engine."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from core.engine import ConcurrencyEngine
from core.models import AlertSeverity, ProcessRole, ProcessState, ScenarioMode
from core.pseudocode import get_pseudocode
from core.semaphores import BinaryMutex, CountingSemaphore
from core.threaded_verifier import run_threaded_verification


def _assert_synchronized_invariants(snap) -> None:
    """Assert strict textbook Producer-Consumer & single-CPU scheduling invariants."""
    cap = snap.buffer_capacity
    assert len(snap.buffer_slots) == cap

    occupied = sum(1 for slot in snap.buffer_slots if slot is not None)
    assert occupied == snap.metrics.buffer_occupancy
    assert 0 <= occupied <= cap
    assert 0 <= snap.in_ptr < cap
    assert 0 <= snap.out_ptr < cap

    # Safety: zero race conditions, zero overflows, zero underflows
    assert snap.metrics.race_conditions == 0
    assert snap.metrics.overflows == 0
    assert snap.metrics.underflows == 0
    assert not snap.metrics.deadlock_detected

    # Conservation law
    assert snap.metrics.total_produced - snap.metrics.total_consumed == occupied

    # Mutual exclusion: at most ONE thread inside critical section
    cs_procs = [p for p in snap.processes if p.in_critical_section]
    assert len(cs_procs) <= 1, f"Multiple processes in CS at step {snap.step}: {[p.pid for p in cs_procs]}"
    assert len(snap.metrics.active_cs_holders) <= 1

    # Single-CPU invariant: at most ONE RUNNING thread matching active_pid
    running_procs = [p for p in snap.processes if p.state == ProcessState.RUNNING]
    if snap.active_pid is None:
        assert running_procs == [], f"Expected 0 RUNNING threads when active_pid is None at step {snap.step}"
    else:
        assert len(running_procs) == 1 and running_procs[0].pid == snap.active_pid, (
            f"Expected single RUNNING thread {snap.active_pid} at step {snap.step}, got {running_procs}"
        )

    expected_ready = tuple(p.pid for p in snap.processes if p.state == ProcessState.READY)
    assert snap.ready_queue == expected_ready

    # Semaphore bounds & conservation
    sem_empty = snap.semaphores["empty"]
    sem_full = snap.semaphores["full"]
    sem_mutex = snap.semaphores["mutex"]
    assert not sem_empty.disabled
    assert not sem_full.disabled
    assert not sem_mutex.disabled

    assert sem_mutex.value in (0, 1), f"Invalid mutex value {sem_mutex.value} at step {snap.step}"
    assert 0 <= sem_empty.value <= cap
    assert 0 <= sem_full.value <= cap
    items_in_transit = cap - (sem_empty.value + sem_full.value)
    assert 0 <= items_in_transit <= cap, (
        f"Semaphore invariant violated at step {snap.step}: "
        f"empty={sem_empty.value}, full={sem_full.value}, cap={cap}"
    )


class TestSemaphorePrimitives:
    def test_counting_semaphore_fifo_wakeup(self) -> None:
        sem = CountingSemaphore("empty", initial=1, max_value=3)
        assert sem.wait("P1") is True
        assert sem.snapshot().value == 0
        assert sem.wait("P2") is False
        assert sem.wait("P3") is False
        assert sem.snapshot().waiting_queue == ("P2", "P3")

        woken = sem.signal("C1")
        assert woken == "P2"
        assert sem.snapshot().waiting_queue == ("P3",)
        assert sem.snapshot().value == 0

        woken2 = sem.signal("C2")
        assert woken2 == "P3"
        assert sem.snapshot().waiting_queue == ()
        assert sem.snapshot().value == 0

        woken3 = sem.signal("C3")
        assert woken3 is None
        assert sem.snapshot().value == 1

    def test_counting_semaphore_signal_above_max_raises_overflow_error(self) -> None:
        sem = CountingSemaphore("empty", initial=3, max_value=3)
        with pytest.raises(OverflowError):
            sem.signal("C1")
        assert sem.snapshot().value == 3

    def test_binary_mutex_holder_and_remove_waiter(self) -> None:
        mutex = BinaryMutex("mutex")
        assert mutex.wait("P1") is True
        assert mutex.snapshot().value == 0
        assert mutex.snapshot().holder_id == "P1"

        assert mutex.wait("P2") is False
        assert mutex.wait("C1") is False
        mutex.remove_waiter("P2")
        assert mutex.snapshot().waiting_queue == ("C1",)

        woken = mutex.signal("P1")
        assert woken == "C1"
        assert mutex.snapshot().holder_id == "C1"

    def test_binary_mutex_non_holder_signal_raises_permission_error(self) -> None:
        mutex = BinaryMutex("mutex")
        assert mutex.wait("P1") is True
        with pytest.raises(PermissionError):
            mutex.signal("P2")
        assert mutex.snapshot().holder_id == "P1"
        assert mutex.snapshot().value == 0


class TestSynchronizedMode:
    def test_step_zero_and_single_running_thread_invariant(self) -> None:
        engine = ConcurrencyEngine(num_producers=3, num_consumers=3, buffer_capacity=6, seed=42)
        snap0 = engine.current_snapshot()
        assert snap0.step == 0
        assert snap0.active_pid is None
        assert all(p.state == ProcessState.READY for p in snap0.processes)
        assert snap0.ready_queue == tuple(p.pid for p in snap0.processes)

        for _ in range(120):
            snap = engine.step_forward()
            _assert_synchronized_invariants(snap)
            for proc in snap.processes:
                if proc.pid == snap.active_pid:
                    assert proc.state == ProcessState.RUNNING
                elif proc.paused or proc.deadlocked or proc.blocked_on is not None:
                    assert proc.state == ProcessState.BLOCKED
                else:
                    assert proc.state == ProcessState.READY

    @pytest.mark.parametrize(
        "num_p,num_c,cap,scenario,steps",
        [
            (3, 3, 6, ScenarioMode.SYNCHRONIZED, 320),
            (4, 2, 4, ScenarioMode.PRODUCER_HEAVY, 320),
            (2, 4, 4, ScenarioMode.CONSUMER_HEAVY, 320),
            (5, 5, 3, ScenarioMode.SYNCHRONIZED, 320),
        ],
    )
    def test_synchronized_300_plus_steps_invariants_and_all_three_colors(
        self, num_p: int, num_c: int, cap: int, scenario: ScenarioMode, steps: int
    ) -> None:
        engine = ConcurrencyEngine(
            num_producers=num_p,
            num_consumers=num_c,
            buffer_capacity=cap,
            scenario=scenario,
            seed=42,
        )
        seen_states: set[ProcessState] = set()
        seen_cs = False

        _assert_synchronized_invariants(engine.current_snapshot())
        for _ in range(steps):
            snap = engine.step_forward()
            _assert_synchronized_invariants(snap)
            for proc in snap.processes:
                seen_states.add(proc.state)
                if proc.in_critical_section:
                    seen_cs = True

        final = engine.current_snapshot()
        assert final.metrics.total_produced > 0
        assert final.metrics.total_consumed > 0
        assert final.metrics.total_produced - final.metrics.total_consumed == final.metrics.buffer_occupancy
        assert seen_cs, "Expected at least one thread to enter the critical section"
        assert ProcessState.RUNNING in seen_states, "Green (RUNNING) never occurred"
        assert ProcessState.READY in seen_states, "Yellow (READY) never occurred"
        assert ProcessState.BLOCKED in seen_states, "Red (BLOCKED) never occurred"

    def test_signal_wakeup_transitions_blocked_to_ready_without_cs_teleport(self) -> None:
        """Woken threads must enter READY (Yellow), never teleporting straight into CS."""
        observed_wake_kinds: set[str] = set()

        configs = [
            (4, 2, 2, ScenarioMode.PRODUCER_HEAVY),
            (2, 4, 2, ScenarioMode.CONSUMER_HEAVY),
            (4, 4, 3, ScenarioMode.SYNCHRONIZED),
        ]
        for num_p, num_c, cap, scenario in configs:
            engine = ConcurrencyEngine(
                num_producers=num_p,
                num_consumers=num_c,
                buffer_capacity=cap,
                scenario=scenario,
                seed=42,
            )
            prev = engine.current_snapshot()
            for _ in range(250):
                snap = engine.step_forward()
                _assert_synchronized_invariants(snap)

                for sem_name, ev_kind in (
                    ("mutex", "signal_mutex"),
                    ("empty", "signal_empty"),
                    ("full", "signal_full"),
                ):
                    prev_q = prev.semaphores[sem_name].waiting_queue
                    cur_q = snap.semaphores[sem_name].waiting_queue
                    if prev_q and len(cur_q) < len(prev_q):
                        woken_pid = prev_q[0]
                        woken_proc = next(p for p in snap.processes if p.pid == woken_pid)
                        assert woken_proc.state == ProcessState.READY, (
                            f"{ev_kind} at step {snap.step} should move {woken_pid} from BLOCKED to READY, "
                            f"got {woken_proc.state}"
                        )
                        assert woken_proc.blocked_on is None
                        assert woken_proc.in_critical_section is False, (
                            f"{woken_pid} teleported into in_critical_section=True on signaling tick {snap.step}"
                        )
                        assert woken_pid in snap.ready_queue
                        assert snap.active_pid != woken_pid
                        observed_wake_kinds.add(ev_kind)

                prev = snap

        assert observed_wake_kinds == {"signal_mutex", "signal_empty", "signal_full"}, (
            f"Did not observe all 3 semaphore wakeup kinds, got {observed_wake_kinds}"
        )


class TestTimelineRewindAndDeterminism:
    def test_step_forward_rewind_seek_determinism(self) -> None:
        engine = ConcurrencyEngine(
            num_producers=3,
            num_consumers=3,
            buffer_capacity=6,
            scenario=ScenarioMode.SYNCHRONIZED,
            seed=123,
        )
        recorded = [engine.current_snapshot()]
        assert not engine.can_step_back()

        for _ in range(40):
            recorded.append(engine.step_forward())

        assert engine.current_step == 40
        assert engine.total_steps == 40
        assert engine.can_step_back()

        # Rewind to step 10 via step_backward
        snap_10 = engine.step_backward(30)
        assert engine.current_step == 10
        assert engine.total_steps == 40
        assert snap_10 == recorded[10]

        # Seek forward to step 25
        snap_25 = engine.seek(25)
        assert engine.current_step == 25
        assert snap_25 == recorded[25]
        assert engine.can_step_forward()

        # Step forward back to 40 — must replay identical snapshots
        for expected_step in range(26, 41):
            replayed = engine.step_forward()
            assert replayed == recorded[expected_step], f"Mismatch on replay at step {expected_step}"

        # Direct lookup via get_snapshot
        assert engine.get_snapshot(0) == recorded[0]
        assert engine.get_snapshot(17) == recorded[17]

    def test_mutation_after_rewind_cleanly_forks_timeline(self) -> None:
        engine = ConcurrencyEngine(num_producers=3, num_consumers=3, buffer_capacity=6, seed=7)
        for _ in range(30):
            engine.step_forward()
        assert engine.total_steps == 30

        engine.seek(10)
        assert engine.current_step == 10
        assert engine.total_steps == 30

        # Mutate speed at step 10 -> future history beyond step 10 must be truncated
        mutated = engine.set_producer_speed(2.5)
        assert engine.current_step == 10
        assert engine.total_steps == 10
        assert mutated.producer_speed == pytest.approx(2.5)

        # Stepping forward builds a clean new branch
        for _ in range(8):
            snap = engine.step_forward()
            _assert_synchronized_invariants(snap)
        assert engine.current_step == 18
        assert engine.total_steps == 18

    def test_noop_speed_change_after_rewind_preserves_future_history(self) -> None:
        engine = ConcurrencyEngine(num_producers=3, num_consumers=3, buffer_capacity=6, seed=9)
        recorded = [engine.current_snapshot()]
        for _ in range(20):
            recorded.append(engine.step_forward())

        snap_8 = engine.seek(8)
        assert engine.current_step == 8
        assert engine.total_steps == 20

        # Calling setters with already-active values must be true no-ops
        engine.set_producer_speed(snap_8.producer_speed)
        engine.set_consumer_speed(snap_8.consumer_speed)
        engine.set_process_paused("P1", False)
        engine.set_buffer_capacity(snap_8.buffer_capacity)

        assert engine.current_step == 8
        assert engine.total_steps == 20
        for expected_step in range(9, 21):
            assert engine.step_forward() == recorded[expected_step]


class TestUnsynchronizedMode:
    def test_unsynchronized_disables_semaphores_no_blocked_and_triggers_real_hazards(self) -> None:
        engine = ConcurrencyEngine(
            num_producers=4,
            num_consumers=4,
            buffer_capacity=3,
            scenario=ScenarioMode.UNSYNCHRONIZED,
            seed=42,
        )
        snap0 = engine.current_snapshot()
        assert all(sem.disabled for sem in snap0.semaphores.values())
        assert all(sem.value == 0 for sem in snap0.semaphores.values())

        saw_alert = False
        saw_conflict = False
        for _ in range(180):
            snap = engine.step_forward()
            assert all(sem.disabled for sem in snap.semaphores.values())
            assert all(sem.value == 0 for sem in snap.semaphores.values())
            assert not any(p.state == ProcessState.BLOCKED for p in snap.processes), (
                "Unsynchronized threads must not be classified as BLOCKED"
            )
            if snap.alert_banner:
                saw_alert = True
            if any(p.conflict and p.state in (ProcessState.RUNNING, ProcessState.READY) for p in snap.processes):
                saw_conflict = True

        final = engine.current_snapshot()
        total_hazards = (
            final.metrics.race_conditions
            + final.metrics.overflows
            + final.metrics.underflows
        )
        assert total_hazards > 0, "Expected unsynchronized mode to trigger race/overflow/underflow"
        assert final.metrics.race_conditions > 0, "Expected unprotected critical-section races"
        assert (final.metrics.overflows + final.metrics.underflows) > 0, (
            "Expected pointer lost-update / overflow / underflow hazards"
        )
        assert saw_alert, "Expected alert_banner in unsynchronized mode"
        assert saw_conflict, "Expected conflicting process flagged with conflict=True (RUNNING/READY)"


class TestDeadlockSwapMode:
    def test_deadlock_reliably_triggers_within_100_steps(self) -> None:
        engine = ConcurrencyEngine(scenario=ScenarioMode.DEADLOCK_SWAP, seed=42)
        deadlock_step = None
        for _ in range(100):
            snap = engine.step_forward()
            if snap.metrics.deadlock_detected:
                deadlock_step = snap.step
                break

        assert deadlock_step is not None, "DEADLOCK_SWAP did not deadlock within 100 steps"
        snap = engine.current_snapshot()
        assert snap.metrics.deadlock_detected is True
        assert snap.alert_banner is not None and "deadlock" in snap.alert_banner.lower()

        deadlocked_procs = [p for p in snap.processes if p.deadlocked]
        assert len(deadlocked_procs) >= 2
        for proc in deadlocked_procs:
            assert proc.state == ProcessState.BLOCKED

    def test_paused_producers_do_not_trigger_false_circular_wait_deadlock(self) -> None:
        engine = ConcurrencyEngine(scenario=ScenarioMode.DEADLOCK_SWAP, seed=42)
        for pid in ("P1", "P2", "P3"):
            engine.set_process_paused(pid, True)

        for _ in range(40):
            snap = engine.step_forward()
            assert snap.metrics.deadlock_detected is False
            assert not any(p.deadlocked for p in snap.processes)

        # Consumers are all blocked on full=0, mutex is unheld -> NOT a circular-wait deadlock
        final = engine.current_snapshot()
        assert final.semaphores["mutex"].holder_id is None
        assert final.metrics.deadlock_detected is False
        assert final.active_pid is None


class TestEngineControlsAndTelemetry:
    def test_dynamic_controls_and_clamping(self) -> None:
        engine = ConcurrencyEngine(num_producers=2, num_consumers=2, buffer_capacity=4)

        for _ in range(10):
            engine.add_producer()
        assert sum(1 for p in engine.current_snapshot().processes if p.role == ProcessRole.PRODUCER) == 6

        for _ in range(10):
            engine.remove_producer()
        assert sum(1 for p in engine.current_snapshot().processes if p.role == ProcessRole.PRODUCER) == 1

        for _ in range(10):
            engine.add_consumer()
        assert sum(1 for p in engine.current_snapshot().processes if p.role == ProcessRole.CONSUMER) == 6

        for _ in range(10):
            engine.remove_consumer()
        assert sum(1 for p in engine.current_snapshot().processes if p.role == ProcessRole.CONSUMER) == 1

        engine.set_buffer_capacity(99)
        assert engine.current_snapshot().buffer_capacity == 12
        engine.set_buffer_capacity(1)
        assert engine.current_snapshot().buffer_capacity == 2

        engine.set_process_paused("P1", True)
        p1 = engine.get_process("P1")
        assert p1 is not None and p1.paused is True and p1.state == ProcessState.BLOCKED

        telemetry = engine.build_telemetry_summary()
        assert isinstance(telemetry, dict)
        assert "step" in telemetry and "active_pid" in telemetry and "ready_queue" in telemetry

        for mode in ScenarioMode:
            p_code = get_pseudocode(ProcessRole.PRODUCER, mode)
            c_code = get_pseudocode(ProcessRole.CONSUMER, mode)
            assert len(p_code) >= 4
            assert len(c_code) >= 4

    def test_set_buffer_capacity_refuses_unsafe_shrink_and_preserves_conservation(self) -> None:
        engine = ConcurrencyEngine(
            num_producers=4,
            num_consumers=1,
            buffer_capacity=6,
            scenario=ScenarioMode.PRODUCER_HEAVY,
            seed=42,
        )
        # Advance until buffer holds >= 4 items (so shrinking to 2 would drop items/reservations)
        for _ in range(150):
            snap = engine.step_forward()
            _assert_synchronized_invariants(snap)
            if snap.metrics.buffer_occupancy >= 4:
                break

        before = engine.current_snapshot()
        assert before.metrics.buffer_occupancy >= 4

        refused = engine.set_buffer_capacity(2)
        assert refused.buffer_capacity == 6
        assert refused.metrics.buffer_occupancy == before.metrics.buffer_occupancy
        assert refused.metrics.total_produced - refused.metrics.total_consumed == refused.metrics.buffer_occupancy
        assert any(
            ev.severity == AlertSeverity.WARNING and "cannot shrink" in ev.message.lower()
            for ev in refused.recent_events
        )

        # Expanding capacity works and wakes blocked producers cleanly into READY
        grown = engine.set_buffer_capacity(10)
        assert grown.buffer_capacity == 10
        assert grown.metrics.total_produced - grown.metrics.total_consumed == grown.metrics.buffer_occupancy
        for _ in range(40):
            _assert_synchronized_invariants(engine.step_forward())

        # Drain in consumer-heavy speeds so we can test a valid shrink
        engine.set_producer_speed(0.3)
        engine.set_consumer_speed(3.0)
        for _ in range(120):
            snap = engine.step_forward()
            _assert_synchronized_invariants(snap)
            if snap.semaphores["empty"].value >= 6 and snap.metrics.buffer_occupancy <= 4:
                break
        pre_shrink = engine.current_snapshot()
        if pre_shrink.semaphores["empty"].value >= 6 and pre_shrink.metrics.buffer_occupancy <= 4:
            shrunk = engine.set_buffer_capacity(4)
            assert shrunk.buffer_capacity == 4
            assert shrunk.metrics.total_produced - shrunk.metrics.total_consumed == shrunk.metrics.buffer_occupancy
            _assert_synchronized_invariants(shrunk)


class TestThreadedVerifier:
    def test_real_python_threading_semaphore_verifier(self) -> None:
        result = run_threaded_verification(
            num_producers=3,
            num_consumers=3,
            buffer_capacity=6,
            items_per_producer=40,
        )
        assert result is not None
        expected_items = 3 * 40
        produced = getattr(result, "total_produced", getattr(result, "produced", None))
        consumed = getattr(result, "total_consumed", getattr(result, "consumed", None))
        assert produced == expected_items
        assert consumed == expected_items

        passed = getattr(result, "passed", getattr(result, "ok", True))
        assert passed is True

        for err_attr in ("race_conditions", "overflows", "underflows", "errors"):
            if hasattr(result, err_attr):
                val = getattr(result, err_attr)
                if isinstance(val, int):
                    assert val == 0, f"Expected {err_attr} == 0, got {val}"
                elif isinstance(val, (list, tuple)):
                    assert len(val) == 0, f"Expected no {err_attr}, got {val}"
