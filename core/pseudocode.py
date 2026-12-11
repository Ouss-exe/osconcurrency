"""Textbook 6-step Producer & Consumer pseudocode for each simulation scenario.

The Live Code Trace inspector and process cards read their per-line code text
and explanations from this module so the visual program counter (`pc` 0..5)
always matches the exact synchronization step executed by `ConcurrencyEngine`.
"""

from __future__ import annotations

from core.models import ProcessRole, ScenarioMode

PseudocodeLine = tuple[int, str, str]

_SAFE_PRODUCER: tuple[PseudocodeLine, ...] = (
    (0, "item = produce_item()", "Generate a new data item outside the critical section."),
    (1, "wait(empty)", "Reserve an empty buffer slot; block (Red) if empty == 0."),
    (2, "wait(mutex)", "Acquire mutual-exclusion lock; block (Red) if another thread holds mutex."),
    (3, "buffer[in] = item; in = (in+1)%N", "CRITICAL SECTION: write item into circular buffer and advance `in`."),
    (4, "signal(mutex)", "Release mutex lock and wake the next waiting thread to Ready (Yellow)."),
    (5, "signal(full)", "Increment `full` count (or wake a waiting consumer to Ready) for the new item."),
)

_SAFE_CONSUMER: tuple[PseudocodeLine, ...] = (
    (0, "wait(full)", "Reserve a filled buffer slot; block (Red) if full == 0."),
    (1, "wait(mutex)", "Acquire mutual-exclusion lock; block (Red) if another thread holds mutex."),
    (2, "item = buffer[out]; out = (out+1)%N", "CRITICAL SECTION: read item from circular buffer and advance `out`."),
    (3, "signal(mutex)", "Release mutex lock and wake the next waiting thread to Ready (Yellow)."),
    (4, "signal(empty)", "Increment `empty` count (or wake a waiting producer to Ready) to free the slot."),
    (5, "consume_item(item)", "Process the retrieved item outside the critical section."),
)

_UNSYNCHRONIZED_PRODUCER: tuple[PseudocodeLine, ...] = (
    (0, "item = produce_item()", "Generate a new data item locally."),
    (1, "// wait(empty)  NO LOCK — UNSAFE!", "Skipped: does not check if buffer is full (overflow risk)."),
    (2, "slot = in   // NO wait(mutex)!", "UNSAFE: enters CS without mutex and caches `in` pointer (race risk!)."),
    (3, "buffer[slot] = item; in = (slot+1)%N", "UNPROTECTED WRITE: stale `slot` can overwrite unread items or lose updates!"),
    (4, "// signal(mutex) NO LOCK — UNSAFE!", "Skipped: no mutex lock was held."),
    (5, "// signal(full)  NO LOCK — UNSAFE!", "Skipped: consumers are not safely signaled."),
)

_UNSYNCHRONIZED_CONSUMER: tuple[PseudocodeLine, ...] = (
    (0, "// wait(full)   NO LOCK — UNSAFE!", "Skipped: does not check if buffer has an item (underflow risk)."),
    (1, "slot = out  // NO wait(mutex)!", "UNSAFE: enters CS without mutex and caches `out` pointer (race risk!)."),
    (2, "item = buffer[slot]; out = (slot+1)%N", "UNPROTECTED READ: stale `slot` can read an empty slot (underflow) or lose updates!"),
    (3, "// signal(mutex) NO LOCK — UNSAFE!", "Skipped: no mutex lock was held."),
    (4, "// signal(empty) NO LOCK — UNSAFE!", "Skipped: producers are not safely signaled."),
    (5, "consume_item(item)", "Process retrieved item (or handle empty/corrupted read)."),
)

_DEADLOCK_PRODUCER: tuple[PseudocodeLine, ...] = (
    (0, "item = produce_item()", "Generate a new data item outside the critical section."),
    (1, "wait(mutex)   // SWAPPED — BUG!", "BUG: acquires mutex BEFORE checking `empty`!"),
    (2, "wait(empty)   // DEADLOCK TRAP!", "Blocks (Red) on full buffer while STILL holding `mutex` -> circular wait!"),
    (3, "buffer[in] = item; in = (in+1)%N", "CRITICAL SECTION: write item into circular buffer and advance `in`."),
    (4, "signal(mutex)", "Release mutex lock (never reached once deadlocked)."),
    (5, "signal(full)", "Signal consumers that a new item is available."),
)

_DEADLOCK_CONSUMER: tuple[PseudocodeLine, ...] = (
    (0, "wait(full)", "Reserve a filled buffer slot; block (Red) if buffer is empty."),
    (1, "wait(mutex)", "Wait for mutex — blocks forever (Red) if a producer holds mutex while waiting on `empty`!"),
    (2, "item = buffer[out]; out = (out+1)%N", "CRITICAL SECTION: read item from circular buffer and advance `out`."),
    (3, "signal(mutex)", "Release mutex lock."),
    (4, "signal(empty)", "Free buffer slot — cannot execute while blocked on mutex, sealing the deadlock."),
    (5, "consume_item(item)", "Process the retrieved item outside the critical section."),
)


def get_pseudocode(
    role: ProcessRole, scenario: ScenarioMode
) -> list[PseudocodeLine]:
    """Return the 6-step `(index, code_text, explanation)` list for `role` and `scenario`."""
    if scenario == ScenarioMode.UNSYNCHRONIZED:
        lines = (
            _UNSYNCHRONIZED_PRODUCER
            if role == ProcessRole.PRODUCER
            else _UNSYNCHRONIZED_CONSUMER
        )
    elif scenario == ScenarioMode.DEADLOCK_SWAP:
        lines = (
            _DEADLOCK_PRODUCER
            if role == ProcessRole.PRODUCER
            else _DEADLOCK_CONSUMER
        )
    else:
        lines = (
            _SAFE_PRODUCER
            if role == ProcessRole.PRODUCER
            else _SAFE_CONSUMER
        )
    return list(lines)


def get_pc_label(role: ProcessRole, scenario: ScenarioMode, pc: int) -> str:
    """Return the short code text for the given program counter `pc`."""
    lines = get_pseudocode(role, scenario)
    clamped = max(0, min(pc, len(lines) - 1))
    return lines[clamped][1]
