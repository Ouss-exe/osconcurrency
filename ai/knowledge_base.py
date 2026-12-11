"""Local OS concurrency knowledge base and pure-Python BM25 semantic retriever.

This module requires zero external libraries or API keys. It provides:
1. Textbook-accurate university OS concurrency entries (Producer-Consumer,
   Bounded Buffer, Semaphores, Mutexes, Critical Sections, Race Conditions,
   Deadlocks, Wait-Order Inversion, Starvation, Spinlocks, Monitors, Hardware
   Atomics, and more).
2. Complete self-awareness entries describing this application's architecture,
   Green (Running) / Yellow (Ready) / Red (Blocked) thread state key,
   deterministic Rewind timeline, 5 scenarios, real Python
   threading.Semaphore verifier, interactive canvas controls, and 100% local
   hybrid AI architecture (Trained Naive Bayes + live diagnostics + optional Ollama).
3. A fast pure-Python BM25 retriever with synonym normalization and light
   stemming so student questions match the exact right explanations offline.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass
from typing import Iterable, Optional


@dataclass(frozen=True)
class KnowledgeEntry:
    """One structured knowledge entry in the local OS & app knowledge base."""

    id: str
    title: str
    category: str  # "os_concept" or "project_guide"
    keywords: tuple[str, ...]
    summary: str
    explanation: str
    related_commands: tuple[str, ...] = ()


# ---------------------------------------------------------------------------
# Textbook OS Concurrency Knowledge Base (26 entries) + Project Guide (11)
# ---------------------------------------------------------------------------

KNOWLEDGE_ENTRIES: tuple[KnowledgeEntry, ...] = (
    # ==================== A. OS CONCURRENCY CONCEPTS ====================
    KnowledgeEntry(
        id="producer_consumer_problem",
        title="The Producer-Consumer (Bounded-Buffer) Problem",
        category="os_concept",
        keywords=(
            "producer consumer",
            "producer-consumer",
            "bounded buffer problem",
            "classic synchronization problem",
            "producers",
            "consumers",
            "shared buffer",
        ),
        summary=(
            "The Producer-Consumer problem models concurrent threads sharing a "
            "fixed-size buffer: producers insert items and consumers remove them "
            "without corrupting shared state, overflowing, or underflowing."
        ),
        explanation=(
            "In Operating Systems (Silberschatz, Tanenbaum, Arpaci-Dusseau), the "
            "Producer-Consumer problem is the canonical synchronization benchmark:\n"
            "- **Producers** generate data items and place them into a finite shared "
            "buffer of capacity `N`.\n"
            "- **Consumers** remove items from that shared buffer and process them.\n\n"
            "Three coordination rules must hold simultaneously:\n"
            "1. **Mutual Exclusion (`mutex = 1`)**: Only one thread at a time may modify "
            "`buffer`, `in`, or `out`.\n"
            "2. **No Overflow (`empty = N`)**: Producers must block when all `N` slots "
            "are full (`empty == 0`).\n"
            "3. **No Underflow (`full = 0`)**: Consumers must block when no items are "
            "available (`full == 0`).\n\n"
            "Real-world examples include Unix pipes (`cmd1 | cmd2`), network packet ring "
            "buffers, audio/video streaming decoders, and print spooler queues."
        ),
        related_commands=(
            "Explain semaphores",
            "Slow down producers and speed up consumers",
            "Show deadlock demo",
        ),
    ),
    KnowledgeEntry(
        id="bounded_buffer",
        title="Bounded Buffer & Circular Queue (in / out Pointers)",
        category="os_concept",
        keywords=(
            "bounded buffer",
            "circular buffer",
            "ring buffer",
            "in pointer",
            "out pointer",
            "modulo",
            "in_ptr",
            "out_ptr",
            "slots",
            "capacity",
        ),
        summary=(
            "A bounded buffer is a fixed-capacity array managed as a circular FIFO "
            "queue using wrap-around write (`in`) and read (`out`) indices."
        ),
        explanation=(
            "A bounded buffer allocates `N` slots (`buffer[0 .. N-1]`) and tracks two "
            "integer indices:\n"
            "- **`in` (write pointer)**: Index of the next free slot where a producer "
            "writes an item, advancing via `in = (in + 1) % N`.\n"
            "- **`out` (read pointer)**: Index of the oldest occupied slot where a "
            "consumer reads an item, advancing via `out = (out + 1) % N`.\n\n"
            "Because the modulo operator wraps index `N-1` back to `0`, both enqueue "
            "and dequeue run in **O(1)** time with zero memory reallocation. Without "
            "counting semaphores (`empty` and `full`), distinguishing a completely empty "
            "buffer (`in == out`) from a completely full buffer (`in == out`) requires "
            "sacrificing one slot or maintaining a synchronized item count."
        ),
        related_commands=(
            "Zoom in on the buffer",
            "Set buffer size to 8",
            "What is happening right now?",
        ),
    ),
    KnowledgeEntry(
        id="semaphores_overview",
        title="Semaphores: Dijkstra's P / V (wait / signal)",
        category="os_concept",
        keywords=(
            "semaphore",
            "semaphores",
            "dijkstra",
            "p operation",
            "v operation",
            "proberen",
            "verhogen",
            "wait",
            "signal",
            "down",
            "up",
            "acquire",
            "release",
        ),
        summary=(
            "A semaphore is an integer synchronization primitive with an associated "
            "wait queue, manipulated only through two atomic operations: wait (P) and "
            "signal (V)."
        ),
        explanation=(
            "Invented by Edsger W. Dijkstra (1965), a semaphore `S` combines an integer "
            "counter with a blocking queue of waiting threads. Only two atomic operations "
            "are allowed after initialization:\n"
            "- **`wait(S)`** (Dutch *proberen*, `P(S)`, `down()`, `acquire()`): If "
            "`S > 0`, atomically decrement `S` and continue. If `S == 0`, place the "
            "calling thread into `S`'s FIFO waiting queue and mark it **Red (`BLOCKED`)**.\n"
            "- **`signal(S)`** (Dutch *verhogen*, `V(S)`, `up()`, `release()`): If any "
            "thread is waiting in `S`'s queue, wake the oldest FIFO thread from "
            "**Blocked -> Ready (Yellow)** and hand off the permit; otherwise atomically increment `S`.\n\n"
            "Crucially, both `wait()` and `signal()` execute **atomically** (no thread "
            "interleaving can split the check and the decrement)."
        ),
        related_commands=(
            "Focus on semaphores",
            "Mutex vs semaphore",
            "What are the semaphore values?",
        ),
    ),
    KnowledgeEntry(
        id="counting_vs_binary_semaphores",
        title="Counting Semaphores vs Binary Semaphores",
        category="os_concept",
        keywords=(
            "counting semaphore",
            "binary semaphore",
            "empty semaphore",
            "full semaphore",
            "resource pool",
            "0 and 1",
        ),
        summary=(
            "Counting semaphores track an integer count of available resources (0..N), "
            "while binary semaphores restrict values to 0 or 1 for mutual exclusion."
        ),
        explanation=(
            "Producer-Consumer uses both flavors together:\n"
            "1. **Counting Semaphores (`empty` and `full`)**:\n"
            "   - `empty` starts at `N` (buffer capacity) and counts **free slots**.\n"
            "   - `full` starts at `0` and counts **filled slots** ready to consume.\n"
            "   - Their values range across `0 .. N`.\n"
            "2. **Binary Semaphore / Mutex (`mutex`)**:\n"
            "   - Starts at `1` (unlocked) and toggles strictly between `1` (free) "
            "and `0` (locked).\n"
            "   - Guarantees that at most one producer or consumer enters the Critical "
            "Section at any instant.\n\n"
            "In our UI, only one thread is **Green (`RUNNING`)** on the CPU at a time, "
            "runnable queued threads are **Yellow (`READY`)**, and any thread blocked "
            "waiting on `empty`, `full`, or `mutex` appears **Red (`BLOCKED`)** with its "
            "exact semaphore name shown."
        ),
        related_commands=(
            "Focus on empty",
            "Focus on full",
            "Mutex vs semaphore",
        ),
    ),
    KnowledgeEntry(
        id="mutex_vs_semaphore",
        title="Mutex vs Semaphore: Ownership vs Signaling",
        category="os_concept",
        keywords=(
            "mutex vs semaphore",
            "difference between mutex and semaphore",
            "mutex",
            "ownership",
            "signaling",
            "binary lock",
            "priority inheritance",
        ),
        summary=(
            "A mutex is a locking primitive with strict thread ownership for mutual "
            "exclusion, whereas a semaphore is a general signaling/counting mechanism "
            "without ownership."
        ),
        explanation=(
            "Although a binary semaphore and a mutex both have two states (0 and 1), "
            "they differ in intent and kernel semantics:\n"
            "- **Ownership**: A **mutex** is owned by the thread that locks it; only the "
            "same thread should unlock it (`wait(mutex)` ... `signal(mutex)`). A "
            "**semaphore** has no owner — a Producer calls `signal(full)` to wake a "
            "completely different Consumer thread that called `wait(full)`.\n"
            "- **Purpose**: Mutexes enforce **mutual exclusion** around a critical "
            "section. Semaphores perform **event signaling** and **resource counting**.\n"
            "- **Priority Inheritance**: Because a mutex records its owner, an OS kernel "
            "can temporarily boost the owner's priority to prevent priority inversion; "
            "a pure semaphore cannot tell which thread will call `signal()` next."
        ),
        related_commands=(
            "Focus on mutex",
            "Explain critical section",
            "Explain priority inversion",
        ),
    ),
    KnowledgeEntry(
        id="critical_section",
        title="Critical Section & The 3 Synchronization Requirements",
        category="os_concept",
        keywords=(
            "critical section",
            "mutual exclusion",
            "progress",
            "bounded waiting",
            "entry section",
            "exit section",
            "cs",
        ),
        summary=(
            "A critical section is code accessing shared mutable data; a correct "
            "solution must satisfy Mutual Exclusion, Progress, and Bounded Waiting."
        ),
        explanation=(
            "In Producer-Consumer, the **Critical Section (CS)** is the exact moment a "
            "thread modifies the shared ring buffer:\n"
            "- Producer CS: `buffer[in] = item; in = (in + 1) % N`\n"
            "- Consumer CS: `item = buffer[out]; out = (out + 1) % N`\n\n"
            "Any valid critical-section protocol must satisfy three textbook properties:\n"
            "1. **Mutual Exclusion**: At most one thread can execute inside the CS at "
            "any time.\n"
            "2. **Progress**: If no thread is in the CS and some threads want to enter, "
            "selection of the next thread cannot be postponed indefinitely.\n"
            "3. **Bounded Waiting**: There must be a finite bound on how many times "
            "other threads may enter the CS after a thread requests entry (preventing "
            "starvation — satisfied here via FIFO queues)."
        ),
        related_commands=(
            "Focus on critical section",
            "Show code trace",
            "Show race condition demo",
        ),
    ),
    KnowledgeEntry(
        id="race_condition",
        title="Race Conditions & Lost Updates",
        category="os_concept",
        keywords=(
            "race condition",
            "race conditions",
            "data race",
            "lost update",
            "interleaving",
            "unsynchronized",
            "corrupted",
            "conflict",
        ),
        summary=(
            "A race condition occurs when the program's correctness depends on the "
            "uncontrolled timing/interleaving of concurrent threads accessing shared data."
        ),
        explanation=(
            "When two threads read and write shared variables (`buffer`, `in`, `out`) "
            "without mutual exclusion, the CPU scheduler can preempt one thread mid-update:\n"
            "1. `P1` reads `in = 2` and writes `item A` to `buffer[2]`.\n"
            "2. Before `P1` increments `in`, `P2` also reads `in = 2` and overwrites "
            "`buffer[2]` with `item B` -> **Lost Update**!\n"
            "3. Or a Producer and Consumer enter the Critical Section simultaneously, "
            "corrupting the buffer state.\n\n"
            "Because race conditions depend on microsecond scheduling timing, they are "
            "notoriously hard to reproduce in production. Switch to **Unsynchronized "
            "Mode** in this app to watch race conflicts trigger deterministically in Red!"
        ),
        related_commands=(
            "Show race condition demo",
            "Fix synchronization",
            "Is there a race condition right now?",
        ),
    ),
    KnowledgeEntry(
        id="buffer_overflow",
        title="Buffer Overflow in Bounded-Buffer Concurrency",
        category="os_concept",
        keywords=(
            "buffer overflow",
            "overflow",
            "full buffer",
            "overwrite",
            "empty zero",
            "fast producers",
        ),
        summary=(
            "Concurrency buffer overflow occurs when a producer writes into a full "
            "buffer, overwriting unconsumed data; wait(empty) prevents it."
        ),
        explanation=(
            "When producers generate items faster than consumers can drain them, the "
            "buffer fills until `occupancy == capacity` and `empty == 0`.\n"
            "- **Without `wait(empty)`** (Unsynchronized mode): A producer blindly writes "
            "to `buffer[in]` even though that slot still holds an unconsumed item, "
            "silently destroying data (**Buffer Overflow**).\n"
            "- **With `wait(empty)`** (Synchronized / Fast Producers mode): When "
            "`empty == 0`, producers block in `empty`'s FIFO queue (turning **Red** as "
            "`BLOCKED` on `empty`). As soon as a consumer removes an item and calls "
            "`signal(empty)`, one waiting producer moves from **Blocked -> Ready (Yellow)**."
        ),
        related_commands=(
            "Show overflow protection demo",
            "Show race condition demo",
            "Why is the buffer full?",
        ),
    ),
    KnowledgeEntry(
        id="buffer_underflow",
        title="Buffer Underflow in Bounded-Buffer Concurrency",
        category="os_concept",
        keywords=(
            "buffer underflow",
            "underflow",
            "empty buffer",
            "read empty",
            "full zero",
            "fast consumers",
        ),
        summary=(
            "Buffer underflow occurs when a consumer attempts to read from an empty "
            "buffer; wait(full) prevents it by putting consumers to sleep until items arrive."
        ),
        explanation=(
            "When consumers run faster than producers, all buffer slots empty out so "
            "`occupancy == 0` and `full == 0`.\n"
            "- **Without `wait(full)`** (Unsynchronized mode): A consumer reads from an "
            "empty (`None`) or stale slot (**Buffer Underflow**), producing invalid data.\n"
            "- **With `wait(full)`** (Synchronized / Fast Consumers mode): When "
            "`full == 0`, consumers block in `full`'s FIFO queue (turning **Red** as "
            "`BLOCKED` on `full`). When a producer inserts an item and calls `signal(full)`, "
            "the longest-waiting consumer moves from **Blocked -> Ready (Yellow)**."
        ),
        related_commands=(
            "Show underflow protection demo",
            "Slow down producers and speed up consumers",
            "Why is the buffer empty?",
        ),
    ),
    KnowledgeEntry(
        id="deadlock_overview",
        title="Deadlock & The Four Coffman Conditions",
        category="os_concept",
        keywords=(
            "deadlock",
            "deadlocks",
            "coffman",
            "coffman conditions",
            "circular wait",
            "hold and wait",
            "no preemption",
            "frozen",
        ),
        summary=(
            "Deadlock is a permanent standstill where a set of threads are each blocked "
            "waiting for a resource held by another thread in the same set."
        ),
        explanation=(
            "A deadlock occurs if and only if all **four Coffman conditions** hold "
            "simultaneously:\n"
            "1. **Mutual Exclusion**: At least one resource (`mutex`) cannot be shared.\n"
            "2. **Hold and Wait**: A thread holds at least one resource (`mutex`) while "
            "waiting to acquire another (`empty`).\n"
            "3. **No Preemption**: Resources cannot be forcibly taken away from the "
            "thread holding them; only the holder can release them.\n"
            "4. **Circular Wait**: A closed cycle exists where `P1` holds `mutex` and "
            "waits for a Consumer to call `signal(empty)`, while every Consumer waits "
            "for `P1` to call `signal(mutex)`.\n\n"
            "Breaking **any single condition** prevents deadlock completely."
        ),
        related_commands=(
            "Show deadlock demo",
            "Explain wait order inversion",
            "Is there a deadlock right now?",
        ),
    ),
    KnowledgeEntry(
        id="wait_order_inversion",
        title="Wait-Order Inversion Bug: wait(mutex) Before wait(empty)",
        category="os_concept",
        keywords=(
            "wait order",
            "wait order inversion",
            "swapped wait",
            "wait(mutex) before wait(empty)",
            "swap wait",
            "deadlock_swap",
            "lock ordering",
            "why does swapping cause deadlock",
        ),
        summary=(
            "Calling wait(mutex) before wait(empty) causes a classic Producer-Consumer "
            "deadlock as soon as the buffer fills up."
        ),
        explanation=(
            "Compare the **Safe Order** vs the **Broken Swapped Order** in a Producer:\n"
            "- **Safe**: `wait(empty)` -> `wait(mutex)` -> write buffer -> `signal(mutex)` -> `signal(full)`\n"
            "- **Broken**: `wait(mutex)` -> `wait(empty)` -> write buffer -> ...\n\n"
            "**Why the broken order deadlocks:**\n"
            "1. Fast producers fill the buffer completely, so `empty == 0`.\n"
            "2. A producer `P1` enters and acquires `wait(mutex)` (`mutex` becomes `0`, "
            "owned by `P1`).\n"
            "3. Next, `P1` calls `wait(empty)` — since `empty == 0`, `P1` goes to sleep "
            "**while still holding `mutex`** (Hold and Wait!).\n"
            "4. Now a Consumer wants to free a slot and call `signal(empty)`, so it calls "
            "`wait(full)` (succeeds) and then `wait(mutex)` — **BLOCKED** because `P1` "
            "holds `mutex`!\n"
            "5. `P1` waits forever for a Consumer to signal `empty`, and every Consumer "
            "waits forever for `P1` to release `mutex`. Total Circular Wait!\n\n"
            "Rule of thumb: **Always acquire counting/condition semaphores (`empty`, "
            "`full`) BEFORE acquiring `mutex`**, keeping critical sections short and "
            "never blocking on another resource while holding a mutex."
        ),
        related_commands=(
            "Show deadlock demo",
            "Show code trace",
            "Fix synchronization",
        ),
    ),
    KnowledgeEntry(
        id="signal_order",
        title="Does signal(mutex) / signal(full) Order Matter?",
        category="os_concept",
        keywords=(
            "signal order",
            "signal(mutex) before signal(full)",
            "signal(full) before signal(mutex)",
            "unlock order",
            "convoy effect",
        ),
        summary=(
            "Swapping signal(mutex) and signal(full) does NOT cause deadlock, but "
            "releasing mutex first reduces contention and unnecessary context switches."
        ),
        explanation=(
            "Unlike `wait()` calls, swapping the two `signal()` calls at the end of a "
            "Producer (`signal(full)` before `signal(mutex)`) is **deadlock-free** "
            "because `signal()` never blocks.\n\n"
            "However, releasing **`signal(mutex)` FIRST** and **`signal(full)` SECOND** "
            "is preferred for performance:\n"
            "- If you call `signal(full)` while still holding `mutex`, a waiting Consumer "
            "may wake up immediately, attempt `wait(mutex)`, and immediately block again "
            "because the Producer hasn't released `mutex` yet (an extra context switch / "
            "hurry-up-and-wait effect).\n"
            "- Releasing `mutex` first ensures that when the Consumer wakes from `full`, "
            "`mutex` is already free to acquire!"
        ),
        related_commands=(
            "Show code trace",
            "Explain wait order inversion",
        ),
    ),
    KnowledgeEntry(
        id="starvation_and_livelock",
        title="Starvation (Indefinite Postponement) & Livelock",
        category="os_concept",
        keywords=(
            "starvation",
            "livelock",
            "indefinite postponement",
            "unfair scheduling",
            "fairness",
        ),
        summary=(
            "Starvation happens when a ready thread is perpetually denied a resource; "
            "livelock happens when threads keep changing state in response to each other "
            "without making forward progress."
        ),
        explanation=(
            "- **Starvation**: A thread waits indefinitely for `mutex`, `empty`, or `full` "
            "while other threads repeatedly overtake it (violating **Bounded Waiting**). "
            "This happens if a semaphore wakes threads in LIFO order or lets newly "
            "arriving threads barge ahead of queued waiters.\n"
            "- **Livelock**: Unlike deadlock (where threads are asleep/blocked), livelocked "
            "threads stay actively running (e.g., repeatedly acquiring lock A, failing "
            "`try_lock(B)`, releasing A, and retrying in lockstep) without completing work.\n"
            "- **Prevention**: Use **FIFO wait queues** (as our simulator does), randomized "
            "backoff, or aging priorities."
        ),
        related_commands=(
            "Explain FIFO queue fairness",
            "Explain deadlock",
            "Show event log",
        ),
    ),
    KnowledgeEntry(
        id="busy_waiting_vs_blocking",
        title="Busy Waiting (Spinlocks) vs Sleep/Wakeup Blocking Queues",
        category="os_concept",
        keywords=(
            "busy waiting",
            "spinlock",
            "spinlocks",
            "sleep wakeup",
            "blocking queue",
            "cpu cycles",
            "context switch",
        ),
        summary=(
            "Spinlocks burn CPU cycles in a tight loop waiting for a lock, while "
            "blocking semaphores sleep in a wait queue to free the CPU for other work."
        ),
        explanation=(
            "When a thread cannot acquire a semaphore or lock, an OS has two strategies:\n"
            "1. **Busy Waiting (Spinlock)**: The thread loops (`while (S <= 0);`) "
            "consuming 100% of a CPU core until the condition changes.\n"
            "   - *Pros*: Zero context-switch overhead; great on multicore CPUs when the "
            "lock is held for just a few nanoseconds.\n"
            "   - *Cons*: Terrible on single-core CPUs and wasteful for long waits (like "
            "waiting on `empty` or `full`).\n"
            "2. **Sleep / Wakeup Blocking Semaphores** (used in this visualizer): The "
            "thread transitions from `RUNNING` (Green) to `BLOCKED` (Red), joins the "
            "semaphore's FIFO queue, and yields the CPU until another thread calls "
            "`signal()`, moving it to `READY` (Yellow)."
        ),
        related_commands=(
            "Explain semaphores",
            "Explain process states",
        ),
    ),
    KnowledgeEntry(
        id="fifo_queue_fairness",
        title="FIFO Waiting Queues & Bounded Waiting Fairness",
        category="os_concept",
        keywords=(
            "fifo",
            "waiting queue",
            "wait queue",
            "fairness",
            "deque",
            "wakeup order",
            "strong semaphore",
            "weak semaphore",
        ),
        summary=(
            "A strong semaphore uses a First-In First-Out (FIFO) waiting queue so the "
            "longest-waiting thread is always woken first, guaranteeing bounded waiting."
        ),
        explanation=(
            "Operating systems textbooks distinguish **strong semaphores** (FIFO queue) "
            "from **weak semaphores** (unspecified wakeup order):\n"
            "- In a **strong (FIFO) semaphore**, `wait()` appends blocked threads to the "
            "tail of a queue (`deque.append`), and `signal()` pops from the head "
            "(`deque.popleft`).\n"
            "- Every waiting thread is guaranteed to advance in strict arrival order, "
            "eliminating starvation.\n\n"
            "In our **Semaphore Control Unit**, you can visually inspect the live FIFO "
            "queue badges (`[P2] [P3]`) inside `empty`, `mutex`, and `full`!"
        ),
        related_commands=(
            "Focus on semaphores",
            "Explain starvation and livelock",
        ),
    ),
    KnowledgeEntry(
        id="atomic_operations_hardware",
        title="Atomic Operations & Hardware Primitives (TAS / CAS)",
        category="os_concept",
        keywords=(
            "atomic",
            "atomicity",
            "hardware",
            "test and set",
            "compare and swap",
            "tas",
            "cas",
            "interrupts",
            "memory barrier",
        ),
        summary=(
            "Semaphores and mutexes themselves rely on indivisible CPU hardware "
            "instructions like Test-and-Set (TAS) or Compare-and-Swap (CAS) to avoid "
            "races inside wait() and signal()."
        ),
        explanation=(
            "How does the OS ensure `wait()` and `signal()` don't suffer race conditions "
            "internally? By building on hardware atomicity:\n"
            "- **Interrupt Disabling** (single-core kernels only): Temporarily mask "
            "timer interrupts so no context switch occurs mid-operation.\n"
            "- **Test-and-Set (`TAS`)**: Atomically reads a memory word and sets it to "
            "`1` in a single bus-locked CPU instruction.\n"
            "- **Compare-and-Swap (`CAS(addr, expected, new_val)`)**: Atomically updates "
            "`*addr` to `new_val` only if `*addr == expected`, returning success/failure.\n"
            "- **Memory Barriers / Fences**: Prevent compiler and CPU out-of-order "
            "reordering across lock acquire/release boundaries."
        ),
        related_commands=(
            "Explain semaphores",
            "Explain race conditions",
        ),
    ),
    KnowledgeEntry(
        id="process_states_scheduling",
        title="Thread Lifecycle States (Running / Ready / Blocked) & Scheduling",
        category="os_concept",
        keywords=(
            "process state",
            "process states",
            "thread states",
            "running",
            "ready",
            "ready queue",
            "waiting",
            "blocked",
            "scheduler",
            "round robin",
            "cpu",
        ),
        summary=(
            "OS threads transition strictly among Running (Green, 1 active thread on CPU), "
            "Ready (Yellow, runnable queue), and Blocked (Red, waiting on empty/full/mutex)."
        ),
        explanation=(
            "In a single-CPU operating system scheduler:\n"
            "- **Running (Green — `RUNNING`)**: At most **one** thread executes on the CPU "
            "per step (shown in the `CPU` HUD slot). When inside the Critical Section, its "
            "card also displays an `IN CS • LOCK` badge.\n"
            "- **Ready (Yellow — `READY`)**: All other runnable threads sit in the **Ready "
            "Queue** waiting for their next CPU timeslice (including at Step 0 before the "
            "first dispatch).\n"
            "- **Blocked (Red — `BLOCKED`)**: Suspended in a FIFO semaphore wait queue "
            "(`empty`, `full`, or `mutex`), caught in deadlock, or manually paused. Calling "
            "`signal()` moves a thread from **Blocked -> Ready** — it only enters the "
            "Critical Section when the scheduler next dispatches it to **Running**!"
        ),
        related_commands=(
            "Explain the color key",
            "What is happening right now?",
        ),
    ),
    KnowledgeEntry(
        id="monitors_condition_variables",
        title="Monitors & Condition Variables (Comparison with Semaphores)",
        category="os_concept",
        keywords=(
            "monitor",
            "monitors",
            "condition variable",
            "condition variables",
            "mesa",
            "hoare",
            "notify",
            "while loop",
        ),
        summary=(
            "A monitor encapsulates shared data, implicit mutual exclusion, and "
            "condition variables (wait/notify), making wait-order deadlock bugs harder "
            "to write than raw semaphores."
        ),
        explanation=(
            "While semaphores are low-level and easy to misuse (a single swapped line "
            "causes deadlock!), **Monitors** bundle the shared buffer and lock into one "
            "high-level abstraction:\n"
            "- Entering any monitor method automatically acquires the monitor's mutex.\n"
            "- Condition variables (`not_full`, `not_empty`) provide `cond.wait(lock)` "
            "(which **atomically releases the lock** and sleeps, preventing Hold-and-Wait "
            "deadlock!) and `cond.notify()`.\n"
            "- Under **Mesa semantics** (Java, Python `threading.Condition`, POSIX "
            "`pthread_cond`), threads must re-check predicates in a **`while` loop** "
            "(`while len(buf) == N: not_full.wait()`) because another thread may run "
            "before the woken thread re-acquires the mutex."
        ),
        related_commands=(
            "Explain wait order inversion",
            "Explain semaphores",
        ),
    ),
    KnowledgeEntry(
        id="semaphore_invariants",
        title="Mathematical Invariants of Producer-Consumer Synchronization",
        category="os_concept",
        keywords=(
            "invariant",
            "invariants",
            "correctness proof",
            "empty + full",
            "safety property",
            "conservation",
            "proof",
        ),
        summary=(
            "In a synchronized bounded buffer of capacity N, occupancy stays within "
            "0..N, mutex stays in {0, 1}, and empty + full + in_transit == N at every step."
        ),
        explanation=(
            "We can formally verify Producer-Consumer correctness using four invariants:\n"
            "1. **Bounded Occupancy**: `0 <= buffer_occupancy <= N` always.\n"
            "2. **Binary Lock**: `mutex.value in {0, 1}` and `len(active_cs_holders) <= 1`.\n"
            "3. **Permit Conservation**: `empty + full + in_transit_permits == N`, where "
            "`in_transit_permits` counts threads that passed `wait(empty)` or `wait(full)` "
            "but have not yet executed the matching `signal(full)` or `signal(empty)`.\n"
            "4. **Item Conservation**: `total_produced == total_consumed + buffer_occupancy` "
            "(no items lost or fabricated).\n\n"
            "Our automated test suite and Real Threads Verifier check these exact "
            "invariants!"
        ),
        related_commands=(
            "Open verifier",
            "What are the semaphore values?",
        ),
    ),
    KnowledgeEntry(
        id="multi_producer_multi_consumer",
        title="Multiple Producers & Multiple Consumers (MPMC Contention)",
        category="os_concept",
        keywords=(
            "multiple producers",
            "multiple consumers",
            "mpmc",
            "contention",
            "scalability",
            "add producer",
            "add consumer",
        ),
        summary=(
            "With multiple producers and consumers, threads contend not only on buffer "
            "capacity (empty/full) but also on the shared mutex lock."
        ),
        explanation=(
            "With 1 producer and 1 consumer, `in` is written only by the producer and "
            "`out` only by the consumer. Once you have **multiple producers** (`P1..Pn`) "
            "and **multiple consumers** (`C1..Cn`):\n"
            "- Two producers can simultaneously pass `wait(empty)` when `empty >= 2` and "
            "race to acquire `wait(mutex)`.\n"
            "- One producer acquires `mutex` and enters the Critical Section (`IN CS • LOCK`), "
            "while the second producer blocks on `mutex` and turns **Red**.\n"
            "- Adding more threads increases lock contention on `mutex` while keeping the "
            "buffer safe!"
        ),
        related_commands=(
            "Add 2 producers",
            "Add a consumer",
            "Why is a process blocked?",
        ),
    ),
    KnowledgeEntry(
        id="priority_inversion",
        title="Priority Inversion & Priority Inheritance",
        category="os_concept",
        keywords=(
            "priority inversion",
            "priority inheritance",
            "mars pathfinder",
            "medium priority",
            "real-time",
        ),
        summary=(
            "Priority inversion happens when a high-priority thread waits on a mutex "
            "held by a low-priority thread that is preempted by a medium-priority thread."
        ),
        explanation=(
            "Classic OS concurrency pitfall (famous from the 1997 Mars Pathfinder mission):\n"
            "1. A low-priority thread `L` acquires `mutex`.\n"
            "2. A high-priority thread `H` needs `mutex` and blocks.\n"
            "3. A medium-priority thread `M` (which doesn't even need `mutex`) preempts "
            "`L`, indirectly starving `H`!\n\n"
            "**Solution — Priority Inheritance**: While `H` waits on `mutex`, the kernel "
            "temporarily elevates `L`'s priority to match `H`, letting `L` finish the "
            "critical section and release `mutex` promptly."
        ),
        related_commands=(
            "Mutex vs semaphore",
            "Explain deadlock",
        ),
    ),
    KnowledgeEntry(
        id="readers_writers_comparison",
        title="Classic OS Synchronization Problems Compared",
        category="os_concept",
        keywords=(
            "readers writers",
            "dining philosophers",
            "classic problems",
            "compare synchronization problems",
        ),
        summary=(
            "Producer-Consumer focuses on bounded capacity + mutual exclusion; Readers-"
            "Writers focuses on shared-read vs exclusive-write access; Dining Philosophers "
            "focuses on multi-lock deadlock."
        ),
        explanation=(
            "Three foundational OS synchronization problems teach complementary lessons:\n"
            "1. **Producer-Consumer (Bounded Buffer)**: Coordinates asymmetric producers "
            "and consumers over finite slots using `empty`, `full`, and `mutex`.\n"
            "2. **Readers-Writers**: Allows unlimited concurrent readers OR one exclusive "
            "writer, highlighting reader/writer starvation trade-offs.\n"
            "3. **Dining Philosophers**: Illustrates multi-resource circular wait deadlock "
            "(acquiring left and right forks) and resource-ordering prevention — directly "
            "analogous to our **Deadlock Demo** (`wait(mutex)` before `wait(empty)`)."
        ),
        related_commands=(
            "Show deadlock demo",
            "Explain producer consumer problem",
        ),
    ),
    KnowledgeEntry(
        id="context_switching_interleaving",
        title="Thread Interleaving, Context Switching & Reproducibility",
        category="os_concept",
        keywords=(
            "interleaving",
            "context switch",
            "context switching",
            "heisenbug",
            "non-deterministic",
            "deterministic",
            "preemption",
        ),
        summary=(
            "Preemptive OS scheduling switches between threads at arbitrary instructions; "
            "deterministic step-by-step simulation makes interleavings inspectable and "
            "rewindable."
        ),
        explanation=(
            "In real operating systems, hardware timer interrupts trigger context switches "
            "at unpredictable microsecond boundaries. A race condition may fail once in "
            "10,000 runs (a *Heisenbug*).\n\n"
            "That is why this studio combines **two complementary engines**:\n"
            "1. A **Deterministic Discrete-Event Scheduler** (`core/engine.py`) where "
            "every thread step is recorded as an immutable snapshot so you can pause, "
            "rewind, and inspect exact interleavings.\n"
            "2. A **Real Python Threading Verifier** (`core/threaded_verifier.py`) that "
            "runs genuine OS threads (`threading.Thread` + `threading.Semaphore`) to "
            "validate correctness under true preemptive interleaving."
        ),
        related_commands=(
            "Open verifier",
            "How does rewind work?",
        ),
    ),
    KnowledgeEntry(
        id="python_threading_gil",
        title="Python threading.Semaphore & Real OS Threading",
        category="os_concept",
        keywords=(
            "python threading",
            "threading.semaphore",
            "threading.lock",
            "gil",
            "real threads",
            "os threads",
        ),
        summary=(
            "Python's threading.Semaphore and threading.Lock wrap real OS synchronization "
            "primitives; even with the GIL, compound buffer operations are NOT atomic "
            "and still require explicit locks."
        ),
        explanation=(
            "A common misconception is that Python's Global Interpreter Lock (GIL) "
            "eliminates race conditions. It does **not**!\n"
            "- The GIL only protects individual bytecode instructions / CPython internals.\n"
            "- A multi-line critical section (`buffer[in] = item; in = (in + 1) % N`) "
            "compiles to many bytecodes; Python can switch threads right between writing "
            "`buffer[in]` and updating `in`!\n"
            "- Therefore, real Python multi-threaded producers and consumers still "
            "require `threading.Semaphore(capacity)`, `threading.Semaphore(0)`, and "
            "`threading.Lock()` — exactly as demonstrated in our **Real Threads** tab."
        ),
        related_commands=(
            "Open verifier",
            "Explain race conditions",
        ),
    ),
    KnowledgeEntry(
        id="throughput_and_bottlenecks",
        title="Producer/Consumer Speed Imbalance & Bottlenecks",
        category="os_concept",
        keywords=(
            "speed imbalance",
            "bottleneck",
            "throughput",
            "producer heavy",
            "consumer heavy",
            "backpressure",
            "rate",
        ),
        summary=(
            "Steady-state system throughput is bounded by the slower side; counting "
            "semaphores automatically apply backpressure via waiting queues."
        ),
        explanation=(
            "Adjusting producer vs consumer speeds illustrates **backpressure** in "
            "operating systems:\n"
            "- **Producers faster than Consumers**: Buffer climbs toward capacity `N`, "
            "`empty` drops to `0`, and excess producers block in **Red** (`BLOCKED` on `empty`), "
            "automatically throttling production to match consumption rate.\n"
            "- **Consumers faster than Producers**: Buffer drains toward `0`, `full` "
            "drops to `0`, and excess consumers block in **Red** (`BLOCKED` on `full`), "
            "waking to **Yellow (`READY`)** when new items are produced.\n"
            "- **Balanced Speeds**: Buffer hovers near mid-occupancy, maximizing "
            "overlapping work while smoothing bursts!"
        ),
        related_commands=(
            "Slow down producers and speed up consumers",
            "Show overflow protection demo",
            "Show underflow protection demo",
        ),
    ),
    KnowledgeEntry(
        id="deadlock_recovery_prevention",
        title="Deadlock Prevention, Avoidance & Detection",
        category="os_concept",
        keywords=(
            "deadlock prevention",
            "deadlock avoidance",
            "deadlock detection",
            "banker algorithm",
            "wait for graph",
            "how to fix deadlock",
            "resolve deadlock",
        ),
        summary=(
            "Deadlocks are handled via prevention (global lock ordering), avoidance "
            "(Banker's algorithm), or detection & recovery (cycle detection in a "
            "wait-for graph)."
        ),
        explanation=(
            "Operating systems address deadlock in three classic ways:\n"
            "1. **Prevention (Design-time)**: Break one Coffman condition — in Producer-"
            "Consumer, enforce global lock ordering (`wait(empty)` / `wait(full)` ALWAYS "
            "before `wait(mutex)`), eliminating Circular Wait.\n"
            "2. **Avoidance (Runtime)**: Check before granting a resource whether the "
            "system remains in a *safe state* (e.g., Dijkstra's **Banker's Algorithm**).\n"
            "3. **Detection & Recovery**: Build a Wait-For Graph and detect cycles (or "
            "notice all active threads are blocked with zero progress, as our engine "
            "does in **Deadlock Demo** mode), then abort/rollback or reset."
        ),
        related_commands=(
            "Fix synchronization",
            "Show deadlock demo",
            "Explain Coffman conditions",
        ),
    ),

    # ==================== B. PROJECT SELF-AWARENESS ====================
    KnowledgeEntry(
        id="app_architecture",
        title="OS Concurrency Visualizer Architecture",
        category="project_guide",
        keywords=(
            "architecture",
            "project structure",
            "how this app works",
            "how does this project work",
            "modules",
            "core",
            "ui",
            "ai",
            "pyside6",
            "codebase",
        ),
        summary=(
            "This desktop app is split into three decoupled Python packages plus a trained "
            "AI pipeline: core/ (deterministic OS engine & real-thread verifier), "
            "ai/ + train_ai.py (Naive Bayes + diagnostics + optional Ollama), and ui/ (PySide6)."
        ),
        explanation=(
            "The project uses a clean Model-View-Controller inspired architecture:\n"
            "- **`core/`** (Pure Python stdlib):\n"
            "  - `models.py`: Immutable frozen dataclasses (`SimSnapshot`, `ProcessSnapshot`, "
            "`SemaphoreSnapshot`, `MetricsSnapshot`, `SimEvent`) with `RUNNING`/`READY`/`BLOCKED`.\n"
            "  - `semaphores.py`: Explicit FIFO `CountingSemaphore` and `BinaryMutex`.\n"
            "  - `pseudocode.py`: Textbook Producer & Consumer algorithms per scenario.\n"
            "  - `engine.py`: `ConcurrencyEngine` deterministic scheduler + snapshot history.\n"
            "  - `threaded_verifier.py`: Real Python `threading.Thread` + `threading.Semaphore` stress verifier.\n"
            "- **`data/`, `model/`, `train_ai.py`, `ai/`** (Pure Python stdlib):\n"
            "  - `data/training_data.json` + `train_ai.py` -> `model/nb_model.json` (`ai/nb_classifier.py`).\n"
            "  - `knowledge_base.py`, `actions.py`, `command_parser.py`, `ollama_client.py`, `assistant.py`.\n"
            "- **`ui/`** (PySide6 desktop visualizer):\n"
            "  - `canvas_view.py`: Interactive zoomable 2D canvas with CPU/Ready Queue HUD & state key.\n"
            "  - `chat_panel.py`, `inspector_panel.py`, `transport_bar.py`, `main_window.py`, `theme.py`."
        ),
        related_commands=(
            "How does rewind work?",
            "How does the local AI work?",
            "What commands can I use?",
        ),
    ),
    KnowledgeEntry(
        id="color_key_guide",
        title="Green / Yellow / Red Thread State Key",
        category="project_guide",
        keywords=(
            "color key",
            "legend",
            "green",
            "yellow",
            "red",
            "what do the colors mean",
            "process colors",
            "thread colors",
            "in cs lock",
            "status dot",
        ),
        summary=(
            "Green means Running (1 active thread on CPU, with IN CS • LOCK inside the "
            "Critical Section), Yellow means Ready (in the Ready Queue), and Red means "
            "Blocked (waiting on empty, full, mutex, deadlocked, or paused)."
        ),
        explanation=(
            "The **Thread State Key** pinned in the top-left of the canvas follows the "
            "textbook single-CPU Ready / Running / Blocked model:\n"
            "- **Green (`RUNNING`)**: The single active thread currently dispatched onto "
            "the CPU (`active_pid`). When inside the Critical Section holding `mutex`, "
            "the card also shows an **`IN CS • LOCK`** badge.\n"
            "- **Yellow (`READY`)**: Runnable threads sitting in the **Ready Queue** "
            "(`ready_queue`), eligible to run on the next CPU timeslice.\n"
            "- **Red (`BLOCKED`)**: Suspended in a FIFO semaphore queue (`empty`, `full`, "
            "or `mutex`), caught in a **Deadlock** (Deadlock Demo), or manually **Paused**. "
            "(In Unsynchronized mode, simultaneous CS collisions are highlighted with a "
            "crimson **`Race Conflict`** alert rather than pretending a running thread is blocked.)"
        ),
        related_commands=(
            "Why is a thread blocked?",
            "What is happening right now?",
        ),
    ),
    KnowledgeEntry(
        id="timeline_rewind_guide",
        title="Deterministic Snapshot Timeline, Rewind & History Forking",
        category="project_guide",
        keywords=(
            "rewind",
            "step forward",
            "step back",
            "step backward",
            "timeline",
            "scrubber",
            "snapshot",
            "history",
            "how does rewind work",
            "click to rewind",
            "fork",
        ),
        summary=(
            "Every simulation step stores an immutable SimSnapshot, enabling instant "
            "Rewind, Step Forward, timeline scrubbing, Click-to-Rewind events, and clean "
            "history forking on edits."
        ),
        explanation=(
            "Because `ConcurrencyEngine` uses a deterministic discrete-event scheduler "
            "and captures a frozen **`SimSnapshot`** (plus deep-copied internal engine "
            "state) at every step `0, 1, 2, ...`:\n"
            "- **Rewind / Step Back (`◀`)** and **Seek / Scrubber**: Instantly restore "
            "any past step with zero recomputation — stepping forward again replays the "
            "exact identical sequence.\n"
            "- **Click-to-Rewind Event Log**: Clicking any event in the *Timeline & "
            "Metrics* inspector tab jumps the visualization directly to that exact step.\n"
            "- **Clean Timeline Forking**: If you rewind to an earlier step (e.g. Step 10 "
            "out of 40) and change a parameter (like slowing producers or adding a "
            "consumer), future history past Step 10 is cleanly truncated so the new "
            "branch evolves consistently from Step 10 forward!"
        ),
        related_commands=(
            "Rewind 5 steps",
            "Step forward 3 steps",
            "Show event log",
        ),
    ),
    KnowledgeEntry(
        id="scenarios_guide",
        title="The 5 Interactive Simulation Scenarios",
        category="project_guide",
        keywords=(
            "scenarios",
            "modes",
            "synchronized",
            "producer heavy",
            "consumer heavy",
            "unsynchronized",
            "deadlock swap",
            "five scenarios",
            "demo modes",
        ),
        summary=(
            "The app includes 5 scenarios demonstrating safe synchronization, overflow "
            "protection, underflow protection, unsynchronized race/overflow/underflow "
            "bugs, and wait-order inversion deadlock."
        ),
        explanation=(
            "Use the top Scenario Selector (or ask the AI!) to switch between all 5 "
            "built-in scenarios:\n"
            "1. **Synchronized (Safe Semaphores)**: Balanced speeds with `empty`, `full`, "
            "and `mutex`. Shows Running (Green), Ready (Yellow), and Blocked (Red) with "
            "0 races, 0 overflows, 0 underflows.\n"
            "2. **Fast Producers — Overflow Protection (`producer_heavy`)**: Producers run "
            "much faster (`2.2x`) than consumers (`0.6x`), filling the buffer until "
            "`empty == 0` and blocking excess producers safely in **Red (`BLOCKED` on `empty`)**.\n"
            "3. **Fast Consumers — Underflow Protection (`consumer_heavy`)**: Consumers run "
            "faster (`2.2x`) than producers (`0.6x`), draining the buffer until `full == 0` "
            "and blocking excess consumers safely in **Red (`BLOCKED` on `full`)**.\n"
            "4. **Unsynchronized (`unsynchronized`)**: Disables semaphore guards (`-- / OFF`) "
            "so threads stay runnable (`Running`/`Ready`) and trigger real **Pointer Races**, "
            "**Buffer Overflows**, and **Underflows** flagged as **Race Conflict**.\n"
            "5. **Deadlock Demo (`deadlock_swap`)**: Swaps Producer lines 1 & 2 to "
            "`wait(mutex)` before `wait(empty)`, reliably triggering a circular-wait "
            "deadlock in **Red**!"
        ),
        related_commands=(
            "Show deadlock demo",
            "Show race condition demo",
            "Show overflow protection demo",
        ),
    ),
    KnowledgeEntry(
        id="canvas_navigation_guide",
        title="Interactive 2D Canvas, Zoom, Pan & Focus Controls",
        category="project_guide",
        keywords=(
            "canvas",
            "zoom",
            "pan",
            "focus",
            "highlight",
            "camera",
            "click node",
            "double click",
            "fit view",
            "visualization",
        ),
        summary=(
            "The PySide6 QGraphicsView canvas supports smooth mouse-wheel zoom, drag "
            "panning, click-to-inspect, double-click Ask AI, and natural-language camera "
            "focus commands."
        ),
        explanation=(
            "You can navigate the visualization canvas in three ways:\n"
            "- **Direct Manipulation**: Scroll mouse wheel to zoom around your cursor "
            "(40%–250%), drag empty background to pan, use the bottom-right mini zoom "
            "pill (`- | 100% | + | Fit`), click any Producer/Consumer/Semaphore/Buffer "
            "node to inspect it, or double-click a node to ask the AI to explain it!\n"
            "- **Toolbar Buttons**: Quick zoom controls (`-`, `100%`, `+`, `Fit`) and "
            "Light/Dark theme toggle.\n"
            "- **Conversational AI Camera Control**: Type commands like `\"Zoom in on the "
            "buffer\"`, `\"Focus on P1\"`, `\"Highlight mutex\"`, `\"Zoom to 150%\"`, or "
            "`\"Fit view\"`!"
        ),
        related_commands=(
            "Zoom in on the buffer",
            "Focus on semaphores",
            "Fit view",
        ),
    ),
    KnowledgeEntry(
        id="inspector_panel_guide",
        title="Inspector Drawer: Code Trace, Metrics & Real Threads",
        category="project_guide",
        keywords=(
            "inspector",
            "code trace",
            "pseudocode tab",
            "metrics tab",
            "sparkline",
            "event log",
            "tabs",
            "drawer",
        ),
        summary=(
            "The collapsible right Inspector Drawer offers Live Code Trace, Timeline & "
            "Metrics with a sparkline and click-to-rewind log, and the Real Threads "
            "Verifier."
        ),
        explanation=(
            "Toggle the Inspector Drawer from the top toolbar (`Code & Metrics`) or via "
            "AI chat commands:\n"
            "1. **Live Code Trace**: Displays Producer & Consumer pseudocode with live "
            "colored thread badges (`P1`, `P2`, `C1`...) pinned next to the exact line "
            "each thread is executing, plus a Selected Node detail card.\n"
            "2. **Timeline & Metrics**: Live KPIs (Produced, Consumed, Occupancy, Avg "
            "Wait, Race/Overflow/Underflow counters), a custom-painted **Buffer Occupancy "
            "Sparkline**, and a **Click-to-Rewind Event Log**.\n"
            "3. **Real Threads**: Runs a genuine Python `threading.Thread` + "
            "`threading.Semaphore` stress test to prove synchronization invariants."
        ),
        related_commands=(
            "Show code trace",
            "Show event log",
            "Open verifier",
        ),
    ),
    KnowledgeEntry(
        id="threaded_verifier_guide",
        title="Real Python threading.Semaphore Stress Verifier",
        category="project_guide",
        keywords=(
            "verifier",
            "threaded verifier",
            "stress test",
            "real threads",
            "verification",
            "item conservation",
        ),
        summary=(
            "core/threaded_verifier.py spawns real OS threads synchronized with Python's "
            "threading.Semaphore and threading.Lock to prove zero errors and exact item "
            "conservation."
        ),
        explanation=(
            "While the main canvas runs a deterministic step-by-step discrete-event "
            "engine so you can rewind and inspect every micro-step, the **Real Threads** "
            "tab executes `core.threaded_verifier.run_threaded_verification()`:\n"
            "- Launches real concurrent `threading.Thread` producers and consumers sharing "
            "a bounded circular buffer guarded by `threading.Semaphore(capacity)`, "
            "`threading.Semaphore(0)`, and `threading.Lock()`.\n"
            "- Tracks every unique item ID produced and consumed, checks bounds on every "
            "access, and verifies **0 race conditions**, **0 overflows**, **0 underflows**, "
            "and **100% item conservation** along with elapsed milliseconds."
        ),
        related_commands=(
            "Open verifier",
            "Explain Python threading and the GIL",
        ),
    ),
    KnowledgeEntry(
        id="local_ai_architecture",
        title="Trained Naive Bayes & Local Hybrid AI Assistant",
        category="project_guide",
        keywords=(
            "local ai",
            "assistant",
            "offline",
            "zero api key",
            "no api key",
            "hybrid ai",
            "naive bayes",
            "training",
            "train_ai",
            "nb_model",
            "training_data",
            "bm25",
            "how does the ai work",
            "chatbot",
        ),
        summary=(
            "The AI Assistant runs 100% locally with zero API keys by combining a "
            "trained pure-Python Multinomial Naive Bayes intent classifier "
            "(data/training_data.json -> train_ai.py -> model/nb_model.json), a live "
            "SimSnapshot diagnostic reasoner, a multi-intent command parser, BM25 KB "
            "retrieval, and optional local Ollama auto-discovery."
        ),
        explanation=(
            "This assistant is engineered to be **visibly run and trained** using only "
            "Python's standard library (zero external ML libraries or cloud API keys):\n"
            "1. **Trained Pure-Python Multinomial Naive Bayes (`ai/nb_classifier.py`)**:\n"
            "   - Trained via `python train_ai.py` on labeled OS 2 questions, diagnostics, "
            "and commands in `data/training_data.json`.\n"
            "   - Uses unigram + bigram word counts with Laplace smoothing (`alpha = 1.0`), "
            "log-probabilities, and softmax confidence scores saved to `model/nb_model.json` "
            "with stratified 80/20 holdout test accuracy.\n"
            "   - You can inspect dataset size, test accuracy, last predicted intent, and "
            "retrain live from the UI!\n"
            "2. **Live State Grounding & Control**:\n"
            "   - **Multi-Intent Command Parser**: Splits compound sentences into typed "
            "`ActionSpec` commands for the simulation engine and camera.\n"
            "   - **Live Diagnostic Reasoner**: Reads frozen `SimSnapshot` telemetry (`active_pid`, "
            "`ready_queue`, `semaphores`, `events`) to answer live questions like *\"Why is P1 blocked?\"*.\n"
            "   - **Knowledge Base Retriever**: Supplies detailed textbook & project explanations.\n"
            "3. **Optional Local LLM (Ollama / LM Studio)**:\n"
            "   - Probes `localhost:11434` (and `127.0.0.1:1234`) with a sub-second timeout "
            "and falls back instantaneously to the Trained Local Engine when offline."
        ),
        related_commands=(
            "How to set up Ollama",
            "What commands can I use?",
            "What is happening right now?",
        ),
    ),
    KnowledgeEntry(
        id="supported_commands_guide",
        title="Supported Natural-Language AI Commands",
        category="project_guide",
        keywords=(
            "commands",
            "what can you do",
            "help",
            "command list",
            "examples",
            "prompts",
            "controls",
        ),
        summary=(
            "You can control playback, thread speeds, thread counts, buffer size, "
            "scenarios, camera zoom/focus, theme, and inspector tabs — including compound "
            "multi-action sentences!"
        ),
        explanation=(
            "Try natural-language commands (including compound sentences!):\n"
            "- **Thread Speeds & Config**: `\"Slow down the producer threads and increase "
            "the speed of the consumer threads\"`, `\"Set producer speed to 2.0\"`, "
            "`\"Add 2 producers\"`, `\"Remove a consumer\"`, `\"Buffer size 10\"`, "
            "`\"Pause P1\"`, `\"Resume C2\"`.\n"
            "- **Playback & Timeline**: `\"Play\"`, `\"Pause\"`, `\"Step forward 3 steps\"`, "
            "`\"Rewind 5 steps\"`, `\"Go to step 12\"`, `\"Reset simulation\"`, "
            "`\"2x speed\"`, `\"Slow motion\"`.\n"
            "- **Camera & Visuals**: `\"Zoom in on the buffer\"`, `\"Zoom out\"`, "
            "`\"Zoom to 150%\"`, `\"Fit view\"`, `\"Focus on P1\"`, `\"Focus on semaphores\"`, "
            "`\"Highlight mutex\"`, `\"Dark mode\"`, `\"Light mode\"`.\n"
            "- **Scenarios & Inspector**: `\"Show deadlock demo\"`, `\"Show race condition\"`, "
            "`\"Fix synchronization\"`, `\"Show code trace\"`, `\"Show event log\"`, "
            "`\"Open verifier\"`.\n"
            "- **Live Diagnostics & Concepts**: `\"Why is P1 red right now?\"`, "
            "`\"Why is P2 yellow?\"`, `\"What happened in the last 3 steps?\"`, "
            "`\"Explain wait(mutex) before wait(empty)\"`."
        ),
        related_commands=(
            "Slow down producers and speed up consumers",
            "Zoom in on the buffer",
            "Show deadlock demo",
        ),
    ),
    KnowledgeEntry(
        id="pseudocode_trace_guide",
        title="6-Step Producer & Consumer Pseudocode Trace",
        category="project_guide",
        keywords=(
            "pseudocode",
            "algorithm",
            "steps",
            "code lines",
            "program counter",
            "pc",
            "line numbers",
        ),
        summary=(
            "Each producer and consumer executes a 6-step textbook algorithm tracked by "
            "program counter pc (0..5), visible live both on canvas cards and in the "
            "Code Trace tab."
        ),
        explanation=(
            "In **Synchronized** modes, every thread follows the exact 6-step textbook "
            "algorithm:\n"
            "- **Producer**:\n"
            "  `0: item = produce_item()`\n"
            "  `1: wait(empty)`\n"
            "  `2: wait(mutex)`\n"
            "  `3: buffer[in] = item; in = (in + 1) % N`  *(Critical Section)*\n"
            "  `4: signal(mutex)`\n"
            "  `5: signal(full)`\n"
            "- **Consumer**:\n"
            "  `0: wait(full)`\n"
            "  `1: wait(mutex)`\n"
            "  `2: item = buffer[out]; out = (out + 1) % N`  *(Critical Section)*\n"
            "  `3: signal(mutex)`\n"
            "  `4: signal(empty)`\n"
            "  `5: consume_item(item)`\n\n"
            "In **Deadlock Demo**, Producer lines 1 and 2 are swapped (`wait(mutex)` "
            "before `wait(empty)`). In **Unsynchronized** mode, semaphore guards are "
            "bypassed (`NO LOCK — UNSAFE!`)."
        ),
        related_commands=(
            "Show code trace",
            "Explain wait order inversion",
        ),
    ),
    KnowledgeEntry(
        id="ollama_setup_guide",
        title="Optional Local Ollama LLM Setup",
        category="project_guide",
        keywords=(
            "ollama",
            "install ollama",
            "local llm",
            "qwen",
            "llama",
            "lm studio",
            "model setup",
            "offline ready",
        ),
        summary=(
            "Ollama is completely optional: the Built-in Local Engine works immediately "
            "offline, and if Ollama is running locally the app detects it automatically."
        ),
        explanation=(
            "You do **not** need Ollama to use every feature of this assistant — the "
            "Built-in Local Engine already handles OS explanations, live state diagnostics, "
            "and multi-intent commands with zero setup.\n\n"
            "If you want open-ended conversational phrasing powered by a local LLM:\n"
            "1. Install **Ollama** from `ollama.com`.\n"
            "2. Pull a fast lightweight model in your terminal:\n"
            "   `ollama pull qwen2.5:1.5b` (or `ollama pull qwen2.5:3b` / `llama3.2:3b`).\n"
            "3. Click **Local LLM -> Detect Local Models** in the assistant header (or "
            "restart the app). The app probes `http://127.0.0.1:11434` automatically and "
            "falls back seamlessly to the Built-in Local Engine whenever Ollama is stopped."
        ),
        related_commands=(
            "How does the local AI work?",
            "What commands can I use?",
        ),
    ),
)


# ---------------------------------------------------------------------------
# Pure-Python BM25 Semantic Retriever with Synonym & Stem Normalization
# ---------------------------------------------------------------------------

_STOPWORDS: frozenset[str] = frozenset(
    {
        "a",
        "an",
        "the",
        "is",
        "are",
        "was",
        "were",
        "be",
        "been",
        "being",
        "to",
        "of",
        "in",
        "on",
        "at",
        "for",
        "with",
        "by",
        "from",
        "as",
        "about",
        "into",
        "through",
        "during",
        "it",
        "its",
        "this",
        "that",
        "these",
        "those",
        "i",
        "me",
        "my",
        "we",
        "you",
        "your",
        "they",
        "them",
        "and",
        "or",
        "but",
        "if",
        "so",
        "do",
        "does",
        "did",
        "can",
        "could",
        "would",
        "should",
        "will",
        "just",
        "please",
        "tell",
        "explain",
        "describe",
        "define",
        "what",
        "why",
        "how",
        "when",
        "where",
        "which",
        "who",
    }
)

# Multi-word phrase expansions applied before tokenization so textbook synonyms
# match cleanly (e.g. "p operation" <-> "wait", "lock" <-> "mutex").
_PHRASE_SYNONYMS: tuple[tuple[str, str], ...] = (
    ("p operation", "wait semaphore proberen"),
    ("v operation", "signal semaphore verhogen"),
    ("p(s)", "wait semaphore"),
    ("v(s)", "signal semaphore"),
    ("test and set", "atomic hardware tas"),
    ("test-and-set", "atomic hardware tas"),
    ("compare and swap", "atomic hardware cas"),
    ("compare-and-swap", "atomic hardware cas"),
    ("busy wait", "busy waiting spinlock"),
    ("busy-wait", "busy waiting spinlock"),
    ("busy waiting", "busy waiting spinlock"),
    ("mutual exclusion", "mutex critical section"),
    ("bounded waiting", "bounded waiting critical section fifo"),
    ("wait order", "wait order inversion deadlock swap"),
    ("swap wait", "wait order inversion deadlock swap"),
    ("swapped wait", "wait order inversion deadlock swap"),
    ("circular wait", "deadlock coffman circular wait"),
    ("hold and wait", "deadlock coffman hold wait"),
    ("ring buffer", "bounded circular buffer"),
    ("api key", "zero api key local offline ai"),
    ("color key", "color key legend green yellow red"),
    ("colour key", "color key legend green yellow red"),
    ("step back", "rewind step backward timeline"),
)

# Single-token expansions
_TOKEN_SYNONYMS: dict[str, tuple[str, ...]] = {
    "proberen": ("wait", "semaphore"),
    "verhogen": ("signal", "semaphore"),
    "down": ("wait",),
    "up": ("signal",),
    "acquire": ("wait",),
    "release": ("signal",),
    "post": ("signal",),
    "lock": ("mutex",),
    "unlock": ("mutex", "signal"),
    "locking": ("mutex",),
    "yellow": ("ready", "queue", "runnable"),
    "amber": ("yellow", "ready"),
    "red": ("blocked", "mutex", "empty", "full", "deadlock"),
    "crimson": ("red", "blocked", "conflict"),
    "green": ("running", "cpu"),
    "emerald": ("green", "running"),
    "naive": ("naive", "bayes", "trained"),
    "bayes": ("naive", "bayes", "trained"),
    "spinlock": ("busy", "waiting"),
    "spinlocks": ("busy", "waiting"),
    "race": ("race", "condition", "unsynchronized"),
    "races": ("race", "condition", "unsynchronized"),
    "corrupt": ("race", "condition"),
    "corruption": ("race", "condition"),
    "frozen": ("deadlock",),
    "hang": ("deadlock",),
    "stuck": ("deadlock", "blocked"),
    "starve": ("starvation",),
    "starving": ("starvation",),
    "rewind": ("rewind", "timeline", "snapshot"),
    "undo": ("rewind", "timeline"),
    "scrub": ("rewind", "timeline", "scrubber"),
    "history": ("timeline", "snapshot", "rewind"),
    "ollama": ("ollama", "local", "llm"),
    "llm": ("ollama", "local", "ai"),
    "offline": ("offline", "local", "ai"),
    "gil": ("python", "threading"),
    "cs": ("critical", "section"),
    "fifo": ("fifo", "queue", "fairness"),
    "deque": ("fifo", "queue"),
    "overflows": ("overflow", "buffer"),
    "underflows": ("underflow", "buffer"),
    "deadlocks": ("deadlock",),
    "deadlocked": ("deadlock",),
    "mutexes": ("mutex",),
    "semaphores": ("semaphore",),
    "producers": ("producer",),
    "consumers": ("consumer",),
    "buffers": ("buffer",),
    "threads": ("thread", "process"),
    "processes": ("process", "thread"),
    "monitors": ("monitor",),
    "colors": ("color", "legend"),
    "colours": ("color", "legend"),
    "colour": ("color", "legend"),
    "legend": ("color", "key"),
}

_TOKEN_RE = re.compile(r"[a-z0-9_]+")


def _light_stem(token: str) -> str:
    """Apply gentle English suffix normalization while preserving OS terms."""
    if len(token) <= 3:
        return token
    if token in {
        "mutex",
        "process",
        "progress",
        "status",
        "focus",
        "canvas",
        "mesa",
        "fifo",
        "lifo",
        "cas",
        "tas",
    }:
        return token
    if token.endswith("ies") and len(token) > 4:
        return token[:-3] + "y"
    if token.endswith("ing") and len(token) > 5:
        base = token[:-3]
        if base.endswith("nn") or base.endswith("pp") or base.endswith("tt"):
            base = base[:-1]
        return base
    if token.endswith("ed") and len(token) > 4 and not token.endswith("eed"):
        return token[:-2]
    if token.endswith("es") and len(token) > 4 and token[-3] in "sxzho":
        return token[:-2]
    if token.endswith("s") and len(token) > 3 and not token.endswith("ss"):
        return token[:-1]
    return token


def normalize_tokens(text: str, expand_synonyms: bool = True) -> list[str]:
    """Tokenize, remove stopwords, normalize stems, and expand OS synonyms."""
    lowered = text.lower()
    if expand_synonyms:
        for phrase, expansion in _PHRASE_SYNONYMS:
            if phrase in lowered:
                lowered = f"{lowered} {expansion}"

    raw_tokens = _TOKEN_RE.findall(lowered)
    result: list[str] = []
    for raw in raw_tokens:
        if raw in _STOPWORDS:
            continue
        stemmed = _light_stem(raw)
        if stemmed not in _STOPWORDS:
            result.append(stemmed)
        if expand_synonyms:
            for syn in _TOKEN_SYNONYMS.get(raw, ()):
                syn_stem = _light_stem(syn)
                if syn_stem not in _STOPWORDS:
                    result.append(syn_stem)
    return result


class KnowledgeRetriever:
    """Pure-Python field-weighted BM25 retriever over KNOWLEDGE_ENTRIES."""

    def __init__(
        self,
        entries: Iterable[KnowledgeEntry] = KNOWLEDGE_ENTRIES,
        k1: float = 1.5,
        b: float = 0.75,
    ) -> None:
        self.entries: tuple[KnowledgeEntry, ...] = tuple(entries)
        self._by_id: dict[str, KnowledgeEntry] = {e.id: e for e in self.entries}
        self.k1 = k1
        self.b = b

        # Build weighted term frequency vectors for each document.
        self._doc_tf: list[Counter[str]] = []
        self._doc_len: list[float] = []
        df: Counter[str] = Counter()

        for entry in self.entries:
            tf: Counter[str] = Counter()
            for tok in normalize_tokens(entry.title, expand_synonyms=True):
                tf[tok] += 3.0
            for kw in entry.keywords:
                for tok in normalize_tokens(kw, expand_synonyms=True):
                    tf[tok] += 2.5
            for tok in normalize_tokens(entry.summary, expand_synonyms=False):
                tf[tok] += 1.6
            for tok in normalize_tokens(entry.explanation, expand_synonyms=False):
                tf[tok] += 1.0

            self._doc_tf.append(tf)
            self._doc_len.append(sum(tf.values()) or 1.0)
            for term in tf:
                df[term] += 1

        n_docs = len(self.entries) or 1
        self._avg_dl = sum(self._doc_len) / n_docs
        self._idf: dict[str, float] = {
            term: math.log(1.0 + (n_docs - freq + 0.5) / (freq + 0.5))
            for term, freq in df.items()
        }

    def get_by_id(self, entry_id: str) -> Optional[KnowledgeEntry]:
        """Look up a knowledge entry directly by its stable identifier."""
        return self._by_id.get(entry_id)

    def search(
        self,
        query: str,
        top_k: int = 3,
        min_score: float = 0.35,
    ) -> list[tuple[KnowledgeEntry, float]]:
        """Return up to top_k (KnowledgeEntry, score) pairs ranked by BM25."""
        query_lower = query.lower().strip()
        if not query_lower:
            return []

        q_tokens = normalize_tokens(query_lower, expand_synonyms=True)
        if not q_tokens:
            return []
        unique_q = list(dict.fromkeys(q_tokens))

        scored: list[tuple[KnowledgeEntry, float]] = []
        for idx, entry in enumerate(self.entries):
            tf_map = self._doc_tf[idx]
            dl = self._doc_len[idx]
            score = 0.0

            for tok in unique_q:
                tf = tf_map.get(tok, 0.0)
                if tf <= 0.0:
                    continue
                idf = self._idf.get(tok, 0.0)
                denom = tf + self.k1 * (1.0 - self.b + self.b * (dl / self._avg_dl))
                score += idf * (tf * (self.k1 + 1.0) / denom)

            # Exact multi-word keyword or title phrase bonus for crisp precision.
            for kw in entry.keywords:
                kw_l = kw.lower()
                if len(kw_l) >= 4 and kw_l in query_lower:
                    score += 4.5 if " " in kw_l else 2.2
            if entry.title.lower() in query_lower:
                score += 6.0

            if score >= min_score:
                scored.append((entry, round(score, 4)))

        scored.sort(key=lambda pair: pair[1], reverse=True)
        return scored[: max(1, top_k)]

    def format_context(
        self,
        entries: Iterable[KnowledgeEntry],
        max_chars: int = 2400,
    ) -> str:
        """Render retrieved entries into compact reference context for a local LLM."""
        parts: list[str] = []
        used = 0
        for entry in entries:
            block = f"### {entry.title}\n{entry.summary}\n{entry.explanation}"
            if used + len(block) > max_chars and parts:
                break
            parts.append(block[: max(200, max_chars - used)])
            used += len(parts[-1]) + 2
        return "\n\n".join(parts)
