# OS Concurrency Visualizer (`osconcurrency`)

An interactive **Python + PySide6** desktop studio for visualizing, debugging, and verifying the classic **Producer–Consumer Bounded-Buffer** synchronization problem. It combines a deterministic single-CPU **Smooth Weighted Round-Robin (SWRR)** simulation engine with **O(1) time-travel rewind**, an empirical **real OS-thread (`threading.Thread` + `threading.Semaphore`) verifier**, and a **100% offline local hybrid AI assistant** powered by a pure-Python **Multinomial Naive Bayes** intent classifier (with optional local Ollama / LM Studio integration).

> **Academic Project — Operating System II**
> **Authors:** Oussama Ben Allal & Rafik Boularache
> **Institution:** University of Yahia Fares of Médéa — Faculty of Sciences, Department of Mathematics and Computer Science (Bachelor's 3rd Year, L.M.D.)

---

## Overview & Problem Addressed

Static whiteboard pseudocode hides the runtime coupling between the CPU dispatcher, the Ready queue, FIFO semaphore wait queues, mutex ownership, and circular buffer pointers (`in` / `out`). Conversely, running raw multithreaded programs in a terminal produces timing-sensitive race conditions that disappear when print statements are added and cannot be rewound once a deadlock occurs.

**OS Concurrency Visualizer** bridges that gap by pairing:

1. **A deterministic instruction-level simulator (`core/engine.py`)** that executes one 6-step textbook pseudocode line per discrete tick, records immutable `SimSnapshot` checkpoints (up to 2,000 steps) for instant rewind/seek/branching, and renders the exact three-state OS thread lifecycle (**Running / Ready / Blocked**) alongside live semaphore queues and circular buffer slots.
2. **An empirical OS-thread stress verifier (`core/threaded_verifier.py`)** that runs real preemptive Python `threading.Thread` workers coordinated by `threading.Semaphore` to confirm mutual exclusion, boundedness, and exact item conservation under true OS scheduling.
3. **A zero-API-key local AI assistant (`ai/` + `train_ai.py`)** that classifies queries and commands with a trained pure-Python Multinomial Naive Bayes model, answers live state questions from frozen `SimSnapshot` telemetry, retrieves explanations from a 37-entry BM25 OS knowledge base, and executes 26 validated simulation/viewport commands.

---

## Verified Concurrency Mechanisms & Features

### Synchronization Primitives & Safety Invariants (`core/`)
- **Strong (FIFO) Counting Semaphores (`CountingSemaphore`)**: `empty` (initialized to capacity `N`) and `full` (initialized to `0`), backed by `collections.deque` (`append` / `popleft`) with **direct permit handoff** so newly arriving threads cannot barge ahead of queued waiters. Calling `signal()` above `max_value` raises `OverflowError`.
- **Ownership-Enforced Binary Mutex (`BinaryMutex`)**: Tracks `holder_id` (`value` in `{0, 1}`), transfers lock ownership directly to the oldest FIFO waiter on release, and raises `PermissionError` if a non-holder attempts to unlock it.
- **Textbook Three-State Thread Lifecycle**:
  - **Green (`RUNNING`)**: The single thread currently dispatched on the CPU core (displays **`IN CS • LOCK`** when inside the Critical Section).
  - **Yellow (`READY`)**: Runnable threads waiting in the **CPU Ready Queue** (`ready_queue`). Calling `signal()` transitions the oldest waiter from `BLOCKED` → `READY` via explicit wakeup flags (`pending_mutex_wake`, `pending_empty_wake`, `pending_full_wake`) rather than teleporting it into the Critical Section.
  - **Red (`BLOCKED`)**: Threads suspended in FIFO semaphore/mutex queues (`empty`, `full`, or `mutex`), deadlocked, or manually paused.
- **Circular Bounded Buffer**: Capacity `2–12` slots managed in `O(1)` time via `in = (in + 1) % N` and `out = (out + 1) % N`, with invariant-preserving resize guards (`set_buffer_capacity()` refuses unsafe shrinks below live occupancy or active permit reservations).
- **Smooth Weighted Round-Robin (SWRR) Scheduler**: Supports `1–6` Producers (`P1–P6`) and `1–6` Consumers (`C1–C6`) with independent `0.2x–3.0x` execution speeds and deterministic tie-breaking.
- **Time-Travel Debugging (`SimSnapshot`)**: Deep-cloned `_EngineState` + frozen `SimSnapshot` per tick (rolling `2,000`-step window guarded by `threading.RLock`), providing `O(1)` `step_backward()`, `seek()`, click-to-rewind timeline rows, and clean post-rewind timeline branching (while ignoring no-op setter calls).
- **Verified Synchronized Invariants** (checked across 320-step parameterized `pytest` runs):
  - Bounded Capacity: `0 <= buffer_occupancy <= N`
  - Mutual Exclusion: `mutex.value in {0, 1}` and `|active_cs_holders| <= 1`
  - Single-CPU Dispatch: at most one `RUNNING` thread matching `active_pid`
  - Permit Conservation: `0 <= N - (empty.value + full.value) <= N`
  - Item Conservation: `total_produced - total_consumed == buffer_occupancy`

### Five Built-in Classroom Scenarios (`ScenarioMode`)
1. **`synchronized` — Synchronized (Safe Semaphores)**: Balanced `1.0x` producers and consumers using `wait(empty) -> wait(mutex)` and `wait(full) -> wait(mutex)`. Zero races, overflows, or underflows.
2. **`producer_heavy` — Fast Producers (Overflow Protection)**: `2.2x` producers vs `0.6x` consumers demonstrating backpressure as `empty` reaches `0` and excess producers block safely in Red.
3. **`consumer_heavy` — Fast Consumers (Underflow Protection)**: `0.6x` producers vs `2.2x` consumers demonstrating buffer exhaustion as `full` reaches `0` and consumers block safely in Red.
4. **`unsynchronized` — Unsynchronized (Race / Overflow / Underflow)**: `1.2x` vs `1.1x`; visually disables semaphores (`-- / OFF`) and splits Critical Section access into cached pointer reads (`slot = in` / `slot = out`) followed by `buffer[slot]` writes/reads to expose real lost-update pointer races, concurrent CS conflicts, overflows, and underflows.
5. **`deadlock_swap` — Deadlock Demo (Swapped `wait(mutex)` / `wait(empty)`)**: `2.4x` vs `0.5x` (default capacity `3`); swaps Producer lines 1 and 2 so a producer locks `mutex` before blocking on `empty == 0`. All four Coffman conditions hold, sealing a circular wait that freezes playback with a diagnostic Deadlock banner (while verifying mutex-holder blockage so manually paused threads never trigger false deadlocks).

### Interactive Studio & Local Hybrid AI (`ui/`, `ai/`)
- **Zoomable 2D Architecture Canvas (`ui/canvas_view.py`)**: `QGraphicsView` with `40%–250%` mouse-wheel zoom, click-and-drag pan, `Fit` / `100%` pills, pinned **Thread State Key** + **CPU & Ready Queue HUD**, Bezier item-transfer animations, Warm Academic Light & Studio Dark themes, and node selection.
- **Collapsible Inspector Drawer (`ui/inspector_panel.py`)**:
  - **Code Trace**: Live 6-step Producer & Consumer pseudocode with per-thread badges pinned to each thread's active `pc`.
  - **Timeline**: KPI tiles, custom `QPainter` **Buffer Occupancy Sparkline**, and **Click-to-Rewind Event Timeline**.
  - **Real Threads**: One-click background `QThread` runner for `core/threaded_verifier.py`.
- **Transport Deck (`ui/transport_bar.py`)**: `|◀`, `◀`, `Play/Pause`, `▶|`, `↺`, interactive history scrubber, `0.5x–4x` playback speed pills, `0.2x–3.0x` release-committed speed sliders, and focus-guarded keyboard shortcuts (`Space`, `Left`/`Right`, `Ctrl+=`/`Ctrl+-`/`Ctrl+0`).
- **100% Local Hybrid AI Assistant (`ai/`)**:
  - **Trained Pure-Python Multinomial Naive Bayes (`ai/nb_classifier.py`, `train_ai.py`)**: Zero external ML libraries; trained on `data/training_data.json` (**526 labeled samples, 26 intents, 907 unigram+bigram features, Laplace `alpha = 1.0`**), achieving **98.82% train (417/422)**, **85.58% stratified 80/20 holdout test (89/104)**, and **98.29% full-fit (517/526)** accuracy, serialized to `model/nb_model.json` and retrainable in-app.
  - **Deterministic Multi-Intent Command Parser & Executor (`ai/command_parser.py`, `ai/actions.py`)**: Splits compound natural-language commands (e.g. *"Slow down the producer threads, increase the speed of the consumer threads, and zoom in on the buffer"*) into **26 validated, range-clamped actions** rendered as green Action Chips, while guarding pure conceptual/diagnostic questions against unintended mutations.
  - **Live Diagnostics & 37-Entry BM25 Knowledge Base (`ai/knowledge_base.py`)**: Grounded explanations from frozen `SimSnapshot` / `SimEvent` telemetry (26 OS theory entries + 11 application guide entries).
  - **Optional Local Ollama / LM Studio Integration (`ai/ollama_client.py`)**: Pure-stdlib HTTP client with `0.8s` localhost probe (`127.0.0.1:11434` / `127.0.0.1:1234`), structurally compacted valid JSON telemetry (`<= 1800` chars), and instant zero-crash offline fallback.

---

## Technical Architecture & Directory Structure

The codebase contains **25 Python files (17,147 lines of Python)** strictly separated into three decoupled layers (`core/` has zero Qt or AI imports; `ui/` and `ai/` communicate via immutable `SimSnapshot` objects, two-phase `QThread` planning, and `ViewportCallbacks`):

```text
osconcurrency/
├── main.py                      # (84 lines)    Desktop entry point (CLI flags, PySide6 guard, High-DPI)
├── train_ai.py                  # (205 lines)   Stratified 80/20 evaluator & Multinomial NB trainer
├── requirements.txt             # Runtime & test dependencies (PySide6-Essentials, pytest)
├── data/
│   └── training_data.json       # 526 labeled OS concept, diagnostic, and control samples (26 intents)
├── model/
│   └── nb_model.json            # Serialized Naive Bayes model artifact (907 unigram+bigram features)
├── core/                        # (2,645 lines across 6 files — Pure Python stdlib, zero Qt/AI imports)
│   ├── __init__.py              # Package exports
│   ├── models.py                # Frozen SimSnapshot, ProcessState (RUNNING/READY/BLOCKED), ScenarioMode
│   ├── semaphores.py            # CountingSemaphore (FIFO, OverflowError) & BinaryMutex (PermissionError)
│   ├── pseudocode.py            # 6-step Producer/Consumer pseudocode tables (Safe, Unsynced, Deadlock)
│   ├── engine.py                # RLock-guarded SWRR scheduler, wakeup flags, 2,000-step rewind history
│   └── threaded_verifier.py     # Real Python threading.Thread + threading.Semaphore stress verifier
├── ai/                          # (5,686 lines across 7 files — Pure Python stdlib)
│   ├── __init__.py              # Package exports
│   ├── nb_classifier.py         # Pure-Python Multinomial Naive Bayes (unigram+bigram, Laplace alpha=1.0)
│   ├── command_parser.py        # Clause-splitting multi-intent parser & frozen-snapshot live diagnostics
│   ├── actions.py               # ActionSpec, ViewportCallbacks, clamping, 26 validated handlers
│   ├── knowledge_base.py        # 37 curated OS/project entries + Okapi BM25 retriever
│   ├── ollama_client.py         # Pure-stdlib Ollama / LM Studio client (0.8s probe, compact JSON)
│   └── assistant.py             # Thread-safe two-phase LocalAssistant (NB + KB + diagnostics + Ollama)
├── ui/                          # (7,251 lines across 7 files — PySide6 studio)
│   ├── __init__.py              # Theme exports
│   ├── theme.py                 # Warm Academic Light & Studio Dark palettes + QSS builder
│   ├── canvas_view.py           # Zoomable QGraphicsView canvas, StateKeyHUD, CpuReadyQueueHUD, --/OFF cards
│   ├── chat_panel.py            # Left AI sidebar, NB readout pill, Action Chips, LocalLLMDialog
│   ├── inspector_panel.py       # Code Trace, QPainter Occupancy Sparkline, Click-to-Rewind log, Verifier
│   ├── transport_bar.py         # Playback deck, scrubber, release-committed speed sliders, live summary
│   └── main_window.py           # MainWindow splitters, focus-guarded shortcuts, clean QThread shutdown
└── tests/                       # (1,276 lines across 3 files — 38 automated tests)
    ├── test_engine.py           # 19 tests: semaphore contracts, 320-step invariants, rewind, hazards, threads
    ├── test_ai.py               # 14 tests: compound commands, concept safety, diagnostics, NB, Ollama hooks
    └── test_ui_smoke.py         # 5 tests: full MainWindow flows, sliders, scenario pause, shortcuts, shutdown
```

---

## Setup, Build & Execution

Requires **Python 3.10+** (verified locally on **Python 3.14.3**, **PySide6 6.12.1**, **pytest 9.2.0** on Windows; cross-platform across Windows, macOS, and Linux).

### 1. Install Dependencies
```bash
python -m venv .venv
# Windows (PowerShell): .venv\Scripts\Activate.ps1
# macOS / Linux:        source .venv/bin/activate
pip install -r requirements.txt
```

`requirements.txt` keeps runtime dependencies minimal:
```text
PySide6-Essentials>=6.7.0
pytest>=8.0.0
```

### 2. (Optional) Retrain & Evaluate the Naive Bayes Intent Classifier
A trained `model/nb_model.json` is already included. To re-run the stratified 80/20 evaluation and regenerate the artifact:
```bash
python train_ai.py --dataset data/training_data.json
```

### 3. Launch the Desktop Application
```bash
python main.py
```

Supported CLI flags (`python main.py --help`):
```bash
python main.py --theme dark                     # Start in Studio Dark mode (default: light)
python main.py --scenario deadlock_swap         # Launch directly into Deadlock Demo
python main.py --scenario unsynchronized        # Launch directly into Unsynchronized mode
python main.py --offline                        # Skip localhost Ollama probe on startup
```

### 4. Run the Automated Test Suite
```bash
python -m pytest -v
```

### 5. Optional Local Ollama Upgrade
The assistant works completely offline out of the box. To optionally enable open-weight local LLM explanations alongside the deterministic command parser:
1. Install [Ollama](https://ollama.com).
2. Pull a lightweight model: `ollama pull qwen2.5:1.5b`
3. Click **Local LLM → Detect Local Models** inside the left sidebar.

---

## Verified Example Output

### Deterministic Engine Trace (`Synchronized` & `Deadlock Demo`)
```text
Step 10 | CPU=P1   | Ready=['P2', 'P3']       | Buf=0/6 (in=0,out=0) | e=3 m=0 f=0 | P1 acquired mutex and entered Critical Section
Step 11 | CPU=None | Ready=['P1', 'P3']       | Buf=0/6 (in=0,out=0) | e=3 m=0 f=0 | P2 blocked on wait(mutex) — held by P1
Step 12 | CPU=None | Ready=['P1']             | Buf=0/6 (in=0,out=0) | e=3 m=0 f=0 | P3 blocked on wait(mutex) — held by P1
Step 13 | CPU=P1   | Ready=[]                 | Buf=1/6 (in=1,out=0) | e=3 m=0 f=0 | P1 wrote I01 -> buffer[0] (in=1)
Step 14 | CPU=P1   | Ready=['P2']             | Buf=1/6 (in=1,out=0) | e=3 m=0 f=0 | P1 signal(mutex) -> handed lock to P2
Step 15 | CPU=P1   | Ready=['P2', 'C1']       | Buf=1/6 (in=1,out=0) | e=3 m=0 f=0 | P1 signal(full) -> woke waiting C1
```
In **`deadlock_swap`** mode (default `3P/3C`, capacity `3`), circular wait reliably triggers at **Step 37** (`Buf=3/3 | empty=0 | mutex=0 (holder=P1) | full=0`):
```text
DEADLOCK DETECTED (Circular Wait): P1 holds mutex while blocked on empty=0; waiting consumers require mutex before they can call signal(empty).
```

### Real Python `threading.Thread` + `threading.Semaphore` Verifier
```text
PASSED: 120/120 items conserved across 3P/3C threads (cap=6) in 5.78 ms — races=0, overflows=0, underflows=0, max_cs=1, max_occ=6.
PASSED: 240/240 items conserved across 4P/2C threads (cap=4) in 10.07 ms — races=0, overflows=0, underflows=0, max_cs=1, max_occ=4.
PASSED: 120/120 items conserved across 2P/4C threads (cap=4) in 5.48 ms — races=0, overflows=0, underflows=0, max_cs=1, max_occ=4.
PASSED: 600/600 items conserved across 6P/6C threads (cap=3) in 28.34 ms — races=0, overflows=0, underflows=0, max_cs=1, max_occ=3.
```

### Naive Bayes Training & Automated Test Suite
```text
Dataset size    : 526 samples (26 classes, 907 unigram+bigram features)
80/20 Split     : 422 train / 104 test (seed=42, alpha=1.0)
Train accuracy  : 98.82% (417/422)
Test accuracy   : 85.58% (89/104)
Full-fit acc.   : 98.29% (517/526)

pytest -v       : 38 passed in 19.85s (19 engine + 14 AI/NB + 5 PySide6 UI smoke tests)
```

---

## Known Limitations & Lessons Learned

### Known Limitations
- **Discrete Tick Granularity vs. True Kernel Preemption**: `ConcurrencyEngine` executes one 6-step pseudocode instruction per SWRR tick rather than arbitrary mid-instruction hardware interrupts. This is a deliberate trade-off to guarantee deterministic classroom rewind, while `core/threaded_verifier.py` handles empirical preemptive stress testing on real OS threads.
- **Single Synchronization Problem & FIFO Scheduling**: The studio currently models the Producer–Consumer bounded-buffer problem with strong FIFO semaphore queues and does not yet simulate priority scheduling, priority inheritance, Readers–Writers, Dining Philosophers, or Mesa-style monitor condition variables.
- **Lightweight Classifier Scope**: The offline Multinomial Naive Bayes classifier handles 26 domain-specific intents across 526 training samples (85.58% holdout accuracy); open-ended natural-language generation beyond the curated knowledge base and live telemetry diagnostics requires connecting optional local Ollama.

### Engineering Lessons Learned
- **Blocked → Ready Semantics Matter**: Earlier iterations woke signaled threads directly into execution; introducing explicit `pending_mutex_wake`, `pending_empty_wake`, and `pending_full_wake` flags ensured woken threads return to the Ready Queue (`READY`) until the SWRR scheduler dispatches them, preventing Critical Section teleportation.
- **Splitting Unsynchronized Writes Reveals Real Races**: Atomic single-step writes masked pointer lost updates; splitting unsynchronized Critical Section operations into `slot = in/out` (`cached_slot`) followed by `buffer[slot]` access exposes genuine overwrites, overflows, and underflows.
- **Invariant-Driven Testing Catches Edge Cases**: Enforcing strict `BinaryMutex` ownership (`PermissionError`), `CountingSemaphore` upper bounds (`OverflowError`), safe buffer-shrink refusal, circular-wait mutex-holder checks (preventing false deadlocks on manual pause), and two-phase `QThread` AI execution caught subtle concurrency and GUI threading bugs early.
