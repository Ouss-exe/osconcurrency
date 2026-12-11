"""Typed action specifications, viewport callbacks, and validated action executor.

Every simulation or UI change triggered by the local AI assistant flows through
`ActionSpec` -> `ActionExecutor` -> `ActionResult`, ensuring strict parameter
validation, range clamping, clean human-readable action chips, and safe
execution on the Qt main thread.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Callable, Optional

from core.models import ProcessRole, SCENARIO_LABELS, ScenarioMode

if TYPE_CHECKING:
    from core.engine import ConcurrencyEngine


# ---------------------------------------------------------------------------
# Public Contracts & Constants
# ---------------------------------------------------------------------------

MIN_THREAD_SPEED = 0.2
MAX_THREAD_SPEED = 3.0
MIN_PLAYBACK_SPEED = 0.25
MAX_PLAYBACK_SPEED = 4.0
MIN_BUFFER_CAPACITY = 2
MAX_BUFFER_CAPACITY = 12
MIN_ZOOM_PERCENT = 40.0
MAX_ZOOM_PERCENT = 250.0
MAX_STEP_BATCH = 50
MAX_PROCESS_DELTA = 5

SUPPORTED_ACTIONS: frozenset[str] = frozenset(
    {
        # Playback
        "play",
        "pause",
        "step_forward",
        "step_backward",
        "seek",
        "reset",
        "set_playback_speed",
        # Simulation configuration
        "set_producer_speed",
        "set_consumer_speed",
        "set_process_speed",
        "pause_process",
        "resume_process",
        "add_producer",
        "remove_producer",
        "add_consumer",
        "remove_consumer",
        "set_buffer_capacity",
        "set_scenario",
        # Visualization & camera
        "zoom_in",
        "zoom_out",
        "set_zoom",
        "fit_view",
        "focus_target",
        "highlight_target",
        "set_theme",
        "open_inspector",
    }
)

# Normalize common synonyms that a local LLM might emit in <<<ACTIONS>>>.
_ACTION_ALIASES: dict[str, str] = {
    "resume": "play",
    "start": "play",
    "stop": "pause",
    "step": "step_forward",
    "next": "step_forward",
    "rewind": "step_backward",
    "step_back": "step_backward",
    "jump": "seek",
    "restart": "reset",
    "playback_speed": "set_playback_speed",
    "producer_speed": "set_producer_speed",
    "consumer_speed": "set_consumer_speed",
    "process_speed": "set_process_speed",
    "buffer_capacity": "set_buffer_capacity",
    "set_buffer_size": "set_buffer_capacity",
    "scenario": "set_scenario",
    "switch_scenario": "set_scenario",
    "fit": "fit_view",
    "fit_all": "fit_view",
    "reset_zoom": "fit_view",
    "focus": "focus_target",
    "highlight": "highlight_target",
    "theme": "set_theme",
    "inspector": "open_inspector",
    "open_inspector_tab": "open_inspector",
}

_STATIC_TARGET_ALIASES: dict[str, str] = {
    "buffer": "buffer",
    "shared buffer": "buffer",
    "bounded buffer": "buffer",
    "ring buffer": "buffer",
    "slots": "buffer",
    "queue": "buffer",
    "semaphores": "semaphores",
    "semaphore": "semaphores",
    "semaphore bank": "semaphores",
    "semaphore unit": "semaphores",
    "semaphore control unit": "semaphores",
    "critical section": "critical_section",
    "critical_section": "critical_section",
    "cs": "critical_section",
    "mutual exclusion bay": "critical_section",
    "producers": "producers",
    "producer": "producers",
    "producer column": "producers",
    "consumers": "consumers",
    "consumer": "consumers",
    "consumer column": "consumers",
    "empty": "empty",
    "empty semaphore": "empty",
    "full": "full",
    "full semaphore": "full",
    "mutex": "mutex",
    "mutex lock": "mutex",
    "lock": "mutex",
    "all": "all",
    "overview": "all",
    "everything": "all",
    "scene": "all",
}

_TARGET_LABELS: dict[str, str] = {
    "buffer": "Shared Buffer",
    "semaphores": "Semaphore Control Unit",
    "critical_section": "Critical Section",
    "producers": "Producers",
    "consumers": "Consumers",
    "empty": "empty Semaphore",
    "full": "full Semaphore",
    "mutex": "mutex Lock",
    "all": "Full Canvas",
}

_SCENARIO_ALIASES: dict[str, ScenarioMode] = {
    "synchronized": ScenarioMode.SYNCHRONIZED,
    "sync": ScenarioMode.SYNCHRONIZED,
    "safe": ScenarioMode.SYNCHRONIZED,
    "normal": ScenarioMode.SYNCHRONIZED,
    "balanced": ScenarioMode.SYNCHRONIZED,
    "default": ScenarioMode.SYNCHRONIZED,
    "producer_heavy": ScenarioMode.PRODUCER_HEAVY,
    "producer heavy": ScenarioMode.PRODUCER_HEAVY,
    "fast_producers": ScenarioMode.PRODUCER_HEAVY,
    "fast producers": ScenarioMode.PRODUCER_HEAVY,
    "overflow": ScenarioMode.PRODUCER_HEAVY,
    "overflow_protection": ScenarioMode.PRODUCER_HEAVY,
    "consumer_heavy": ScenarioMode.CONSUMER_HEAVY,
    "consumer heavy": ScenarioMode.CONSUMER_HEAVY,
    "fast_consumers": ScenarioMode.CONSUMER_HEAVY,
    "fast consumers": ScenarioMode.CONSUMER_HEAVY,
    "underflow": ScenarioMode.CONSUMER_HEAVY,
    "underflow_protection": ScenarioMode.CONSUMER_HEAVY,
    "unsynchronized": ScenarioMode.UNSYNCHRONIZED,
    "unsync": ScenarioMode.UNSYNCHRONIZED,
    "unsafe": ScenarioMode.UNSYNCHRONIZED,
    "race": ScenarioMode.UNSYNCHRONIZED,
    "race_condition": ScenarioMode.UNSYNCHRONIZED,
    "no_locks": ScenarioMode.UNSYNCHRONIZED,
    "deadlock_swap": ScenarioMode.DEADLOCK_SWAP,
    "deadlock": ScenarioMode.DEADLOCK_SWAP,
    "swap": ScenarioMode.DEADLOCK_SWAP,
    "swapped": ScenarioMode.DEADLOCK_SWAP,
    "wait_swap": ScenarioMode.DEADLOCK_SWAP,
}

_INSPECTOR_TAB_ALIASES: dict[str, tuple[str, str]] = {
    "code": ("code", "Live Code Trace"),
    "pseudocode": ("code", "Live Code Trace"),
    "trace": ("code", "Live Code Trace"),
    "events": ("events", "Timeline & Metrics"),
    "event": ("events", "Timeline & Metrics"),
    "timeline": ("events", "Timeline & Metrics"),
    "metrics": ("events", "Timeline & Metrics"),
    "log": ("events", "Timeline & Metrics"),
    "verifier": ("verifier", "Real Threads Verifier"),
    "threads": ("verifier", "Real Threads Verifier"),
    "real_threads": ("verifier", "Real Threads Verifier"),
    "stress": ("verifier", "Real Threads Verifier"),
}

_PID_RE = re.compile(r"^(?:p|producer\s*#?)([1-6])$|^(?:c|consumer\s*#?)([1-6])$", re.I)


@dataclass
class ViewportCallbacks:
    """Optional UI hooks wired by MainWindow (or mocked in unit tests)."""

    play: Optional[Callable[[], Any]] = None
    pause: Optional[Callable[[], Any]] = None
    step_forward: Optional[Callable[[int], Any]] = None
    step_backward: Optional[Callable[[int], Any]] = None
    seek: Optional[Callable[[int], Any]] = None
    reset: Optional[Callable[[], Any]] = None
    set_playback_speed: Optional[Callable[[float], Any]] = None
    zoom_in: Optional[Callable[[], Any]] = None
    zoom_out: Optional[Callable[[], Any]] = None
    set_zoom: Optional[Callable[[float], Any]] = None
    fit_all: Optional[Callable[[], Any]] = None
    focus_target: Optional[Callable[[str], Any]] = None
    highlight_target: Optional[Callable[[str], Any]] = None
    set_theme: Optional[Callable[[str], Any]] = None
    open_inspector_tab: Optional[Callable[[str], Any]] = None
    set_scenario: Optional[Callable[[ScenarioMode], Any]] = None


@dataclass
class ActionSpec:
    """Declarative request to mutate simulation state or control the viewport."""

    action: str
    params: dict[str, Any] = field(default_factory=dict)


@dataclass
class ActionResult:
    """Execution outcome rendered as a crisp chip in the AI chat panel."""

    action: str
    ok: bool
    summary: str


# ---------------------------------------------------------------------------
# Normalization & Clamping Helpers
# ---------------------------------------------------------------------------


def clamp_float(value: float, lo: float, hi: float) -> float:
    """Clamp a floating-point parameter cleanly to [lo, hi]."""
    return round(max(lo, min(hi, float(value))), 2)


def clamp_int(value: int, lo: int, hi: int) -> int:
    """Clamp an integer parameter cleanly to [lo, hi]."""
    return max(lo, min(hi, int(value)))


def normalize_action_name(name: str) -> Optional[str]:
    """Resolve an action name or LLM alias into a canonical supported action."""
    cleaned = str(name or "").strip().lower().replace("-", "_").replace(" ", "_")
    cleaned = _ACTION_ALIASES.get(cleaned, cleaned)
    return cleaned if cleaned in SUPPORTED_ACTIONS else None


def normalize_pid(raw: Any) -> Optional[str]:
    """Normalize 'p1', 'Producer 2', 'consumer 3' into 'P1', 'P2', 'C3'."""
    if raw is None:
        return None
    text = str(raw).strip()
    m = _PID_RE.match(text)
    if not m:
        return None
    if m.group(1):
        return f"P{m.group(1)}"
    return f"C{m.group(2)}"


def normalize_target(raw: Any) -> Optional[str]:
    """Normalize a camera focus or highlight target name."""
    if raw is None:
        return None
    text = re.sub(r"\s+", " ", str(raw).strip())
    pid = normalize_pid(text)
    if pid is not None:
        return pid
    lowered = text.lower().strip(" .!?,;:")
    lowered = re.sub(r"^(?:the|on|to)\s+", "", lowered)
    return _STATIC_TARGET_ALIASES.get(lowered)


def friendly_target_name(target: str) -> str:
    """Return a clean human-readable display name for a canvas target."""
    if target in _TARGET_LABELS:
        return _TARGET_LABELS[target]
    if len(target) == 2 and target[0] == "P" and target[1].isdigit():
        return f"Producer {target[1]} ({target})"
    if len(target) == 2 and target[0] == "C" and target[1].isdigit():
        return f"Consumer {target[1]} ({target})"
    return target


def normalize_scenario(raw: Any) -> Optional[ScenarioMode]:
    """Normalize a scenario enum or string alias into a ScenarioMode."""
    if isinstance(raw, ScenarioMode):
        return raw
    if raw is None:
        return None
    key = str(raw).strip().lower().replace("-", "_")
    if key in _SCENARIO_ALIASES:
        return _SCENARIO_ALIASES[key]
    key_spaces = key.replace("_", " ")
    if key_spaces in _SCENARIO_ALIASES:
        return _SCENARIO_ALIASES[key_spaces]
    for mode in ScenarioMode:
        if key == mode.value or key == mode.name.lower():
            return mode
    return None


def _compute_adjusted_speed(current: float, params: dict[str, Any]) -> float:
    """Compute a clamped target speed from absolute, delta, or relative params."""
    if "speed" in params and params["speed"] is not None:
        try:
            return clamp_float(float(params["speed"]), MIN_THREAD_SPEED, MAX_THREAD_SPEED)
        except (TypeError, ValueError):
            pass

    if "delta" in params and params["delta"] is not None:
        try:
            return clamp_float(
                current + float(params["delta"]), MIN_THREAD_SPEED, MAX_THREAD_SPEED
            )
        except (TypeError, ValueError):
            pass

    relative = str(params.get("relative", "")).strip().lower()
    if relative in {"slower", "slow", "decrease", "down", "lower"}:
        # 1.0x -> 0.5x, 2.0x -> 1.0x, 0.5x -> 0.2x
        candidate = min(current - 0.3, current * 0.5)
        return clamp_float(candidate, MIN_THREAD_SPEED, MAX_THREAD_SPEED)
    if relative in {"faster", "fast", "increase", "up", "higher"}:
        # 1.0x -> 1.5x, 0.5x -> 0.9x, 1.5x -> 2.25x
        candidate = max(current + 0.4, current * 1.5)
        return clamp_float(candidate, MIN_THREAD_SPEED, MAX_THREAD_SPEED)

    return clamp_float(current, MIN_THREAD_SPEED, MAX_THREAD_SPEED)


def _format_speed(speed: float) -> str:
    """Format speed cleanly as e.g. '0.5x', '1.5x', '2x'."""
    if abs(speed - round(speed)) < 1e-6:
        return f"{speed:.1f}x"
    return f"{speed:.2g}x"


# ---------------------------------------------------------------------------
# Action Executor
# ---------------------------------------------------------------------------


class ActionExecutor:
    """Validates and executes ActionSpec lists against engine + viewport."""

    def __init__(
        self,
        engine: ConcurrencyEngine,
        viewport: Optional[ViewportCallbacks] = None,
    ) -> None:
        self.engine = engine
        self.viewport = viewport

    def set_viewport(self, viewport: Optional[ViewportCallbacks]) -> None:
        """Attach or replace the GUI viewport callback bundle."""
        self.viewport = viewport

    def execute_all(self, actions: list[ActionSpec]) -> list[ActionResult]:
        """Execute a sequence of ActionSpecs and return ordered ActionResults."""
        results: list[ActionResult] = []
        for spec in actions:
            results.append(self.execute_one(spec))
        return results

    def execute_one(self, spec: ActionSpec) -> ActionResult:
        """Validate and execute one ActionSpec safely."""
        canonical = normalize_action_name(spec.action)
        if canonical is None:
            return ActionResult(
                action=str(spec.action),
                ok=False,
                summary=f"Unsupported action '{spec.action}'",
            )

        params = spec.params if isinstance(spec.params, dict) else {}
        handler = getattr(self, f"_exec_{canonical}", None)
        if handler is None:
            return ActionResult(
                action=canonical,
                ok=False,
                summary=f"No handler registered for '{canonical}'",
            )

        try:
            return handler(params)
        except Exception as exc:  # pragma: no cover - defensive guard
            return ActionResult(
                action=canonical,
                ok=False,
                summary=f"Failed {canonical}: {exc}",
            )

    # ---------------- Playback Handlers ----------------

    def _exec_play(self, _params: dict[str, Any]) -> ActionResult:
        if self.viewport and self.viewport.play:
            self.viewport.play()
            return ActionResult("play", True, "Simulation playing")
        # Headless fallback: advance 1 step so callers observe progress
        snap = self.engine.step_forward()
        return ActionResult("play", True, f"Stepped forward (step {snap.step})")

    def _exec_pause(self, _params: dict[str, Any]) -> ActionResult:
        if self.viewport and self.viewport.pause:
            self.viewport.pause()
        return ActionResult(
            "pause", True, f"Simulation paused at step {self.engine.current_step}"
        )

    def _exec_step_forward(self, params: dict[str, Any]) -> ActionResult:
        try:
            steps = clamp_int(int(params.get("steps", 1)), 1, MAX_STEP_BATCH)
        except (TypeError, ValueError):
            steps = 1

        before = self.engine.current_step
        if self.viewport and self.viewport.step_forward:
            self.viewport.step_forward(steps)
        # If viewport is None or a passive test mock that doesn't mutate engine,
        # advance the engine directly while avoiding double-stepping real GUI.
        if self.engine.current_step == before:
            for _ in range(steps):
                self.engine.step_forward()

        now = self.engine.current_step
        delta = max(0, now - before)
        noun = "step" if delta == 1 else "steps"
        return ActionResult(
            "step_forward", True, f"Stepped forward {delta} {noun} (now at step {now})"
        )

    def _exec_step_backward(self, params: dict[str, Any]) -> ActionResult:
        try:
            steps = clamp_int(int(params.get("steps", 1)), 1, MAX_STEP_BATCH)
        except (TypeError, ValueError):
            steps = 1

        before = self.engine.current_step
        if before == 0:
            if self.viewport and self.viewport.step_backward:
                self.viewport.step_backward(steps)
            return ActionResult("step_backward", True, "Already at step 0")

        if self.viewport and self.viewport.step_backward:
            self.viewport.step_backward(steps)
        if self.engine.current_step == before:
            self.engine.step_backward(steps)

        now = self.engine.current_step
        actual = max(0, before - now)
        noun = "step" if actual == 1 else "steps"
        return ActionResult(
            "step_backward", True, f"Rewound {actual} {noun} (now at step {now})"
        )

    def _exec_seek(self, params: dict[str, Any]) -> ActionResult:
        try:
            requested = int(params.get("step", 0))
        except (TypeError, ValueError):
            return ActionResult("seek", False, "Invalid target step number")

        target = clamp_int(requested, 0, max(0, self.engine.total_steps))
        if self.viewport and self.viewport.seek:
            self.viewport.seek(target)
        if self.engine.current_step != target:
            self.engine.seek(target)

        return ActionResult("seek", True, f"Jumped to step {self.engine.current_step}")

    def _exec_reset(self, _params: dict[str, Any]) -> ActionResult:
        before_step = self.engine.current_step
        before_total = self.engine.total_steps
        if self.viewport and self.viewport.reset:
            self.viewport.reset()
        if self.engine.current_step != 0 or (
            before_total > 0 and self.engine.total_steps == before_total
        ):
            self.engine.reset()
        elif before_step == 0 and before_total == 0:
            self.engine.reset()
        return ActionResult("reset", True, "Simulation reset to step 0")

    def _exec_set_playback_speed(self, params: dict[str, Any]) -> ActionResult:
        raw_mult = params.get("multiplier", params.get("speed", 1.0))
        try:
            mult = clamp_float(float(raw_mult), MIN_PLAYBACK_SPEED, MAX_PLAYBACK_SPEED)
        except (TypeError, ValueError):
            return ActionResult("set_playback_speed", False, "Invalid playback speed")

        if self.viewport and self.viewport.set_playback_speed:
            self.viewport.set_playback_speed(mult)
        return ActionResult(
            "set_playback_speed", True, f"Playback speed → {_format_speed(mult)}"
        )

    # ---------------- Simulation Parameter Handlers ----------------

    def _exec_set_producer_speed(self, params: dict[str, Any]) -> ActionResult:
        snap = self.engine.current_snapshot()
        target = _compute_adjusted_speed(snap.producer_speed, params)
        updated = self.engine.set_producer_speed(target)
        return ActionResult(
            "set_producer_speed",
            True,
            f"Producer speed → {_format_speed(updated.producer_speed)}",
        )

    def _exec_set_consumer_speed(self, params: dict[str, Any]) -> ActionResult:
        snap = self.engine.current_snapshot()
        target = _compute_adjusted_speed(snap.consumer_speed, params)
        updated = self.engine.set_consumer_speed(target)
        return ActionResult(
            "set_consumer_speed",
            True,
            f"Consumer speed → {_format_speed(updated.consumer_speed)}",
        )

    def _exec_set_process_speed(self, params: dict[str, Any]) -> ActionResult:
        pid = normalize_pid(params.get("pid"))
        if pid is None:
            return ActionResult("set_process_speed", False, "Unknown process ID")
        proc = self.engine.get_process(pid)
        if proc is None:
            return ActionResult("set_process_speed", False, f"Process {pid} not found")
        target = _compute_adjusted_speed(proc.speed, params)
        self.engine.set_process_speed(pid, target)
        updated = self.engine.get_process(pid)
        shown = updated.speed if updated is not None else target
        return ActionResult(
            "set_process_speed", True, f"{pid} speed → {_format_speed(shown)}"
        )

    def _exec_pause_process(self, params: dict[str, Any]) -> ActionResult:
        pid = normalize_pid(params.get("pid"))
        if pid is None:
            return ActionResult("pause_process", False, "Unknown process ID")
        if self.engine.get_process(pid) is None:
            return ActionResult("pause_process", False, f"Process {pid} not found")
        self.engine.set_process_paused(pid, True)
        return ActionResult("pause_process", True, f"Paused {friendly_target_name(pid)}")

    def _exec_resume_process(self, params: dict[str, Any]) -> ActionResult:
        pid = normalize_pid(params.get("pid"))
        if pid is None:
            return ActionResult("resume_process", False, "Unknown process ID")
        if self.engine.get_process(pid) is None:
            return ActionResult("resume_process", False, f"Process {pid} not found")
        self.engine.set_process_paused(pid, False)
        return ActionResult(
            "resume_process", True, f"Resumed {friendly_target_name(pid)}"
        )

    def _exec_add_producer(self, params: dict[str, Any]) -> ActionResult:
        try:
            count = clamp_int(int(params.get("count", 1)), 1, MAX_PROCESS_DELTA)
        except (TypeError, ValueError):
            count = 1
        before = self._count_role(ProcessRole.PRODUCER)
        for _ in range(count):
            self.engine.add_producer()
        after = self._count_role(ProcessRole.PRODUCER)
        added = after - before
        if added <= 0:
            return ActionResult(
                "add_producer", False, f"Already at maximum producers ({after})"
            )
        noun = "producer" if added == 1 else "producers"
        return ActionResult(
            "add_producer", True, f"Added {added} {noun} (now {after})"
        )

    def _exec_remove_producer(self, params: dict[str, Any]) -> ActionResult:
        try:
            count = clamp_int(int(params.get("count", 1)), 1, MAX_PROCESS_DELTA)
        except (TypeError, ValueError):
            count = 1
        before = self._count_role(ProcessRole.PRODUCER)
        for _ in range(count):
            self.engine.remove_producer()
        after = self._count_role(ProcessRole.PRODUCER)
        removed = before - after
        if removed <= 0:
            return ActionResult(
                "remove_producer", False, f"Already at minimum producers ({after})"
            )
        noun = "producer" if removed == 1 else "producers"
        return ActionResult(
            "remove_producer", True, f"Removed {removed} {noun} (now {after})"
        )

    def _exec_add_consumer(self, params: dict[str, Any]) -> ActionResult:
        try:
            count = clamp_int(int(params.get("count", 1)), 1, MAX_PROCESS_DELTA)
        except (TypeError, ValueError):
            count = 1
        before = self._count_role(ProcessRole.CONSUMER)
        for _ in range(count):
            self.engine.add_consumer()
        after = self._count_role(ProcessRole.CONSUMER)
        added = after - before
        if added <= 0:
            return ActionResult(
                "add_consumer", False, f"Already at maximum consumers ({after})"
            )
        noun = "consumer" if added == 1 else "consumers"
        return ActionResult(
            "add_consumer", True, f"Added {added} {noun} (now {after})"
        )

    def _exec_remove_consumer(self, params: dict[str, Any]) -> ActionResult:
        try:
            count = clamp_int(int(params.get("count", 1)), 1, MAX_PROCESS_DELTA)
        except (TypeError, ValueError):
            count = 1
        before = self._count_role(ProcessRole.CONSUMER)
        for _ in range(count):
            self.engine.remove_consumer()
        after = self._count_role(ProcessRole.CONSUMER)
        removed = before - after
        if removed <= 0:
            return ActionResult(
                "remove_consumer", False, f"Already at minimum consumers ({after})"
            )
        noun = "consumer" if removed == 1 else "consumers"
        return ActionResult(
            "remove_consumer", True, f"Removed {removed} {noun} (now {after})"
        )

    def _exec_set_buffer_capacity(self, params: dict[str, Any]) -> ActionResult:
        raw_cap = params.get("capacity", params.get("size"))
        try:
            cap = clamp_int(int(raw_cap), MIN_BUFFER_CAPACITY, MAX_BUFFER_CAPACITY)
        except (TypeError, ValueError):
            return ActionResult("set_buffer_capacity", False, "Invalid buffer capacity")
        updated = self.engine.set_buffer_capacity(cap)
        return ActionResult(
            "set_buffer_capacity",
            True,
            f"Buffer capacity → {updated.buffer_capacity} slots",
        )

    def _exec_set_scenario(self, params: dict[str, Any]) -> ActionResult:
        mode = normalize_scenario(params.get("scenario", params.get("mode")))
        if mode is None:
            return ActionResult("set_scenario", False, "Unknown simulation scenario")
        if self.viewport and self.viewport.set_scenario:
            self.viewport.set_scenario(mode)
            if self.engine.current_snapshot().scenario != mode:
                self.engine.set_scenario(mode)
        else:
            if self.viewport and self.viewport.pause:
                self.viewport.pause()
            self.engine.set_scenario(mode)
        label = SCENARIO_LABELS.get(mode, mode.value)
        return ActionResult("set_scenario", True, f"Scenario → {label}")

    # ---------------- Visualization & Camera Handlers ----------------

    def _exec_zoom_in(self, params: dict[str, Any]) -> ActionResult:
        try:
            steps = clamp_int(int(params.get("steps", 1)), 1, 5)
        except (TypeError, ValueError):
            steps = 1
        if not self.viewport or not self.viewport.zoom_in:
            return ActionResult("zoom_in", False, "Canvas zoom unavailable")
        for _ in range(steps):
            self.viewport.zoom_in()
        suffix = f" ({steps}x)" if steps > 1 else ""
        return ActionResult("zoom_in", True, f"Zoomed in{suffix}")

    def _exec_zoom_out(self, params: dict[str, Any]) -> ActionResult:
        try:
            steps = clamp_int(int(params.get("steps", 1)), 1, 5)
        except (TypeError, ValueError):
            steps = 1
        if not self.viewport or not self.viewport.zoom_out:
            return ActionResult("zoom_out", False, "Canvas zoom unavailable")
        for _ in range(steps):
            self.viewport.zoom_out()
        suffix = f" ({steps}x)" if steps > 1 else ""
        return ActionResult("zoom_out", True, f"Zoomed out{suffix}")

    def _exec_set_zoom(self, params: dict[str, Any]) -> ActionResult:
        try:
            pct = clamp_float(
                float(params.get("percent", 100.0)), MIN_ZOOM_PERCENT, MAX_ZOOM_PERCENT
            )
        except (TypeError, ValueError):
            return ActionResult("set_zoom", False, "Invalid zoom percentage")
        if not self.viewport or not self.viewport.set_zoom:
            return ActionResult("set_zoom", False, "Canvas zoom unavailable")
        self.viewport.set_zoom(pct)
        return ActionResult("set_zoom", True, f"Canvas zoom → {int(round(pct))}%")

    def _exec_fit_view(self, _params: dict[str, Any]) -> ActionResult:
        if not self.viewport or not self.viewport.fit_all:
            return ActionResult("fit_view", False, "Canvas fit unavailable")
        self.viewport.fit_all()
        return ActionResult("fit_view", True, "Reset canvas to Fit All")

    def _exec_focus_target(self, params: dict[str, Any]) -> ActionResult:
        target = normalize_target(params.get("target"))
        if target is None:
            return ActionResult("focus_target", False, "Unknown focus target")

        if target == "all":
            if self.viewport and self.viewport.fit_all:
                self.viewport.fit_all()
                return ActionResult("focus_target", True, "Reset canvas to Fit All")

        # Validate process PIDs against live simulation processes if applicable.
        if (
            len(target) == 2
            and target[0] in ("P", "C")
            and target[1].isdigit()
            and self.engine.get_process(target) is None
        ):
            return ActionResult(
                "focus_target",
                False,
                f"Process {target} is not active in the current simulation",
            )

        zoom_requested = bool(params.get("zoom", False))
        label = friendly_target_name(target)
        if self.viewport and self.viewport.focus_target:
            ok = self.viewport.focus_target(target)
            if ok is False:
                return ActionResult("focus_target", False, f"Could not focus on {label}")
            verb = "Zoomed in on" if zoom_requested else "Focused on"
            return ActionResult("focus_target", True, f"{verb} {label}")

        if zoom_requested and self.viewport and self.viewport.zoom_in:
            self.viewport.zoom_in()
            return ActionResult("focus_target", True, f"Zoomed in on {label}")

        return ActionResult("focus_target", False, "Canvas focus unavailable")

    def _exec_highlight_target(self, params: dict[str, Any]) -> ActionResult:
        target = normalize_target(params.get("target"))
        if target is None:
            return ActionResult("highlight_target", False, "Unknown highlight target")
        label = friendly_target_name(target)
        if self.viewport and self.viewport.highlight_target:
            ok = self.viewport.highlight_target(target)
            if ok is False:
                return ActionResult(
                    "highlight_target", False, f"Could not highlight {label}"
                )
            return ActionResult("highlight_target", True, f"Highlighted {label}")
        return ActionResult("highlight_target", False, "Canvas highlight unavailable")

    def _exec_set_theme(self, params: dict[str, Any]) -> ActionResult:
        mode = str(params.get("mode", "")).strip().lower()
        if mode not in {"light", "dark"}:
            return ActionResult("set_theme", False, "Theme must be 'light' or 'dark'")
        if not self.viewport or not self.viewport.set_theme:
            return ActionResult("set_theme", False, "Theme toggle unavailable")
        self.viewport.set_theme(mode)
        return ActionResult("set_theme", True, f"Theme → {mode.title()} Mode")

    def _exec_open_inspector(self, params: dict[str, Any]) -> ActionResult:
        raw_tab = str(params.get("tab", "")).strip().lower()
        resolved = _INSPECTOR_TAB_ALIASES.get(raw_tab)
        if resolved is None:
            return ActionResult("open_inspector", False, "Unknown inspector tab")
        tab_key, tab_label = resolved
        if not self.viewport or not self.viewport.open_inspector_tab:
            return ActionResult("open_inspector", False, "Inspector panel unavailable")
        self.viewport.open_inspector_tab(tab_key)
        return ActionResult("open_inspector", True, f"Opened {tab_label}")

    # ---------------- Internal Helpers ----------------

    def _count_role(self, role: ProcessRole) -> int:
        snap = self.engine.current_snapshot()
        return sum(1 for p in snap.processes if p.role == role)
