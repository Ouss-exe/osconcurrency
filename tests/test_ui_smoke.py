"""End-to-end PySide6 GUI smoke tests and UI regression tests."""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path
from unittest.mock import MagicMock

import pytest
from PySide6.QtCore import QEventLoop, QTimer
from PySide6.QtWidgets import QApplication, QLineEdit

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from core.models import ProcessState, ScenarioMode
from ui.main_window import MainWindow
from ui.transport_bar import TransportBar


def _get_app() -> QApplication:
    app = QApplication.instance()
    if app is None:
        app = QApplication(sys.argv[:1])
    return app


def _pump_events(app: QApplication, duration_ms: int = 80) -> None:
    """Process Qt events for `duration_ms` so layouts, animations, and workers settle."""
    loop = QEventLoop()
    QTimer.singleShot(duration_ms, loop.quit)
    loop.exec()
    app.processEvents()


def _wait_until(app: QApplication, predicate, timeout_s: float = 8.0) -> bool:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        app.processEvents()
        if predicate():
            return True
        time.sleep(0.02)
    app.processEvents()
    return bool(predicate())


def _advance_until_all_three_colors(window: MainWindow, max_steps: int = 240) -> bool:
    """Advance simulation until Green (RUNNING), Yellow (READY), and Red (BLOCKED) coexist."""
    best_step = None
    best_score = -1

    for _ in range(max_steps):
        snap = window.engine.step_forward()
        states = {p.state for p in snap.processes}
        has_cs = any(p.in_critical_section for p in snap.processes)
        occ = snap.metrics.buffer_occupancy

        score = len(states) * 10 + (3 if has_cs else 0) + (2 if 2 <= occ <= snap.buffer_capacity - 1 else 0)
        if score > best_score:
            best_score = score
            best_step = snap.step

        if (
            ProcessState.RUNNING in states
            and ProcessState.READY in states
            and ProcessState.BLOCKED in states
            and has_cs
            and occ >= 2
        ):
            window._refresh_ui(animate=False)
            return True

    if best_step is not None:
        window.engine.seek(best_step)
        window._refresh_ui(animate=False)
    return len({p.state for p in window.engine.current_snapshot().processes}) == 3


def run_ui_smoke_and_capture(screenshot_dir: Path) -> list[Path]:
    """Drive full MainWindow user flows and capture the 3 verification screenshots."""
    app = _get_app()
    screenshot_dir.mkdir(parents=True, exist_ok=True)
    captured: list[Path] = []

    window = MainWindow(
        initial_theme="light",
        initial_scenario=ScenarioMode.SYNCHRONIZED,
        auto_discover_llm=False,
    )
    try:
        window.resize(1440, 860)
        window.show()
        _pump_events(app, 200)

        # ---- Flow 1: Light Mode — Active Synchronized Simulation (Green / Yellow / Red) ----
        found_all_three = _advance_until_all_three_colors(window, max_steps=260)
        if not found_all_three:
            window.engine.add_producer()
            window.engine.set_buffer_capacity(4)
            found_all_three = _advance_until_all_three_colors(window, max_steps=200)
        assert found_all_three, "Could not reach a Synchronized step displaying Green, Yellow, and Red simultaneously"

        snap_light = window.engine.current_snapshot()
        selected_pid = next(
            (p.pid for p in snap_light.processes if p.in_critical_section),
            snap_light.processes[0].pid,
        )
        window.canvas_view.node_selected.emit("process", selected_pid)
        window.open_inspector_tab("code")
        window.canvas_view.fit_all()
        _pump_events(app, 250)

        shot_light = screenshot_dir / "01_light_synchronized.png"
        assert window.grab().save(str(shot_light), "PNG")
        assert shot_light.exists() and shot_light.stat().st_size > 20_000
        captured.append(shot_light)

        # ---- Flow 2: Play, Pause, Rewind, Seek ----
        step_before_play = window.engine.current_step
        window.set_playback_speed(4.0)
        window.play()
        assert _wait_until(
            app,
            lambda: window.engine.current_step > step_before_play,
            timeout_s=3.0,
        ), "Playback timer did not advance simulation"
        window.pause()

        step_after_play = window.engine.current_step
        window.step_backward_n(5)
        assert window.engine.current_step == max(0, step_after_play - 5)
        window.seek_to_step(step_before_play)
        assert window.engine.current_step == step_before_play

        # ---- Flow 3: Unsynchronized Scenario (Race / Overflow / Underflow) ----
        window.set_scenario(ScenarioMode.UNSYNCHRONIZED)
        assert all(sem.disabled for sem in window.engine.current_snapshot().semaphores.values())
        saw_unsync_alert = False
        for _ in range(150):
            snap = window.engine.step_forward()
            hazards = (
                snap.metrics.race_conditions
                + snap.metrics.overflows
                + snap.metrics.underflows
            )
            if snap.alert_banner and hazards > 0:
                saw_unsync_alert = True
                break
        window._refresh_ui(animate=False)
        _pump_events(app, 120)
        m_unsync = window.engine.current_snapshot().metrics
        assert (m_unsync.race_conditions + m_unsync.overflows + m_unsync.underflows) > 0
        assert saw_unsync_alert

        # ---- Flow 4: Dark Mode + Compound AI Command + Zoomed/Focused Buffer ----
        window.set_scenario(ScenarioMode.SYNCHRONIZED)
        window.apply_theme("dark")
        for _ in range(36):
            window.engine.step_forward()
        window._refresh_ui(animate=False)
        window.canvas_view.fit_all()
        _pump_events(app, 150)

        zoom_before = window.canvas_view.get_camera_state()["zoom_percent"]
        p_speed_before = window.engine.current_snapshot().producer_speed
        c_speed_before = window.engine.current_snapshot().consumer_speed

        ai_cmd = "Slow down producers, speed up consumers, and zoom in on the buffer"
        window.chat_panel.send_message(ai_cmd)
        assert _wait_until(
            app,
            lambda: (not window.chat_panel.is_busy()) and len(window.chat_panel.last_action_chips()) >= 2,
            timeout_s=6.0,
        ), f"AI command did not complete with action chips: {window.chat_panel.last_action_chips()}"

        _pump_events(app, 650)

        zoom_after = window.canvas_view.get_camera_state()["zoom_percent"]
        snap_dark = window.engine.current_snapshot()
        assert snap_dark.producer_speed < p_speed_before, "AI command did not slow down producers"
        assert snap_dark.consumer_speed > c_speed_before, "AI command did not speed up consumers"
        assert zoom_after > zoom_before, f"Expected zoom to increase ({zoom_before}% -> {zoom_after}%)"
        assert len(window.chat_panel.last_action_chips()) >= 2

        shot_dark = screenshot_dir / "02_dark_ai_zoomed.png"
        assert window.grab().save(str(shot_dark), "PNG")
        assert shot_dark.exists() and shot_dark.stat().st_size > 20_000
        captured.append(shot_dark)

        # ---- Flow 5: Deadlock Demo Mode (Deadlock Banner + Red Deadlocked Threads + Code Trace) ----
        window.apply_theme("light")
        window.chat_panel.clear_chat()
        window.set_scenario(ScenarioMode.DEADLOCK_SWAP)
        deadlocked = False
        for _ in range(100):
            if window.engine.step_forward().metrics.deadlock_detected:
                deadlocked = True
                break
        assert deadlocked, "Deadlock Demo did not trigger within 100 steps"
        window._refresh_ui(animate=False)
        window.open_inspector_tab("code")
        window.canvas_view.fit_all()

        window.chat_panel.send_message("Why is there a deadlock right now?")
        assert _wait_until(app, lambda: not window.chat_panel.is_busy(), timeout_s=6.0)
        _pump_events(app, 300)

        shot_deadlock = screenshot_dir / "03_deadlock_demo.png"
        assert window.grab().save(str(shot_deadlock), "PNG")
        assert shot_deadlock.exists() and shot_deadlock.stat().st_size > 20_000
        captured.append(shot_deadlock)

        # ---- Flow 6: Node Selection + Real Python threading.Semaphore Verifier ----
        window.canvas_view.node_selected.emit("semaphore", "mutex")
        window.canvas_view.node_selected.emit("buffer", "buffer")
        _pump_events(app, 80)

        window.open_inspector_tab("verifier")
        window.inspector_panel._on_run_verifier()
        assert _wait_until(
            app,
            lambda: "PASSED" in window.inspector_panel.lbl_verifier_status.text(),
            timeout_s=10.0,
        ), f"Real-thread verifier failed: {window.inspector_panel.lbl_verifier_status.text()}"
        _pump_events(app, 80)

        return captured
    finally:
        window.close()
        _pump_events(app, 100)


def test_main_window_full_user_flows_and_screenshots(tmp_path: Path) -> None:
    env_dir = os.environ.get("OS_CONCURRENCY_SCREENSHOT_DIR", "").strip()
    out_dir = Path(env_dir) if env_dir else (tmp_path / "screenshots")
    paths = run_ui_smoke_and_capture(out_dir)
    assert len(paths) == 3
    for path in paths:
        assert path.exists() and path.stat().st_size > 20_000


def test_transport_bar_slider_drag_emits_only_on_release() -> None:
    _get_app()
    bar = TransportBar()
    prod_emitted: list[float] = []
    cons_emitted: list[float] = []
    bar.producer_speed_changed.connect(prod_emitted.append)
    bar.consumer_speed_changed.connect(cons_emitted.append)

    try:
        # Simulate dragging producer slider across multiple values
        bar.slider_prod.sliderPressed.emit()
        bar.slider_prod.setValue(16)
        bar.slider_prod.setValue(24)
        assert prod_emitted == [], f"Unexpected mid-drag emissions: {prod_emitted}"
        assert bar.lbl_prod_val.text() == "2.4x"

        bar.slider_prod.sliderReleased.emit()
        assert prod_emitted == [pytest.approx(2.4)]

        # Simulate dragging consumer slider across multiple values
        bar.slider_cons.sliderPressed.emit()
        bar.slider_cons.setValue(7)
        bar.slider_cons.setValue(18)
        assert cons_emitted == [], f"Unexpected mid-drag emissions: {cons_emitted}"
        assert bar.lbl_cons_val.text() == "1.8x"

        bar.slider_cons.sliderReleased.emit()
        assert cons_emitted == [pytest.approx(1.8)]
    finally:
        bar.close()


def test_main_window_set_scenario_pauses_playback_timer() -> None:
    app = _get_app()
    window = MainWindow(
        initial_theme="light",
        initial_scenario=ScenarioMode.SYNCHRONIZED,
        auto_discover_llm=False,
    )
    try:
        window.show()
        _pump_events(app, 60)

        window.play()
        assert window._playing is True
        assert window._timer.isActive() is True

        window.set_scenario(ScenarioMode.DEADLOCK_SWAP)
        assert window._playing is False
        assert window._timer.isActive() is False
        assert window.engine.current_snapshot().scenario == ScenarioMode.DEADLOCK_SWAP
        assert window.combo_scenario.currentData() == ScenarioMode.DEADLOCK_SWAP

        # Also verify AI-driven scenario switch pauses active playback
        window.play()
        assert window._timer.isActive() is True
        window.assistant.ask("switch to unsynchronized mode")
        assert window._playing is False
        assert window._timer.isActive() is False
        assert window.engine.current_snapshot().scenario == ScenarioMode.UNSYNCHRONIZED
    finally:
        window.close()
        _pump_events(app, 60)


def test_global_shortcuts_ignored_on_inputs_sliders_combos_and_spinboxes() -> None:
    app = _get_app()
    window = MainWindow(
        initial_theme="light",
        initial_scenario=ScenarioMode.SYNCHRONIZED,
        auto_discover_llm=False,
    )
    try:
        window.show()
        window.step_forward_n(2)
        _pump_events(app, 80)

        line_edit = QLineEdit(window)
        line_edit.show()

        guarded_widgets = [
            window.chat_panel.input_edit,
            window.transport_bar.slider_prod,
            window.combo_scenario,
            window.inspector_panel.spin_items,
            line_edit,
        ]

        for widget in guarded_widgets:
            widget.setFocus()
            _pump_events(app, 20)
            assert app.focusWidget() is widget, f"Failed to focus {type(widget).__name__}"
            assert window._focus_in_text_input() is True

            step_before = window.engine.current_step
            playing_before = window._playing
            window._shortcut_toggle_play()
            window._shortcut_step_forward()
            window._shortcut_step_back()
            assert window._playing == playing_before
            assert window.engine.current_step == step_before

        # When canvas has focus, shortcuts should execute normally
        window.canvas_view.setFocus()
        _pump_events(app, 20)
        assert window._focus_in_text_input() is False
        step_before = window.engine.current_step
        window._shortcut_step_forward()
        assert window.engine.current_step == step_before + 1
    finally:
        window.close()
        _pump_events(app, 60)


def test_main_window_close_event_calls_inspector_shutdown_cleanly() -> None:
    app = _get_app()
    window = MainWindow(
        initial_theme="light",
        initial_scenario=ScenarioMode.SYNCHRONIZED,
        auto_discover_llm=False,
    )
    try:
        window.show()
        _pump_events(app, 60)
        window.open_inspector_tab("verifier")
        window.inspector_panel._on_run_verifier()

        spy_shutdown = MagicMock(wraps=window.inspector_panel.shutdown)
        window.inspector_panel.shutdown = spy_shutdown  # type: ignore[method-assign]

        window.close()
        _pump_events(app, 80)

        assert spy_shutdown.call_count == 1
        worker = window.inspector_panel._verifier_worker
        assert worker is None or not worker.isRunning()
    finally:
        window.close()
        _pump_events(app, 60)


if __name__ == "__main__":
    default_out = Path(
        os.environ.get(
            "OS_CONCURRENCY_SCREENSHOT_DIR",
            str(PROJECT_ROOT / "screenshots"),
        )
    )
    created = run_ui_smoke_and_capture(default_out)
    for p in created:
        print(f"Captured: {p} ({p.stat().st_size} bytes)")
