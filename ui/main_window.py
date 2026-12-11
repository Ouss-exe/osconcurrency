"""Main desktop studio window assembling Chat Sidebar, Toolbar, Canvas, Inspector, and Transport Bar."""

from __future__ import annotations

from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QKeySequence, QShortcut
from PySide6.QtWidgets import (
    QAbstractSlider,
    QAbstractSpinBox,
    QApplication,
    QComboBox,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMainWindow,
    QPlainTextEdit,
    QPushButton,
    QSplitter,
    QVBoxLayout,
    QWidget,
)

from ai.actions import ViewportCallbacks
from ai.assistant import LocalAssistant
from core.engine import ConcurrencyEngine
from core.models import ProcessRole, SCENARIO_DESCRIPTIONS, SCENARIO_LABELS, ScenarioMode
from ui.canvas_view import ConcurrencyCanvasView
from ui.chat_panel import ChatPanel
from ui.inspector_panel import InspectorPanel
from ui.theme import FONT_MONO, ThemePalette, build_stylesheet, get_palette
from ui.transport_bar import TransportBar

BASE_STEP_INTERVAL_MS = 680

# Concise toolbar display labels so all 5 scenarios fit cleanly without clipping
# even on 1280px displays (full descriptions remain available via item tooltips).
TOOLBAR_SCENARIO_LABELS: dict[ScenarioMode, str] = {
    ScenarioMode.SYNCHRONIZED: "Synchronized (Safe Semaphores)",
    ScenarioMode.PRODUCER_HEAVY: "Fast Producers (Overflow Guard)",
    ScenarioMode.CONSUMER_HEAVY: "Fast Consumers (Underflow Guard)",
    ScenarioMode.UNSYNCHRONIZED: "Unsynchronized (Race / Overflow)",
    ScenarioMode.DEADLOCK_SWAP: "Deadlock Demo (Swapped Waits)",
}


class _StepperPill(QFrame):
    """Compact studio stepper pill: Label  [ −  N  + ]."""

    def __init__(
        self,
        label: str,
        value: int,
        minimum: int,
        maximum: int,
        on_decrement,
        on_increment,
        tooltip: str = "",
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.setProperty("pill", "true")
        self._min = minimum
        self._max = maximum
        if tooltip:
            self.setToolTip(tooltip)

        lay = QHBoxLayout(self)
        lay.setContentsMargins(6, 2, 3, 2)
        lay.setSpacing(2)

        self.lbl_name = QLabel(label)
        self.lbl_name.setProperty("role", "muted")

        self.btn_minus = QPushButton("−")
        self.btn_minus.setProperty("variant", "stepper")
        self.btn_minus.setCursor(Qt.PointingHandCursor)
        self.btn_minus.clicked.connect(on_decrement)

        self.lbl_value = QLabel(str(value))
        self.lbl_value.setProperty("role", "mono")
        self.lbl_value.setAlignment(Qt.AlignCenter)
        self.lbl_value.setFixedWidth(20)

        self.btn_plus = QPushButton("+")
        self.btn_plus.setProperty("variant", "stepper")
        self.btn_plus.setCursor(Qt.PointingHandCursor)
        self.btn_plus.clicked.connect(on_increment)

        lay.addWidget(self.lbl_name)
        lay.addWidget(self.btn_minus)
        lay.addWidget(self.lbl_value)
        lay.addWidget(self.btn_plus)
        self.set_value(value)

    def set_value(self, value: int) -> None:
        self.lbl_value.setText(str(value))
        self.btn_minus.setEnabled(value > self._min)
        self.btn_plus.setEnabled(value < self._max)


class MainWindow(QMainWindow):
    """Precision Engineering Studio desktop window for OS Concurrency Visualization."""

    def __init__(
        self,
        initial_theme: str = "light",
        initial_scenario: ScenarioMode = ScenarioMode.SYNCHRONIZED,
        auto_discover_llm: bool = True,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("OS Concurrency Visualizer — Producer-Consumer & Semaphore Simulator")
        self.resize(1440, 860)
        self.setMinimumSize(960, 620)

        self._palette: ThemePalette = get_palette(initial_theme)
        self._playing: bool = False
        self._playback_speed: float = 1.0

        # Core simulation & local AI assistant
        initial_capacity = 3 if initial_scenario == ScenarioMode.DEADLOCK_SWAP else 6
        self.engine = ConcurrencyEngine(
            num_producers=3,
            num_consumers=3,
            buffer_capacity=initial_capacity,
            scenario=initial_scenario,
        )
        self.assistant = LocalAssistant(
            engine=self.engine,
            auto_discover_llm=auto_discover_llm,
        )

        # Simulation playback clock
        self._timer = QTimer(self)
        self._timer.setInterval(BASE_STEP_INTERVAL_MS)
        self._timer.timeout.connect(self._on_timer_tick)

        self._build_ui()
        self._wire_signals()
        self._wire_viewport_callbacks()
        self._wire_shortcuts()

        self.apply_theme(self._palette.name)
        self._refresh_ui(animate=False)

    # ---------------- Layout Assembly ----------------
    def _build_ui(self) -> None:
        central = QWidget()
        root_layout = QHBoxLayout(central)
        root_layout.setContentsMargins(0, 0, 0, 0)
        root_layout.setSpacing(0)

        self.main_splitter = QSplitter(Qt.Horizontal)
        self.main_splitter.setChildrenCollapsible(False)

        # ---- Left Panel: Local AI Assistant ----
        self.chat_panel = ChatPanel(self.assistant)
        self.main_splitter.addWidget(self.chat_panel)

        # ---- Right Main Stage ----
        right_stage = QWidget()
        right_layout = QVBoxLayout(right_stage)
        right_layout.setContentsMargins(0, 0, 0, 0)
        right_layout.setSpacing(0)

        # 1. Compact Top Studio Toolbar
        right_layout.addWidget(self._build_top_toolbar())

        # 2. Center Area: Canvas + Collapsible Inspector Drawer
        self.stage_splitter = QSplitter(Qt.Horizontal)
        self.stage_splitter.setChildrenCollapsible(False)

        self.canvas_view = ConcurrencyCanvasView()
        self.inspector_panel = InspectorPanel()

        self.stage_splitter.addWidget(self.canvas_view)
        self.stage_splitter.addWidget(self.inspector_panel)
        self.stage_splitter.setStretchFactor(0, 3)
        self.stage_splitter.setStretchFactor(1, 0)
        self.stage_splitter.setSizes([825, 280])

        right_layout.addWidget(self.stage_splitter, 1)

        # 3. Bottom Transport Bar (directly below the visualization)
        self.transport_bar = TransportBar()
        right_layout.addWidget(self.transport_bar)

        self.main_splitter.addWidget(right_stage)
        self.main_splitter.setStretchFactor(0, 0)
        self.main_splitter.setStretchFactor(1, 1)
        self.main_splitter.setSizes([335, 1105])

        root_layout.addWidget(self.main_splitter)
        self.setCentralWidget(central)

    def _build_top_toolbar(self) -> QFrame:
        bar = QFrame()
        bar.setObjectName("TopStudioBar")
        bar.setFixedHeight(50)

        lay = QHBoxLayout(bar)
        lay.setContentsMargins(9, 7, 9, 7)
        lay.setSpacing(5)

        # Scenario selector — sized so all 5 scenario titles read completely without clipping
        self.combo_scenario = QComboBox()
        self.combo_scenario.setToolTip("Switch concurrency scenario")
        self.combo_scenario.setSizeAdjustPolicy(QComboBox.AdjustToContents)
        self.combo_scenario.setMinimumWidth(262)
        self.combo_scenario.setMaximumWidth(285)
        for idx, mode in enumerate(ScenarioMode):
            label = TOOLBAR_SCENARIO_LABELS.get(mode, SCENARIO_LABELS[mode])
            self.combo_scenario.addItem(label, mode)
            desc = SCENARIO_DESCRIPTIONS.get(mode, SCENARIO_LABELS[mode])
            self.combo_scenario.setItemData(idx, desc, Qt.ToolTipRole)
        lay.addWidget(self.combo_scenario)

        lay.addWidget(self._make_vdivider())

        # Compact Stepper Pills: Producers, Consumers, Buffer
        self.stepper_producers = _StepperPill(
            "Prod",
            3,
            1,
            6,
            on_decrement=self._on_remove_producer,
            on_increment=self._on_add_producer,
            tooltip="Number of Producer threads (1–6)",
        )
        self.stepper_consumers = _StepperPill(
            "Cons",
            3,
            1,
            6,
            on_decrement=self._on_remove_consumer,
            on_increment=self._on_add_consumer,
            tooltip="Number of Consumer threads (1–6)",
        )
        self.stepper_buffer = _StepperPill(
            "Buf",
            6,
            2,
            12,
            on_decrement=self._on_dec_buffer,
            on_increment=self._on_inc_buffer,
            tooltip="Shared bounded buffer capacity (2–12)",
        )
        lay.addWidget(self.stepper_producers)
        lay.addWidget(self.stepper_consumers)
        lay.addWidget(self.stepper_buffer)

        lay.addStretch(1)

        # Zoom quick pill group
        zoom_pill = QFrame()
        zoom_pill.setProperty("pill", "true")
        z_lay = QHBoxLayout(zoom_pill)
        z_lay.setContentsMargins(3, 2, 3, 2)
        z_lay.setSpacing(2)

        self.btn_zoom_out = QPushButton("−")
        self.btn_zoom_out.setProperty("variant", "stepper")
        self.btn_zoom_out.setToolTip("Zoom Out (Ctrl+-)")
        self.btn_zoom_out.setCursor(Qt.PointingHandCursor)

        self.btn_zoom_reset = QPushButton("100%")
        self.btn_zoom_reset.setProperty("variant", "speed_pill")
        self.btn_zoom_reset.setToolTip("Reset Zoom to 100%")
        self.btn_zoom_reset.setCursor(Qt.PointingHandCursor)
        self.btn_zoom_reset.setMinimumWidth(46)

        self.btn_zoom_in = QPushButton("+")
        self.btn_zoom_in.setProperty("variant", "stepper")
        self.btn_zoom_in.setToolTip("Zoom In (Ctrl++)")
        self.btn_zoom_in.setCursor(Qt.PointingHandCursor)

        self.btn_zoom_fit = QPushButton("Fit")
        self.btn_zoom_fit.setProperty("variant", "speed_pill")
        self.btn_zoom_fit.setToolTip("Fit Entire Architecture in View (Ctrl+0)")
        self.btn_zoom_fit.setCursor(Qt.PointingHandCursor)

        z_lay.addWidget(self.btn_zoom_out)
        z_lay.addWidget(self.btn_zoom_reset)
        z_lay.addWidget(self.btn_zoom_in)
        z_lay.addWidget(self.btn_zoom_fit)
        lay.addWidget(zoom_pill)

        lay.addWidget(self._make_vdivider())

        # Inspector drawer toggle (escape '&' so Qt renders literal ampersand)
        self.btn_inspector = QPushButton("Code && Metrics")
        self.btn_inspector.setCheckable(True)
        self.btn_inspector.setChecked(True)
        self.btn_inspector.setToolTip("Show / Hide Code Trace, Timeline & Thread Verifier Drawer")
        self.btn_inspector.setCursor(Qt.PointingHandCursor)
        lay.addWidget(self.btn_inspector)

        # Light / Dark theme toggle
        self.btn_theme = QPushButton("☾ Dark")
        self.btn_theme.setToolTip("Switch between Warm Academic Light and Studio Dark themes")
        self.btn_theme.setCursor(Qt.PointingHandCursor)
        lay.addWidget(self.btn_theme)

        return bar

    @staticmethod
    def _make_vdivider() -> QFrame:
        div = QFrame()
        div.setProperty("divider", "vertical")
        div.setFixedHeight(22)
        return div

    # ---------------- Wiring ----------------
    def _wire_signals(self) -> None:
        # Top toolbar
        self.combo_scenario.currentIndexChanged.connect(self._on_scenario_combo_changed)
        self.btn_zoom_out.clicked.connect(lambda: self.canvas_view.zoom_out())
        self.btn_zoom_reset.clicked.connect(lambda: self.canvas_view.reset_zoom())
        self.btn_zoom_in.clicked.connect(lambda: self.canvas_view.zoom_in())
        self.btn_zoom_fit.clicked.connect(lambda: self.canvas_view.fit_all())
        self.btn_inspector.toggled.connect(self.set_inspector_visible)
        self.btn_theme.clicked.connect(self.toggle_theme)

        # Canvas interactions
        self.canvas_view.node_selected.connect(self._on_canvas_node_selected)
        self.canvas_view.ask_ai_requested.connect(self._on_ask_ai_requested)
        self.canvas_view.zoom_changed.connect(self._on_canvas_zoom_changed)

        # Inspector interactions
        self.inspector_panel.close_requested.connect(lambda: self.set_inspector_visible(False))
        self.inspector_panel.ask_ai_requested.connect(self._on_ask_ai_requested)
        self.inspector_panel.rewind_to_step_requested.connect(self._on_inspector_rewind)
        self.inspector_panel.process_pause_toggled.connect(self._on_process_pause_toggled)

        # Transport deck
        self.transport_bar.rewind_start_clicked.connect(lambda: self.seek_to_step(0))
        self.transport_bar.step_back_clicked.connect(lambda: self.step_backward_n(1))
        self.transport_bar.play_pause_toggled.connect(self._on_play_pause_toggled)
        self.transport_bar.step_forward_clicked.connect(lambda: self.step_forward_n(1))
        self.transport_bar.reset_clicked.connect(self.reset_simulation)
        self.transport_bar.seek_requested.connect(self.seek_to_step)
        self.transport_bar.playback_speed_changed.connect(self.set_playback_speed)
        self.transport_bar.producer_speed_changed.connect(self._on_producer_speed_slider)
        self.transport_bar.consumer_speed_changed.connect(self._on_consumer_speed_slider)

        # Chat panel post-action refresh
        self.chat_panel.actions_applied.connect(lambda: self._refresh_ui(animate=True))

    def _wire_viewport_callbacks(self) -> None:
        callbacks = ViewportCallbacks(
            play=self.play,
            pause=self.pause,
            step_forward=self.step_forward_n,
            step_backward=self.step_backward_n,
            seek=self.seek_to_step,
            reset=self.reset_simulation,
            set_playback_speed=self.set_playback_speed,
            zoom_in=self.canvas_view.zoom_in,
            zoom_out=self.canvas_view.zoom_out,
            set_zoom=self.canvas_view.set_zoom_percent,
            fit_all=self.canvas_view.fit_all,
            focus_target=self.canvas_view.focus_target,
            highlight_target=self.canvas_view.highlight_target,
            set_theme=self.apply_theme,
            open_inspector_tab=self.open_inspector_tab,
            set_scenario=self.set_scenario,
        )
        self.assistant.set_viewport(callbacks)

    def _wire_shortcuts(self) -> None:
        sc_space = QShortcut(QKeySequence(Qt.Key_Space), self)
        sc_space.activated.connect(self._shortcut_toggle_play)

        sc_right = QShortcut(QKeySequence(Qt.Key_Right), self)
        sc_right.activated.connect(self._shortcut_step_forward)

        sc_left = QShortcut(QKeySequence(Qt.Key_Left), self)
        sc_left.activated.connect(self._shortcut_step_back)

        sc_zoom_in = QShortcut(QKeySequence("Ctrl+="), self)
        sc_zoom_in.activated.connect(lambda: self.canvas_view.zoom_in())

        sc_zoom_out = QShortcut(QKeySequence("Ctrl+-"), self)
        sc_zoom_out.activated.connect(lambda: self.canvas_view.zoom_out())

        sc_zoom_fit = QShortcut(QKeySequence("Ctrl+0"), self)
        sc_zoom_fit.activated.connect(lambda: self.canvas_view.fit_all())

    def _focus_in_text_input(self) -> bool:
        w = QApplication.focusWidget()
        if w is None:
            return False
        if w is self.chat_panel.input_edit:
            return True
        return isinstance(
            w,
            (QPlainTextEdit, QLineEdit, QAbstractSlider, QComboBox, QAbstractSpinBox),
        )

    def _shortcut_toggle_play(self) -> None:
        if not self._focus_in_text_input():
            self.toggle_play()

    def _shortcut_step_forward(self) -> None:
        if not self._focus_in_text_input():
            self.step_forward_n(1)

    def _shortcut_step_back(self) -> None:
        if not self._focus_in_text_input():
            self.step_backward_n(1)

    # ---------------- Public Studio Controls ----------------
    def apply_theme(self, mode: str) -> None:
        """Apply 'light' (Warm Academic Light) or 'dark' (Studio Dark) across the whole app."""
        self._palette = get_palette(mode)
        stylesheet = build_stylesheet(self._palette)
        app = QApplication.instance()
        if app is not None:
            app.setStyleSheet(stylesheet)
        else:
            self.setStyleSheet(stylesheet)

        self.canvas_view.apply_theme(self._palette)
        self.chat_panel.apply_theme(self._palette)
        self.inspector_panel.apply_theme(self._palette)
        self.transport_bar.apply_theme(self._palette)

        if self._palette.name == "dark":
            self.btn_theme.setText("☀ Light")
        else:
            self.btn_theme.setText("☾ Dark")

        self.btn_zoom_reset.setStyleSheet(
            f"font-family: {FONT_MONO}; font-size: 11.5px; font-weight: 600;"
        )
        # Re-render code trace with updated palette colors
        snap = self.engine.current_snapshot()
        self.inspector_panel.update_from_engine(self.engine, snap)

    def toggle_theme(self) -> None:
        self.apply_theme("dark" if self._palette.name == "light" else "light")

    def play(self) -> None:
        if not self._playing:
            self._playing = True
            self._update_timer_interval()
            self._timer.start()
            self.transport_bar.set_playing(True)

    def pause(self) -> None:
        if self._playing:
            self._playing = False
            self._timer.stop()
            self.transport_bar.set_playing(False)

    def toggle_play(self) -> None:
        if self._playing:
            self.pause()
        else:
            self.play()

    def set_playback_speed(self, multiplier: float) -> None:
        clamped = max(0.25, min(4.0, float(multiplier)))
        self._playback_speed = clamped
        self.transport_bar.set_playback_speed(clamped)
        self._update_timer_interval()

    def step_forward_n(self, steps: int = 1) -> None:
        count = max(1, int(steps))
        for _ in range(count):
            self.engine.step_forward()
        self._refresh_ui(animate=(count == 1))

    def step_backward_n(self, steps: int = 1) -> None:
        self.pause()
        self.engine.step_backward(max(1, int(steps)))
        self._refresh_ui(animate=False)

    def seek_to_step(self, step: int) -> None:
        self.pause()
        self.engine.seek(int(step))
        self._refresh_ui(animate=False)

    def reset_simulation(self) -> None:
        self.pause()
        self.engine.reset()
        self._refresh_ui(animate=False)

    def set_scenario(self, mode: ScenarioMode) -> None:
        self.pause()
        self.engine.set_scenario(mode)
        self._refresh_ui(animate=False)

    def set_inspector_visible(self, visible: bool) -> None:
        self.inspector_panel.setVisible(visible)
        self.btn_inspector.blockSignals(True)
        self.btn_inspector.setChecked(visible)
        self.btn_inspector.blockSignals(False)

    def open_inspector_tab(self, tab: str) -> None:
        self.set_inspector_visible(True)
        self.inspector_panel.open_tab(tab)

    # ---------------- Internal Slots ----------------
    def _update_timer_interval(self) -> None:
        interval = max(110, int(round(BASE_STEP_INTERVAL_MS / max(0.25, self._playback_speed))))
        self._timer.setInterval(interval)

    def _on_timer_tick(self) -> None:
        snap = self.engine.step_forward()
        self._refresh_ui(animate=True)
        if snap.metrics.deadlock_detected:
            # Automatically freeze on deadlock so the user can inspect the circular wait cleanly
            self.pause()

    def _on_play_pause_toggled(self, should_play: bool) -> None:
        if should_play:
            self.play()
        else:
            self.pause()

    def _on_scenario_combo_changed(self, index: int) -> None:
        if index < 0:
            return
        mode = self.combo_scenario.itemData(index)
        if isinstance(mode, ScenarioMode):
            self.set_scenario(mode)

    def _on_add_producer(self) -> None:
        self.engine.add_producer()
        self._refresh_ui(animate=False)

    def _on_remove_producer(self) -> None:
        self.engine.remove_producer()
        self._refresh_ui(animate=False)

    def _on_add_consumer(self) -> None:
        self.engine.add_consumer()
        self._refresh_ui(animate=False)

    def _on_remove_consumer(self) -> None:
        self.engine.remove_consumer()
        self._refresh_ui(animate=False)

    def _on_inc_buffer(self) -> None:
        cur = self.engine.current_snapshot().buffer_capacity
        self.engine.set_buffer_capacity(min(12, cur + 1))
        self._refresh_ui(animate=False)

    def _on_dec_buffer(self) -> None:
        cur = self.engine.current_snapshot().buffer_capacity
        self.engine.set_buffer_capacity(max(2, cur - 1))
        self._refresh_ui(animate=False)

    def _on_producer_speed_slider(self, speed: float) -> None:
        self.engine.set_producer_speed(speed)
        self._refresh_ui(animate=False)

    def _on_consumer_speed_slider(self, speed: float) -> None:
        self.engine.set_consumer_speed(speed)
        self._refresh_ui(animate=False)

    def _on_canvas_node_selected(self, kind: str, node_id: str) -> None:
        self.inspector_panel.set_selected_node(kind, node_id, self.engine.current_snapshot())

    def _on_ask_ai_requested(self, prompt: str) -> None:
        self.chat_panel.send_message(prompt)

    def _on_canvas_zoom_changed(self, pct: int) -> None:
        self.btn_zoom_reset.setText(f"{int(pct)}%")

    def _on_inspector_rewind(self, step: int) -> None:
        self.seek_to_step(step)

    def _on_process_pause_toggled(self, pid: str, paused: bool) -> None:
        self.engine.set_process_paused(pid, paused)
        self._refresh_ui(animate=False)

    def _refresh_ui(self, animate: bool = True) -> None:
        """Synchronize toolbar, canvas, inspector, and transport deck from the live engine."""
        snap = self.engine.current_snapshot()

        # Sync scenario dropdown without re-triggering signal
        idx = self.combo_scenario.findData(snap.scenario)
        if idx >= 0 and idx != self.combo_scenario.currentIndex():
            self.combo_scenario.blockSignals(True)
            self.combo_scenario.setCurrentIndex(idx)
            self.combo_scenario.blockSignals(False)

        # Sync top stepper counts
        n_prod = sum(1 for pr in snap.processes if pr.role == ProcessRole.PRODUCER)
        n_cons = sum(1 for pr in snap.processes if pr.role == ProcessRole.CONSUMER)
        self.stepper_producers.set_value(n_prod)
        self.stepper_consumers.set_value(n_cons)
        self.stepper_buffer.set_value(snap.buffer_capacity)

        # Update canvas, inspector, and transport bar
        self.canvas_view.update_snapshot(snap, animate=animate)
        self.inspector_panel.update_from_engine(self.engine, snap)
        self.transport_bar.update_state(
            snap,
            current_step=self.engine.current_step,
            total_steps=self.engine.total_steps,
            playing=self._playing,
        )

    def closeEvent(self, event) -> None:  # noqa: N802
        self._timer.stop()
        self.inspector_panel.shutdown()
        self.chat_panel.shutdown()
        super().closeEvent(event)
