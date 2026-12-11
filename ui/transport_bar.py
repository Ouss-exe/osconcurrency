"""Bottom playback transport bar with timeline scrubbing and thread speed controls."""

from __future__ import annotations

from typing import TYPE_CHECKING

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSizePolicy,
    QSlider,
    QVBoxLayout,
    QWidget,
)

from ui.theme import FONT_MONO, LIGHT_THEME, ThemePalette

if TYPE_CHECKING:
    from core.models import SimSnapshot

PLAYBACK_SPEEDS = (0.5, 1.0, 2.0, 4.0)


def _format_rate(value: float) -> str:
    if abs(value - round(value)) < 1e-6:
        return f"{int(round(value))}.0x"
    return f"{value:.1f}x"


def _format_speed_pill(value: float) -> str:
    if abs(value - round(value)) < 1e-6:
        return f"{int(round(value))}x"
    return f"{value:g}x"


class TransportBar(QFrame):
    """Studio playback deck: Rewind, Play/Pause, Step, Scrubber, and Speed Controls."""

    rewind_start_clicked = Signal()
    step_back_clicked = Signal()
    play_pause_toggled = Signal(bool)
    step_forward_clicked = Signal()
    reset_clicked = Signal()
    seek_requested = Signal(int)
    playback_speed_changed = Signal(float)
    producer_speed_changed = Signal(float)
    consumer_speed_changed = Signal(float)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("TransportBar")
        self._palette: ThemePalette = LIGHT_THEME
        self._playing: bool = False
        self._playback_speed: float = 1.0
        self._scrubbing: bool = False
        self._dragging_prod: bool = False
        self._dragging_cons: bool = False

        self._build_ui()
        self.apply_theme(LIGHT_THEME)

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(14, 9, 14, 9)
        root.setSpacing(7)

        # ---- Row 1: Transport Controls + Timeline Scrubber + Playback Speed ----
        row1 = QHBoxLayout()
        row1.setContentsMargins(0, 0, 0, 0)
        row1.setSpacing(6)

        self.btn_rewind_start = QPushButton("|◀")
        self.btn_rewind_start.setProperty("variant", "transport")
        self.btn_rewind_start.setToolTip("Rewind to Start (Step 0)")
        self.btn_rewind_start.setCursor(Qt.PointingHandCursor)
        self.btn_rewind_start.clicked.connect(self.rewind_start_clicked.emit)

        self.btn_step_back = QPushButton("◀")
        self.btn_step_back.setProperty("variant", "transport")
        self.btn_step_back.setToolTip("Step Back / Rewind 1 Step (Left Arrow)")
        self.btn_step_back.setCursor(Qt.PointingHandCursor)
        self.btn_step_back.clicked.connect(self.step_back_clicked.emit)

        self.btn_play_pause = QPushButton("▶  Play")
        self.btn_play_pause.setProperty("variant", "transport_primary")
        self.btn_play_pause.setToolTip("Play / Pause Simulation (Space)")
        self.btn_play_pause.setCursor(Qt.PointingHandCursor)
        self.btn_play_pause.clicked.connect(self._on_play_pause_clicked)

        self.btn_step_forward = QPushButton("▶|")
        self.btn_step_forward.setProperty("variant", "transport")
        self.btn_step_forward.setToolTip("Step Forward 1 Step (Right Arrow)")
        self.btn_step_forward.setCursor(Qt.PointingHandCursor)
        self.btn_step_forward.clicked.connect(self.step_forward_clicked.emit)

        self.btn_reset = QPushButton("↺")
        self.btn_reset.setProperty("variant", "transport")
        self.btn_reset.setToolTip("Reset Simulation")
        self.btn_reset.setCursor(Qt.PointingHandCursor)
        self.btn_reset.clicked.connect(self.reset_clicked.emit)

        row1.addWidget(self.btn_rewind_start)
        row1.addWidget(self.btn_step_back)
        row1.addWidget(self.btn_play_pause)
        row1.addWidget(self.btn_step_forward)
        row1.addWidget(self.btn_reset)

        row1.addSpacing(8)
        div1 = QFrame()
        div1.setProperty("divider", "vertical")
        div1.setFixedHeight(22)
        row1.addWidget(div1)
        row1.addSpacing(8)

        # Timeline step counter + interactive scrubber
        self.lbl_step = QLabel("Step 0 / 0")
        self.lbl_step.setProperty("role", "mono")
        self.lbl_step.setMinimumWidth(94)
        self.lbl_step.setAlignment(Qt.AlignVCenter | Qt.AlignLeft)
        row1.addWidget(self.lbl_step)

        self.scrubber = QSlider(Qt.Horizontal)
        self.scrubber.setMinimum(0)
        self.scrubber.setMaximum(0)
        self.scrubber.setValue(0)
        self.scrubber.setTracking(True)
        self.scrubber.setToolTip("Drag to scrub smoothly through simulation history")
        self.scrubber.setCursor(Qt.PointingHandCursor)
        self.scrubber.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        self.scrubber.sliderPressed.connect(self._on_scrub_pressed)
        self.scrubber.sliderMoved.connect(self._on_scrub_moved)
        self.scrubber.sliderReleased.connect(self._on_scrub_released)
        self.scrubber.valueChanged.connect(self._on_scrubber_value_changed)
        row1.addWidget(self.scrubber, 1)

        row1.addSpacing(8)
        div2 = QFrame()
        div2.setProperty("divider", "vertical")
        div2.setFixedHeight(22)
        row1.addWidget(div2)
        row1.addSpacing(6)

        # Playback Speed pills
        speed_label = QLabel("Speed")
        speed_label.setProperty("role", "muted")
        row1.addWidget(speed_label)

        speed_container = QFrame()
        speed_container.setProperty("pill", "true")
        speed_layout = QHBoxLayout(speed_container)
        speed_layout.setContentsMargins(3, 2, 3, 2)
        speed_layout.setSpacing(2)

        self._speed_buttons: dict[float, QPushButton] = {}
        for mult in PLAYBACK_SPEEDS:
            btn = QPushButton(_format_speed_pill(mult))
            btn.setProperty("variant", "speed_pill")
            btn.setProperty("active", mult == 1.0)
            btn.setCursor(Qt.PointingHandCursor)
            btn.setToolTip(f"Playback speed {mult:g}x")
            btn.clicked.connect(lambda _checked=False, m=mult: self._select_playback_speed(m))
            speed_layout.addWidget(btn)
            self._speed_buttons[mult] = btn

        row1.addWidget(speed_container)
        root.addLayout(row1)

        # ---- Row 2: Producer Rate + Consumer Rate + Live State Telemetry ----
        row2 = QHBoxLayout()
        row2.setContentsMargins(0, 0, 0, 0)
        row2.setSpacing(10)

        # Producer speed control
        self.lbl_prod_title = QLabel("Producer Speed")
        self.lbl_prod_title.setProperty("role", "subtitle")
        row2.addWidget(self.lbl_prod_title)

        self.slider_prod = QSlider(Qt.Horizontal)
        self.slider_prod.setRange(2, 30)  # 0.2x .. 3.0x
        self.slider_prod.setValue(10)
        self.slider_prod.setFixedWidth(122)
        self.slider_prod.setCursor(Qt.PointingHandCursor)
        self.slider_prod.setToolTip("Adjust producer execution rate (0.2x – 3.0x)")
        self.slider_prod.sliderPressed.connect(lambda: setattr(self, "_dragging_prod", True))
        self.slider_prod.sliderReleased.connect(self._on_prod_released)
        self.slider_prod.valueChanged.connect(self._on_prod_slider_changed)
        row2.addWidget(self.slider_prod)

        self.lbl_prod_val = QLabel("1.0x")
        self.lbl_prod_val.setProperty("role", "mono")
        self.lbl_prod_val.setFixedWidth(38)
        row2.addWidget(self.lbl_prod_val)

        row2.addSpacing(8)
        div3 = QFrame()
        div3.setProperty("divider", "vertical")
        div3.setFixedHeight(16)
        row2.addWidget(div3)
        row2.addSpacing(8)

        # Consumer speed control
        self.lbl_cons_title = QLabel("Consumer Speed")
        self.lbl_cons_title.setProperty("role", "subtitle")
        row2.addWidget(self.lbl_cons_title)

        self.slider_cons = QSlider(Qt.Horizontal)
        self.slider_cons.setRange(2, 30)  # 0.2x .. 3.0x
        self.slider_cons.setValue(10)
        self.slider_cons.setFixedWidth(122)
        self.slider_cons.setCursor(Qt.PointingHandCursor)
        self.slider_cons.setToolTip("Adjust consumer execution rate (0.2x – 3.0x)")
        self.slider_cons.sliderPressed.connect(lambda: setattr(self, "_dragging_cons", True))
        self.slider_cons.sliderReleased.connect(self._on_cons_released)
        self.slider_cons.valueChanged.connect(self._on_cons_slider_changed)
        row2.addWidget(self.slider_cons)

        self.lbl_cons_val = QLabel("1.0x")
        self.lbl_cons_val.setProperty("role", "mono")
        self.lbl_cons_val.setFixedWidth(38)
        row2.addWidget(self.lbl_cons_val)

        row2.addStretch(1)

        # Compact live counts pill
        self.lbl_live_summary = QLabel("Buffer 0/6  •  0 Running  •  0 Ready  •  0 Blocked")
        self.lbl_live_summary.setProperty("role", "muted")
        row2.addWidget(self.lbl_live_summary)

        root.addLayout(row2)

    def apply_theme(self, palette: ThemePalette) -> None:
        self._palette = palette
        self.lbl_step.setStyleSheet(
            f"font-family: {FONT_MONO}; font-size: 12px; font-weight: 600; color: {palette.text_primary};"
        )
        self.lbl_prod_val.setStyleSheet(
            f"font-family: {FONT_MONO}; font-size: 11.5px; font-weight: 600; color: {palette.accent_text};"
        )
        self.lbl_cons_val.setStyleSheet(
            f"font-family: {FONT_MONO}; font-size: 11.5px; font-weight: 600; color: {palette.accent_text};"
        )
        self.lbl_live_summary.setStyleSheet(
            f"font-family: {FONT_MONO}; font-size: 11px; color: {palette.text_secondary};"
        )

    def _on_play_pause_clicked(self) -> None:
        self.play_pause_toggled.emit(not self._playing)

    def _on_scrub_pressed(self) -> None:
        self._scrubbing = True

    def _on_scrub_moved(self, value: int) -> None:
        self.lbl_step.setText(f"Step {value} / {self.scrubber.maximum()}")
        self.seek_requested.emit(value)

    def _on_scrub_released(self) -> None:
        self._scrubbing = False
        self.seek_requested.emit(self.scrubber.value())

    def _on_scrubber_value_changed(self, value: int) -> None:
        # Handle single click on the slider groove (when not dragging)
        if not self._scrubbing and not self.scrubber.signalsBlocked():
            self.seek_requested.emit(value)

    def _select_playback_speed(self, mult: float) -> None:
        self.set_playback_speed(mult)
        self.playback_speed_changed.emit(mult)

    def _on_prod_slider_changed(self, raw: int) -> None:
        speed = round(raw / 10.0, 1)
        self.lbl_prod_val.setText(_format_rate(speed))
        if not self._dragging_prod and not self.slider_prod.signalsBlocked():
            self.producer_speed_changed.emit(speed)

    def _on_prod_released(self) -> None:
        self._dragging_prod = False
        speed = round(self.slider_prod.value() / 10.0, 1)
        self.lbl_prod_val.setText(_format_rate(speed))
        self.producer_speed_changed.emit(speed)

    def _on_cons_slider_changed(self, raw: int) -> None:
        speed = round(raw / 10.0, 1)
        self.lbl_cons_val.setText(_format_rate(speed))
        if not self._dragging_cons and not self.slider_cons.signalsBlocked():
            self.consumer_speed_changed.emit(speed)

    def _on_cons_released(self) -> None:
        self._dragging_cons = False
        speed = round(self.slider_cons.value() / 10.0, 1)
        self.lbl_cons_val.setText(_format_rate(speed))
        self.consumer_speed_changed.emit(speed)

    def set_playing(self, playing: bool) -> None:
        self._playing = playing
        self.btn_play_pause.setText("⏸  Pause" if playing else "▶  Play")

    def set_playback_speed(self, multiplier: float) -> None:
        self._playback_speed = multiplier
        nearest = min(PLAYBACK_SPEEDS, key=lambda s: abs(s - multiplier))
        for mult, btn in self._speed_buttons.items():
            is_active = abs(mult - nearest) < 1e-6
            btn.setProperty("active", is_active)
            btn.style().unpolish(btn)
            btn.style().polish(btn)

    def update_state(
        self,
        snapshot: "SimSnapshot",
        current_step: int,
        total_steps: int,
        playing: bool,
    ) -> None:
        """Synchronize transport controls with live engine state."""
        self.set_playing(playing)

        can_back = current_step > 0
        self.btn_rewind_start.setEnabled(can_back)
        self.btn_step_back.setEnabled(can_back)

        self.lbl_step.setText(f"Step {current_step} / {total_steps}")
        if not self._scrubbing:
            self.scrubber.blockSignals(True)
            self.scrubber.setMaximum(max(0, total_steps))
            self.scrubber.setValue(max(0, min(current_step, total_steps)))
            self.scrubber.blockSignals(False)

        prod_raw = max(2, min(30, int(round(snapshot.producer_speed * 10))))
        if not self._dragging_prod:
            self.slider_prod.blockSignals(True)
            self.slider_prod.setValue(prod_raw)
            self.slider_prod.blockSignals(False)
            self.lbl_prod_val.setText(_format_rate(snapshot.producer_speed))

        cons_raw = max(2, min(30, int(round(snapshot.consumer_speed * 10))))
        if not self._dragging_cons:
            self.slider_cons.blockSignals(True)
            self.slider_cons.setValue(cons_raw)
            self.slider_cons.blockSignals(False)
            self.lbl_cons_val.setText(_format_rate(snapshot.consumer_speed))

        running = sum(1 for p in snapshot.processes if p.state.value == "running")
        ready = sum(1 for p in snapshot.processes if p.state.value == "ready")
        blocked = sum(1 for p in snapshot.processes if p.state.value == "blocked")
        m = snapshot.metrics
        self.lbl_live_summary.setText(
            f"Buffer {m.buffer_occupancy}/{m.buffer_capacity}  •  "
            f"{running} Running  •  {ready} Ready  •  {blocked} Blocked"
        )
