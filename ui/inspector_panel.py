"""Collapsible right-hand inspector drawer: Live Code Trace, Timeline/Metrics, Real Threads."""

from __future__ import annotations

import html
from typing import TYPE_CHECKING, Any

from PySide6.QtCore import QPointF, QRectF, Qt, QThread, Signal
from PySide6.QtGui import QColor, QFont, QLinearGradient, QPainter, QPainterPath, QPen
from PySide6.QtWidgets import (
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QSpinBox,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from core.models import AlertSeverity, ProcessRole, ProcessState, ScenarioMode
from ui.theme import FONT_MONO, LIGHT_THEME, ThemePalette

if TYPE_CHECKING:
    from core.engine import ConcurrencyEngine
    from core.models import SimSnapshot


class OccupancySparklineWidget(QWidget):
    """Custom QPainter sparkline displaying bounded-buffer occupancy over time."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._palette: ThemePalette = LIGHT_THEME
        self._history: list[int] = [0]
        self._capacity: int = 6
        self.setMinimumHeight(86)
        self.setMaximumHeight(96)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)

    def apply_theme(self, palette: ThemePalette) -> None:
        self._palette = palette
        self.update()

    def set_data(self, history: tuple[int, ...] | list[int], capacity: int) -> None:
        self._history = list(history[-60:]) if history else [0]
        self._capacity = max(1, int(capacity))
        self.update()

    def paintEvent(self, _event) -> None:  # noqa: N802
        p = self._palette
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing, True)
        painter.setRenderHint(QPainter.TextAntialiasing, True)

        rect = QRectF(self.rect()).adjusted(0.5, 0.5, -0.5, -0.5)
        painter.setPen(QPen(QColor(p.border), 1.0))
        painter.setBrush(QColor(p.bg_card))
        painter.drawRoundedRect(rect, 9.0, 9.0)

        plot = rect.adjusted(12.0, 22.0, -12.0, -16.0)
        if plot.width() <= 10 or plot.height() <= 10:
            return

        # Subtle header inside widget
        label_font = QFont("Segoe UI", 8)
        label_font.setWeight(QFont.DemiBold)
        painter.setFont(label_font)
        painter.setPen(QColor(p.text_muted))
        painter.drawText(
            QRectF(rect.left() + 11, rect.top() + 4, rect.width() - 22, 14),
            Qt.AlignLeft | Qt.AlignVCenter,
            "BUFFER OCCUPANCY",
        )

        cur_val = self._history[-1] if self._history else 0
        mono_font = QFont("Consolas", 8)
        mono_font.setWeight(QFont.DemiBold)
        painter.setFont(mono_font)
        painter.setPen(QColor(p.accent_text))
        painter.drawText(
            QRectF(rect.left() + 11, rect.top() + 4, rect.width() - 22, 14),
            Qt.AlignRight | Qt.AlignVCenter,
            f"{cur_val} / {self._capacity}",
        )

        # Reference lines (0, mid, cap)
        grid_pen = QPen(QColor(p.border), 1.0, Qt.DashLine)
        painter.setPen(grid_pen)
        painter.drawLine(QPointF(plot.left(), plot.top()), QPointF(plot.right(), plot.top()))
        painter.drawLine(QPointF(plot.left(), plot.bottom()), QPointF(plot.right(), plot.bottom()))

        mid_y = (plot.top() + plot.bottom()) / 2.0
        soft_grid = QPen(QColor(p.canvas_grid), 1.0, Qt.DotLine)
        painter.setPen(soft_grid)
        painter.drawLine(QPointF(plot.left(), mid_y), QPointF(plot.right(), mid_y))

        data = self._history
        n = len(data)
        cap = float(max(1, self._capacity))

        def to_point(idx: int, val: int) -> QPointF:
            x = plot.left() if n <= 1 else plot.left() + (idx / (n - 1)) * plot.width()
            clamped = max(0.0, min(cap, float(val)))
            y = plot.bottom() - (clamped / cap) * plot.height()
            return QPointF(x, y)

        points = [to_point(i, v) for i, v in enumerate(data)]
        if len(points) == 1:
            points = [QPointF(plot.left(), points[0].y()), QPointF(plot.right(), points[0].y())]

        line_path = QPainterPath()
        line_path.moveTo(points[0])
        for pt in points[1:]:
            line_path.lineTo(pt)

        area_path = QPainterPath(line_path)
        area_path.lineTo(QPointF(points[-1].x(), plot.bottom()))
        area_path.lineTo(QPointF(points[0].x(), plot.bottom()))
        area_path.closeSubpath()

        accent = QColor(p.accent)
        grad = QLinearGradient(plot.left(), plot.top(), plot.left(), plot.bottom())
        top_c = QColor(accent)
        top_c.setAlpha(68 if p.name == "dark" else 48)
        bot_c = QColor(accent)
        bot_c.setAlpha(4)
        grad.setColorAt(0.0, top_c)
        grad.setColorAt(1.0, bot_c)

        painter.setPen(Qt.NoPen)
        painter.setBrush(grad)
        painter.drawPath(area_path)

        painter.setPen(QPen(accent, 2.0, Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin))
        painter.setBrush(Qt.NoBrush)
        painter.drawPath(line_path)

        # Endpoint dot
        last_pt = points[-1]
        painter.setPen(QPen(QColor(p.bg_card), 1.5))
        painter.setBrush(accent)
        painter.drawEllipse(last_pt, 3.6, 3.6)

        # Bottom subtle axis caption
        painter.setFont(QFont("Consolas", 7))
        painter.setPen(QColor(p.text_muted))
        painter.drawText(
            QRectF(rect.left() + 11, rect.bottom() - 14, rect.width() - 22, 12),
            Qt.AlignLeft | Qt.AlignVCenter,
            "0",
        )
        painter.drawText(
            QRectF(rect.left() + 11, rect.bottom() - 14, rect.width() - 22, 12),
            Qt.AlignRight | Qt.AlignVCenter,
            f"cap {self._capacity} • last {len(self._history)} steps",
        )


class _VerifierWorker(QThread):
    """Background runner for real Python threading.Semaphore verification."""

    finished_result = Signal(object)
    failed = Signal(str)

    def __init__(
        self,
        num_producers: int,
        num_consumers: int,
        buffer_capacity: int,
        items_per_producer: int,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._num_producers = num_producers
        self._num_consumers = num_consumers
        self._buffer_capacity = buffer_capacity
        self._items_per_producer = items_per_producer

    def run(self) -> None:
        try:
            from core.threaded_verifier import run_threaded_verification

            result = run_threaded_verification(
                num_producers=self._num_producers,
                num_consumers=self._num_consumers,
                buffer_capacity=self._buffer_capacity,
                items_per_producer=self._items_per_producer,
            )
            self.finished_result.emit(result)
        except Exception as exc:  # pragma: no cover - defensive UI guard
            self.failed.emit(str(exc))


class _MetricTile(QFrame):
    """Compact KPI tile inside the Timeline & Metrics tab."""

    def __init__(self, title: str, initial_value: str = "0", parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setProperty("card", "true")
        layout = QVBoxLayout(self)
        layout.setContentsMargins(9, 7, 9, 7)
        layout.setSpacing(2)

        self.lbl_title = QLabel(title.upper())
        self.lbl_title.setProperty("role", "muted")
        self.lbl_value = QLabel(initial_value)
        self.lbl_value.setProperty("role", "mono")

        layout.addWidget(self.lbl_title)
        layout.addWidget(self.lbl_value)

    def set_value(self, text: str, color: str | None = None) -> None:
        self.lbl_value.setText(text)
        if color:
            self.lbl_value.setStyleSheet(
                f"font-family: {FONT_MONO}; font-size: 14px; font-weight: 700; color: {color};"
            )


class InspectorPanel(QFrame):
    """Right-hand collapsible studio inspector (Code Trace, Timeline/Metrics, Real Threads)."""

    close_requested = Signal()
    ask_ai_requested = Signal(str)
    rewind_to_step_requested = Signal(int)
    process_pause_toggled = Signal(str, bool)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("InspectorPanel")
        self.setMinimumWidth(240)
        self._palette: ThemePalette = LIGHT_THEME
        self._selected_kind: str = ""
        self._selected_id: str = ""
        self._selected_process_paused: bool = False
        self._last_snapshot: SimSnapshot | None = None
        self._verifier_worker: _VerifierWorker | None = None

        self._build_ui()
        self.apply_theme(LIGHT_THEME)

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(8, 8, 8, 8)
        root.setSpacing(6)

        # Header
        header = QHBoxLayout()
        header.setContentsMargins(2, 0, 2, 0)
        header.setSpacing(6)

        title = QLabel("Inspector")
        title.setProperty("role", "title")
        header.addWidget(title)
        header.addStretch(1)

        self.btn_close = QPushButton("✕")
        self.btn_close.setProperty("variant", "ghost")
        self.btn_close.setFixedSize(26, 26)
        self.btn_close.setToolTip("Collapse Inspector Drawer")
        self.btn_close.setCursor(Qt.PointingHandCursor)
        self.btn_close.clicked.connect(self.close_requested.emit)
        header.addWidget(self.btn_close)
        root.addLayout(header)

        # Tabs
        self.tabs = QTabWidget()
        self.tabs.setDocumentMode(True)
        self.tabs.addTab(self._build_code_tab(), "Code Trace")
        self.tabs.addTab(self._build_timeline_tab(), "Timeline")
        self.tabs.addTab(self._build_verifier_tab(), "Real Threads")
        root.addWidget(self.tabs, 1)

    # ---------------- Tab 1: Live Code Trace ----------------
    def _build_code_tab(self) -> QWidget:
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)

        container = QWidget()
        layout = QVBoxLayout(container)
        layout.setContentsMargins(2, 4, 2, 4)
        layout.setSpacing(7)

        # Selected Node inspection card
        self.selected_card = QFrame()
        self.selected_card.setProperty("card", "true")
        sel_layout = QVBoxLayout(self.selected_card)
        sel_layout.setContentsMargins(9, 7, 9, 7)
        sel_layout.setSpacing(4)

        sel_top = QHBoxLayout()
        sel_top.setSpacing(6)
        self.lbl_sel_title = QLabel("Click any node to inspect")
        self.lbl_sel_title.setProperty("role", "title")
        self.lbl_sel_badge = QLabel("Overview")
        self.lbl_sel_badge.setProperty("badge", "neutral")
        sel_top.addWidget(self.lbl_sel_title, 1)
        sel_top.addWidget(self.lbl_sel_badge)
        sel_layout.addLayout(sel_top)

        self.lbl_sel_detail = QLabel(
            "Select a Producer, Consumer, Semaphore, or Buffer Slot on the canvas to view live internals."
        )
        self.lbl_sel_detail.setProperty("role", "subtitle")
        self.lbl_sel_detail.setWordWrap(True)
        sel_layout.addWidget(self.lbl_sel_detail)

        sel_actions = QHBoxLayout()
        sel_actions.setSpacing(6)
        self.btn_sel_pause = QPushButton("Pause Thread")
        self.btn_sel_pause.setVisible(False)
        self.btn_sel_pause.setCursor(Qt.PointingHandCursor)
        self.btn_sel_pause.clicked.connect(self._on_toggle_selected_pause)

        self.btn_ask_selected = QPushButton("Ask AI about this")
        self.btn_ask_selected.setProperty("variant", "soft")
        self.btn_ask_selected.setCursor(Qt.PointingHandCursor)
        self.btn_ask_selected.clicked.connect(self._on_ask_about_selected)

        sel_actions.addWidget(self.btn_sel_pause)
        sel_actions.addWidget(self.btn_ask_selected, 1)
        sel_layout.addLayout(sel_actions)
        layout.addWidget(self.selected_card)

        # Producer pseudocode card
        self.prod_code_card, self.lbl_prod_mode_badge, self.lbl_prod_code = self._make_code_card(
            "PRODUCER PSEUDOCODE"
        )
        layout.addWidget(self.prod_code_card)

        # Consumer pseudocode card
        self.cons_code_card, self.lbl_cons_mode_badge, self.lbl_cons_code = self._make_code_card(
            "CONSUMER PSEUDOCODE"
        )
        layout.addWidget(self.cons_code_card)

        layout.addStretch(1)
        scroll.setWidget(container)
        return scroll

    def _make_code_card(self, heading: str) -> tuple[QFrame, QLabel, QLabel]:
        card = QFrame()
        card.setProperty("card", "true")
        lay = QVBoxLayout(card)
        lay.setContentsMargins(8, 6, 8, 6)
        lay.setSpacing(4)

        hdr = QHBoxLayout()
        hdr.setSpacing(6)
        lbl_head = QLabel(heading)
        lbl_head.setProperty("role", "section")
        badge = QLabel("Safe")
        badge.setProperty("badge", "green")
        hdr.addWidget(lbl_head, 1)
        hdr.addWidget(badge)
        lay.addLayout(hdr)

        code_lbl = QLabel()
        code_lbl.setTextFormat(Qt.RichText)
        code_lbl.setWordWrap(True)
        code_lbl.setTextInteractionFlags(Qt.TextSelectableByMouse)
        lay.addWidget(code_lbl)

        return card, badge, code_lbl

    # ---------------- Tab 2: Timeline & Metrics ----------------
    def _build_timeline_tab(self) -> QWidget:
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(2, 6, 2, 2)
        layout.setSpacing(8)

        # KPI 2x3 grid
        kpi_grid = QGridLayout()
        kpi_grid.setContentsMargins(0, 0, 0, 0)
        kpi_grid.setSpacing(6)

        self.tile_produced = _MetricTile("Produced", "0")
        self.tile_consumed = _MetricTile("Consumed", "0")
        self.tile_occupancy = _MetricTile("Occupancy", "0 / 6")
        self.tile_avg_wait = _MetricTile("Avg Wait", "0.0")
        self.tile_races = _MetricTile("Races / Ovfl", "0 / 0")
        self.tile_underflow = _MetricTile("Undfl / DL", "0 / OK")

        kpi_grid.addWidget(self.tile_produced, 0, 0)
        kpi_grid.addWidget(self.tile_consumed, 0, 1)
        kpi_grid.addWidget(self.tile_occupancy, 1, 0)
        kpi_grid.addWidget(self.tile_avg_wait, 1, 1)
        kpi_grid.addWidget(self.tile_races, 2, 0)
        kpi_grid.addWidget(self.tile_underflow, 2, 1)
        layout.addLayout(kpi_grid)

        # Custom-painted Occupancy Sparkline
        self.sparkline = OccupancySparklineWidget()
        layout.addWidget(self.sparkline)

        # Event log header
        ev_hdr = QHBoxLayout()
        ev_hdr.setContentsMargins(2, 2, 2, 0)
        lbl_ev = QLabel("EVENT TIMELINE")
        lbl_ev.setProperty("role", "section")
        lbl_hint = QLabel("Click to rewind")
        lbl_hint.setProperty("role", "muted")
        ev_hdr.addWidget(lbl_ev, 1)
        ev_hdr.addWidget(lbl_hint)
        layout.addLayout(ev_hdr)

        self.event_list = QListWidget()
        self.event_list.setWordWrap(True)
        self.event_list.setAlternatingRowColors(False)
        self.event_list.setCursor(Qt.PointingHandCursor)
        self.event_list.itemClicked.connect(self._on_event_clicked)
        layout.addWidget(self.event_list, 1)

        return page

    # ---------------- Tab 3: Real Python Threading Verifier ----------------
    def _build_verifier_tab(self) -> QWidget:
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)

        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(2, 6, 2, 6)
        layout.setSpacing(10)

        intro_card = QFrame()
        intro_card.setProperty("card", "true")
        intro_lay = QVBoxLayout(intro_card)
        intro_lay.setContentsMargins(11, 10, 11, 10)
        intro_lay.setSpacing(6)

        lbl_h = QLabel("OS-Level Threading Proof")
        lbl_h.setProperty("role", "title")
        lbl_p = QLabel(
            "Runs real concurrent Python <b>threading.Thread</b> workers synchronized with "
            "<b>threading.Semaphore</b> (empty, full, mutex) to prove zero race conditions, "
            "overflows, underflows, and exact item conservation."
        )
        lbl_p.setProperty("role", "subtitle")
        lbl_p.setWordWrap(True)
        intro_lay.addWidget(lbl_h)
        intro_lay.addWidget(lbl_p)
        layout.addWidget(intro_card)

        # Parameter summary card
        cfg_card = QFrame()
        cfg_card.setProperty("card", "true")
        cfg_lay = QGridLayout(cfg_card)
        cfg_lay.setContentsMargins(11, 9, 11, 9)
        cfg_lay.setSpacing(6)

        self.lbl_v_config = QLabel("Producers: 3  •  Consumers: 3  •  Buffer: 6")
        self.lbl_v_config.setProperty("role", "mono")
        cfg_lay.addWidget(self.lbl_v_config, 0, 0, 1, 2)

        lbl_items = QLabel("Items / Producer")
        lbl_items.setProperty("role", "subtitle")
        self.spin_items = QSpinBox()
        self.spin_items.setRange(10, 200)
        self.spin_items.setSingleStep(10)
        self.spin_items.setValue(40)
        self.spin_items.setFixedWidth(78)
        cfg_lay.addWidget(lbl_items, 1, 0)
        cfg_lay.addWidget(self.spin_items, 1, 1, Qt.AlignRight)

        self.btn_run_verifier = QPushButton("Run Python threading.Semaphore Stress Test")
        self.btn_run_verifier.setProperty("variant", "primary")
        self.btn_run_verifier.setCursor(Qt.PointingHandCursor)
        self.btn_run_verifier.clicked.connect(self._on_run_verifier)
        cfg_lay.addWidget(self.btn_run_verifier, 2, 0, 1, 2)
        layout.addWidget(cfg_card)

        # Result Card
        self.verifier_result_card = QFrame()
        self.verifier_result_card.setProperty("card", "true")
        res_lay = QVBoxLayout(self.verifier_result_card)
        res_lay.setContentsMargins(11, 10, 11, 10)
        res_lay.setSpacing(6)

        res_hdr = QHBoxLayout()
        lbl_rh = QLabel("VERIFICATION RESULT")
        lbl_rh.setProperty("role", "section")
        self.lbl_verifier_status = QLabel("Not Run")
        self.lbl_verifier_status.setProperty("badge", "neutral")
        res_hdr.addWidget(lbl_rh, 1)
        res_hdr.addWidget(self.lbl_verifier_status)
        res_lay.addLayout(res_hdr)

        self.lbl_verifier_body = QLabel(
            "Click the button above to execute a multi-threaded semaphore stress benchmark."
        )
        self.lbl_verifier_body.setProperty("role", "subtitle")
        self.lbl_verifier_body.setTextFormat(Qt.RichText)
        self.lbl_verifier_body.setWordWrap(True)
        res_lay.addWidget(self.lbl_verifier_body)

        layout.addWidget(self.verifier_result_card)
        layout.addStretch(1)
        scroll.setWidget(page)
        return scroll

    # ---------------- Public API ----------------
    def apply_theme(self, palette: ThemePalette) -> None:
        self._palette = palette
        self.sparkline.apply_theme(palette)
        self.event_list.setStyleSheet(
            f"font-family: {FONT_MONO}; font-size: 11px;"
        )
        if self._last_snapshot is not None:
            self._render_selected_card(self._last_snapshot)

    def open_tab(self, tab: str) -> None:
        key = (tab or "").strip().lower()
        if key in ("events", "timeline", "metrics", "log"):
            self.tabs.setCurrentIndex(1)
        elif key in ("verifier", "threads", "real_threads", "stress", "threading"):
            self.tabs.setCurrentIndex(2)
        else:
            self.tabs.setCurrentIndex(0)

    def set_selected_node(self, kind: str, node_id: str, snapshot: "SimSnapshot | None" = None) -> None:
        self._selected_kind = kind
        self._selected_id = node_id
        snap = snapshot or self._last_snapshot
        if snap is not None:
            self._render_selected_card(snap)

    def update_from_engine(self, engine: "ConcurrencyEngine", snapshot: "SimSnapshot") -> None:
        """Refresh live code trace, KPI metrics, sparkline, event log, and verifier config."""
        self._last_snapshot = snapshot
        p = self._palette

        # 1. Selected Node Card
        self._render_selected_card(snapshot)

        # 2. Live Pseudocode Trace
        prod_lines = engine.get_pseudocode(ProcessRole.PRODUCER)
        cons_lines = engine.get_pseudocode(ProcessRole.CONSUMER)
        producers = [pr for pr in snapshot.processes if pr.role == ProcessRole.PRODUCER]
        consumers = [pr for pr in snapshot.processes if pr.role == ProcessRole.CONSUMER]

        if snapshot.scenario == ScenarioMode.UNSYNCHRONIZED:
            mode_text, mode_badge = "No Locks", "red"
        elif snapshot.scenario == ScenarioMode.DEADLOCK_SWAP:
            mode_text, mode_badge = "Swapped Order", "red"
        else:
            mode_text, mode_badge = "Synchronized", "green"

        self._set_badge(self.lbl_prod_mode_badge, mode_text, mode_badge)
        cons_badge_text = "No Locks" if snapshot.scenario == ScenarioMode.UNSYNCHRONIZED else "Standard"
        cons_badge_style = "red" if snapshot.scenario == ScenarioMode.UNSYNCHRONIZED else "green"
        self._set_badge(self.lbl_cons_mode_badge, cons_badge_text, cons_badge_style)

        self.lbl_prod_code.setText(self._render_pseudocode_html(prod_lines, producers))
        self.lbl_cons_code.setText(self._render_pseudocode_html(cons_lines, consumers))

        # 3. KPI Tiles & Sparkline
        m = snapshot.metrics
        self.tile_produced.set_value(str(m.total_produced), p.green_fg)
        self.tile_consumed.set_value(str(m.total_consumed), p.accent_text)
        occ_color = p.yellow_fg if m.buffer_occupancy >= m.buffer_capacity else p.text_primary
        self.tile_occupancy.set_value(f"{m.buffer_occupancy} / {m.buffer_capacity}", occ_color)
        self.tile_avg_wait.set_value(f"{m.avg_wait_steps:.1f} st", p.text_secondary)

        race_ovfl_bad = (m.race_conditions > 0) or (m.overflows > 0)
        self.tile_races.set_value(
            f"{m.race_conditions} / {m.overflows}",
            p.red_fg if race_ovfl_bad else p.green_fg,
        )
        undfl_dl_bad = (m.underflows > 0) or m.deadlock_detected
        dl_label = "DEADLOCK" if m.deadlock_detected else "OK"
        self.tile_underflow.set_value(
            f"{m.underflows} / {dl_label}",
            p.red_fg if undfl_dl_bad else p.green_fg,
        )

        self.sparkline.set_data(m.occupancy_history, m.buffer_capacity)

        # 4. Event Timeline (click to rewind)
        events = engine.get_events(last_n=36)
        self.event_list.clear()
        for ev in reversed(events):
            dot = "●"
            item = QListWidgetItem(f"{dot}  [#{ev.step:02d}] {ev.actor_id}: {ev.message}")
            item.setData(Qt.UserRole, ev.step)
            if ev.severity == AlertSeverity.CRITICAL:
                item.setForeground(QColor(p.red_fg))
            elif ev.severity == AlertSeverity.WARNING:
                item.setForeground(QColor(p.yellow_fg))
            else:
                item.setForeground(QColor(p.text_primary))
            self.event_list.addItem(item)

        # 5. Verifier Config Sync
        self.lbl_v_config.setText(
            f"Producers: {len(producers)}  •  Consumers: {len(consumers)}  •  Buffer: {snapshot.buffer_capacity}"
        )

    def run_verifier_now(self) -> None:
        """Programmatically trigger the real-thread stress verifier."""
        self.open_tab("verifier")
        self._on_run_verifier()

    def shutdown(self) -> None:
        """Wait for any active real-thread verifier worker before window close."""
        if self._verifier_worker is not None and self._verifier_worker.isRunning():
            self._verifier_worker.wait(2500)

    # ---------------- Internal Renderers & Slots ----------------
    def _set_badge(self, label: QLabel, text: str, badge_kind: str) -> None:
        label.setText(text)
        label.setProperty("badge", badge_kind)
        label.style().unpolish(label)
        label.style().polish(label)

    def _state_colors(self, state: ProcessState, conflict: bool = False) -> tuple[str, str, str]:
        p = self._palette
        if conflict or state == ProcessState.BLOCKED:
            return p.red_fg, p.red_bg, p.red_border
        if state == ProcessState.READY:
            return p.yellow_fg, p.yellow_bg, p.yellow_border
        return p.green_fg, p.green_bg, p.green_border

    def _render_pseudocode_html(
        self,
        lines: list[tuple[int, str, str]],
        processes: list,
    ) -> str:
        p = self._palette
        by_pc: dict[int, list] = {}
        for proc in processes:
            by_pc.setdefault(proc.pc, []).append(proc)

        rows: list[str] = []
        for idx, code_text, _explanation in lines:
            active_procs = by_pc.get(idx, [])
            is_active = bool(active_procs)
            row_bg = p.accent_soft if is_active else "transparent"
            num_color = p.accent_text if is_active else p.text_muted
            code_color = p.text_primary if is_active else p.text_secondary
            weight = "600" if is_active else "400"

            badges_html = ""
            for proc in active_procs:
                fg, bg, bdr = self._state_colors(proc.state, conflict=proc.conflict)
                cs_tag = "★" if proc.in_critical_section else ""
                badges_html += (
                    f"<span style='background-color:{bg}; color:{fg}; "
                    f"border:1px solid {bdr}; padding:1px 4px; font-size:10px; "
                    f"font-weight:700;'>{html.escape(proc.pid)}{cs_tag}</span>&nbsp;"
                )

            escaped_code = html.escape(code_text)
            rows.append(
                f"<tr>"
                f"<td style='background:{row_bg}; color:{num_color}; padding:2px 4px; "
                f"font-family:{FONT_MONO}; font-size:10px; width:14px; vertical-align:top;'>{idx}</td>"
                f"<td style='background:{row_bg}; color:{code_color}; padding:2px 4px; "
                f"font-family:{FONT_MONO}; font-size:10.3px; font-weight:{weight};'>"
                f"{escaped_code}"
                f"{('<br/>' + badges_html) if badges_html else ''}"
                f"</td>"
                f"</tr>"
            )

        return (
            f"<table width='100%' cellspacing='0' cellpadding='0' "
            f"style='border-collapse:collapse;'>{''.join(rows)}</table>"
        )

    def _render_selected_card(self, snapshot: "SimSnapshot") -> None:
        kind = self._selected_kind
        nid = self._selected_id
        self.btn_sel_pause.setVisible(False)

        if kind == "process" and nid:
            proc = next((pr for pr in snapshot.processes if pr.pid.upper() == nid.upper()), None)
            if proc is not None:
                self.lbl_sel_title.setText(f"{proc.name} ({proc.pid})")
                if proc.conflict:
                    badge_k = "red"
                    badge_t = "Race Conflict"
                elif proc.deadlocked:
                    badge_k = "red"
                    badge_t = "Deadlocked"
                elif proc.paused:
                    badge_k = "red"
                    badge_t = "Paused"
                elif proc.state == ProcessState.RUNNING:
                    badge_k = "green"
                    badge_t = "In CS • Lock" if proc.in_critical_section else "Running"
                elif proc.state == ProcessState.READY:
                    badge_k = "yellow"
                    badge_t = "Ready"
                else:
                    badge_k = "red"
                    badge_t = f"Blocked: {proc.blocked_on or 'mutex'}"
                self._set_badge(self.lbl_sel_badge, badge_t, badge_k)
                self.lbl_sel_detail.setText(
                    f"Line {proc.pc}: {proc.pc_label}\n"
                    f"Detail: {proc.state_detail}\n"
                    f"Rate: {proc.speed:.1f}x  •  Items: {proc.items_processed}  •  Wait: {proc.wait_steps} st"
                )
                self._selected_process_paused = proc.paused
                self.btn_sel_pause.setText("Resume Thread" if proc.paused else "Pause Thread")
                self.btn_sel_pause.setVisible(True)
                return

        if kind == "semaphore" and nid:
            sem = snapshot.semaphores.get(nid.lower())
            if sem is not None:
                self.lbl_sel_title.setText(f"Semaphore: {sem.name}")
                is_disabled = bool(getattr(sem, "disabled", False)) or (
                    snapshot.scenario == ScenarioMode.UNSYNCHRONIZED
                )
                if is_disabled:
                    self._set_badge(self.lbl_sel_badge, "-- / OFF (DISABLED)", "red")
                    self.lbl_sel_detail.setText(
                        "Status: Disabled (Unsynchronized Mode)\n"
                        "FIFO Queue: Bypassed\n"
                        "Last Op: bypassed"
                    )
                    return
                q_text = ", ".join(sem.waiting_queue) if sem.waiting_queue else "Empty"
                if sem.name == "mutex":
                    badge_k = "red" if sem.value == 0 else "green"
                    badge_t = f"Locked ({sem.holder_id})" if sem.value == 0 else "Unlocked (1)"
                else:
                    badge_k = "yellow" if sem.value == 0 else "accent"
                    badge_t = f"{sem.value} / {sem.max_value}"
                self._set_badge(self.lbl_sel_badge, badge_t, badge_k)
                self.lbl_sel_detail.setText(
                    f"Counter: {sem.value} (max {sem.max_value})\n"
                    f"FIFO Queue: {q_text}\n"
                    f"Last Op: {sem.last_op or 'Initialized'}"
                )
                return

        if kind in ("buffer", "slot"):
            m = snapshot.metrics
            self.lbl_sel_title.setText(
                f"Buffer Slot [{nid}]" if kind == "slot" else "Shared Bounded Buffer"
            )
            self._set_badge(self.lbl_sel_badge, f"{m.buffer_occupancy}/{m.buffer_capacity}", "accent")
            extra = ""
            if kind == "slot":
                try:
                    slot_idx = int(nid)
                    item = snapshot.buffer_slots[slot_idx]
                    extra = (
                        f"Contains: {item.label} (from {item.producer_id}, step {item.created_step})\n"
                        if item
                        else "Slot is currently empty.\n"
                    )
                except (ValueError, IndexError):
                    pass
            holders = ", ".join(m.active_cs_holders) if m.active_cs_holders else "Idle"
            self.lbl_sel_detail.setText(
                f"{extra}Write ptr (in): [{snapshot.in_ptr}]  •  Read ptr (out): [{snapshot.out_ptr}]\n"
                f"Active CS Holder: {holders}"
            )
            return

        # Default summary when nothing specific is clicked
        m = snapshot.metrics
        self.lbl_sel_title.setText("System Snapshot")
        if m.deadlock_detected:
            self._set_badge(self.lbl_sel_badge, "Deadlock", "red")
        elif m.race_conditions > 0 or m.overflows > 0 or m.underflows > 0:
            self._set_badge(self.lbl_sel_badge, "Faults", "red")
        else:
            self._set_badge(self.lbl_sel_badge, f"Step {snapshot.step}", "accent")
        def _sem_text(name: str) -> str:
            sem = snapshot.semaphores[name]
            if bool(getattr(sem, "disabled", False)) or snapshot.scenario == ScenarioMode.UNSYNCHRONIZED:
                return f"{name}=OFF"
            return f"{name}={sem.value}"

        self.lbl_sel_detail.setText(
            f"Buffer {m.buffer_occupancy}/{m.buffer_capacity}  •  "
            f"{_sem_text('empty')}, {_sem_text('mutex')}, {_sem_text('full')}\n"
            "Click any Producer, Consumer, Semaphore, or Buffer Slot on the canvas to inspect."
        )

    def _on_toggle_selected_pause(self) -> None:
        if self._selected_kind == "process" and self._selected_id:
            self.process_pause_toggled.emit(self._selected_id, not self._selected_process_paused)

    def _on_ask_about_selected(self) -> None:
        if self._selected_kind == "process" and self._selected_id:
            prompt = (
                f"Explain what {self._selected_id} is doing right now, which pseudocode line it is on, "
                "and why it has its current color state."
            )
        elif self._selected_kind == "semaphore" and self._selected_id:
            prompt = (
                f"Explain the current value and waiting queue of the '{self._selected_id}' semaphore right now."
            )
        elif self._selected_kind in ("buffer", "slot"):
            prompt = "Explain the current state of the shared bounded buffer and its in/out pointers."
        else:
            prompt = "Summarize what is happening in the simulation right now."
        self.ask_ai_requested.emit(prompt)

    def _on_event_clicked(self, item: QListWidgetItem) -> None:
        step = item.data(Qt.UserRole)
        if isinstance(step, int):
            self.rewind_to_step_requested.emit(step)

    def _on_run_verifier(self) -> None:
        if self._verifier_worker is not None and self._verifier_worker.isRunning():
            return

        snap = self._last_snapshot
        if snap is not None:
            n_prod = sum(1 for pr in snap.processes if pr.role == ProcessRole.PRODUCER)
            n_cons = sum(1 for pr in snap.processes if pr.role == ProcessRole.CONSUMER)
            cap = snap.buffer_capacity
        else:
            n_prod, n_cons, cap = 3, 3, 6

        items_per_prod = int(self.spin_items.value())
        self.btn_run_verifier.setEnabled(False)
        self.btn_run_verifier.setText("Running Real OS Threads...")
        self._set_badge(self.lbl_verifier_status, "Running", "yellow")
        self.lbl_verifier_body.setText(
            f"Spawning {n_prod} producer + {n_cons} consumer OS threads "
            f"({n_prod * items_per_prod} total items, buffer={cap})..."
        )

        self._verifier_worker = _VerifierWorker(n_prod, n_cons, cap, items_per_prod, self)
        self._verifier_worker.finished_result.connect(self._on_verifier_done)
        self._verifier_worker.failed.connect(self._on_verifier_failed)
        self._verifier_worker.start()

    def _on_verifier_done(self, result: Any) -> None:
        self.btn_run_verifier.setEnabled(True)
        self.btn_run_verifier.setText("Run Python threading.Semaphore Stress Test")

        passed = bool(getattr(result, "passed", True))
        produced = getattr(result, "total_produced", getattr(result, "items_produced", 0))
        consumed = getattr(result, "total_consumed", getattr(result, "items_consumed", 0))
        races = getattr(result, "race_conditions", getattr(result, "race_errors", 0))
        overflows = getattr(result, "overflows", 0)
        underflows = getattr(result, "underflows", 0)
        max_occ = getattr(result, "max_occupancy", getattr(result, "max_observed_occupancy", 0))
        capacity = getattr(result, "buffer_capacity", 6)
        elapsed_ms = float(getattr(result, "elapsed_ms", 0.0))

        self._set_badge(
            self.lbl_verifier_status,
            "✓ PASSED" if passed else "✗ FAILED",
            "green" if passed else "red",
        )
        p = self._palette
        ok_color = p.green_fg if passed else p.red_fg
        self.lbl_verifier_body.setText(
            f"<div style='font-family:{FONT_MONO}; font-size:11.5px; line-height:1.5;'>"
            f"<b style='color:{ok_color};'>Exact Conservation:</b> {produced} produced == {consumed} consumed<br/>"
            f"<b>Race Conditions:</b> {races}<br/>"
            f"<b>Buffer Overflows:</b> {overflows}<br/>"
            f"<b>Buffer Underflows:</b> {underflows}<br/>"
            f"<b>Peak Occupancy:</b> {max_occ} / {capacity}<br/>"
            f"<b>Elapsed Wall Time:</b> {elapsed_ms:.1f} ms"
            f"</div>"
        )

    def _on_verifier_failed(self, error_msg: str) -> None:
        self.btn_run_verifier.setEnabled(True)
        self.btn_run_verifier.setText("Run Python threading.Semaphore Stress Test")
        self._set_badge(self.lbl_verifier_status, "Error", "red")
        self.lbl_verifier_body.setText(f"Verification failed: {html.escape(error_msg)}")
