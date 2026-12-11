"""Interactive 2D vector visualization canvas for the OS Concurrency Studio.

Renders the Producer-Consumer Bounded Buffer architecture on a zoomable,
pannable ``QGraphicsScene`` with:
- Left column: Producer thread cards (P1..Pn) with Green/Yellow/Red states,
  active Critical Section lock badges, live pseudocode lines, and progress bars.
- Center top: Semaphore Control Unit (``empty``, ``mutex``, ``full``) with
  live tabular counters, capacity pips, lock graphic, and visible FIFO queues.
- Center bottom: Critical Section chamber & Shared Bounded Buffer circular
  slots with explicit ``IN`` (write) and ``OUT`` (read) pointer callouts.
- Right column: Consumer thread cards (C1..Cn) mirroring Producers.
- Curved Bezier dataflow tracks and 60fps eased flying Item Token animations.
- Viewport-pinned HUD overlays (Top-Left Thread State Key, CPU & Ready Queue strip,
  conditional Alert Banner with "Ask AI to Explain", and Bottom-Right Zoom Pill).
"""

from __future__ import annotations

import math
from typing import Callable, Optional

from PySide6.QtCore import (
    QEasingCurve,
    QPoint,
    QPointF,
    QRectF,
    QSize,
    Qt,
    QVariantAnimation,
    Signal,
)
from PySide6.QtGui import (
    QBrush,
    QColor,
    QFont,
    QFontMetrics,
    QLinearGradient,
    QPainter,
    QPainterPath,
    QPen,
    QPolygonF,
    QRadialGradient,
    QTransform,
    QWheelEvent,
)
from PySide6.QtWidgets import (
    QFrame,
    QGraphicsItem,
    QGraphicsScene,
    QGraphicsSceneContextMenuEvent,
    QGraphicsSceneHoverEvent,
    QGraphicsSceneMouseEvent,
    QGraphicsView,
    QHBoxLayout,
    QLabel,
    QMenu,
    QPushButton,
    QSizePolicy,
    QStyleOptionGraphicsItem,
    QVBoxLayout,
    QWidget,
)

from core.models import (
    BufferItem,
    ProcessRole,
    ProcessSnapshot,
    ProcessState,
    ScenarioMode,
    SemaphoreSnapshot,
    SimSnapshot,
    TransferAnimation,
)
from ui.theme import LIGHT_THEME, ThemePalette

# ---------------------------------------------------------------------------
# Logical Scene Geometry Constants (Precision Engineering Studio Grid)
# ---------------------------------------------------------------------------

SCENE_WIDTH = 1014.0
SCENE_HEIGHT = 760.0
SCENE_RECT = QRectF(0.0, 0.0, SCENE_WIDTH, SCENE_HEIGHT)

# Open top/bottom clearance inside the scene so viewport HUD overlays (including
# a 2-line Alert Banner) never cover diagram cards at default fit_all() zoom.
TOP_HUD_CLEARANCE = 114.0
BOTTOM_HUD_CLEARANCE = 40.0

# Symmetric 3-column horizontal architecture:
#   12 + 222 + 42 + 462 + 42 + 222 + 12 = 1014
LEFT_COL_X = 12.0
COL_CARD_W = 222.0
CENTER_COL_X = 276.0
CENTER_COL_W = 462.0
RIGHT_COL_X = 780.0

# Vertical regions for center column
SEM_BANK_RECT = QRectF(CENTER_COL_X, 114.0, CENTER_COL_W, 206.0)
CONTROL_BUS_TOP = SEM_BANK_RECT.bottom()  # 320.0
CS_FRAME_RECT = QRectF(CENTER_COL_X, 354.0, CENTER_COL_W, 354.0)
BUFFER_STAGE_RECT = QRectF(CENTER_COL_X + 14.0, 404.0, CENTER_COL_W - 28.0, 238.0)
OCCUPANCY_FOOTER_RECT = QRectF(CENTER_COL_X + 14.0, 650.0, CENTER_COL_W - 28.0, 48.0)

# Process column vertical span (aligned cleanly with center bank + buffer)
PROC_HEADER_Y = 114.0
PROC_HEADER_H = 28.0
PROC_AREA_TOP = 154.0
PROC_AREA_BOTTOM = 720.0

# Zoom clamping bounds
MIN_ZOOM_PERCENT = 40.0
MAX_ZOOM_PERCENT = 250.0


# ---------------------------------------------------------------------------
# Typography & Vector Drawing Helpers
# ---------------------------------------------------------------------------


def _scene_font(
    pixel_size: int,
    weight: QFont.Weight = QFont.Weight.Normal,
    mono: bool = False,
) -> QFont:
    """Build a DPI-independent font sized in logical scene pixels."""
    family = "Cascadia Code" if mono else "Segoe UI Variable Text"
    font = QFont(family)
    font.setPixelSize(pixel_size)
    font.setWeight(weight)
    if mono:
        font.setStyleHint(QFont.StyleHint.Monospace)
    else:
        font.setStyleHint(QFont.StyleHint.SansSerif)
    return font


def _qcolor(hex_str: str, alpha: int = 255) -> QColor:
    """Create a QColor from hex string with optional alpha (0..255)."""
    c = QColor(hex_str)
    c.setAlpha(max(0, min(255, alpha)))
    return c


def _contrasting_ink(bg: QColor) -> QColor:
    """Pick dark ink or crisp white for maximum contrast over a filled swatch."""
    luminance = (0.299 * bg.red() + 0.587 * bg.green() + 0.114 * bg.blue()) / 255.0
    return QColor("#0F172A") if luminance > 0.58 else QColor("#FFFFFF")


def _elide_text(font: QFont, text: str, max_width: float) -> str:
    """Gracefully elide text so it never overflows its allocated horizontal slot."""
    if max_width <= 8:
        return ""
    fm = QFontMetrics(font)
    return fm.elidedText(text, Qt.TextElideMode.ElideRight, int(max_width))


def _pill_width(font: QFont, text: str, pad_x: float = 8.0) -> float:
    """Measure exact width needed for a crisp pill badge."""
    fm = QFontMetrics(font)
    return float(fm.horizontalAdvance(text)) + 2.0 * pad_x


def _draw_pill(
    painter: QPainter,
    rect: QRectF,
    text: str,
    bg: QColor,
    fg: QColor,
    border: Optional[QColor] = None,
    font: Optional[QFont] = None,
    radius: Optional[float] = None,
) -> None:
    """Draw a rounded semantic badge pill with centered anti-aliased text."""
    painter.save()
    r = rect.height() / 2.0 if radius is None else radius
    painter.setBrush(bg)
    if border is not None:
        painter.setPen(QPen(border, 1.0))
    else:
        painter.setPen(Qt.PenStyle.NoPen)
    painter.drawRoundedRect(rect, r, r)
    if font is not None:
        painter.setFont(font)
    painter.setPen(fg)
    shown = _elide_text(painter.font(), text, rect.width() - 8.0)
    painter.drawText(rect, Qt.AlignmentFlag.AlignCenter, shown)
    painter.restore()


def _draw_padlock(
    painter: QPainter,
    cx: float,
    cy: float,
    size: float,
    locked: bool,
    color: QColor,
) -> None:
    """Draw a crisp vector padlock icon (open shackle when unlocked)."""
    painter.save()
    body_w = size * 0.72
    body_h = size * 0.50
    body_rect = QRectF(
        cx - body_w / 2.0,
        cy - size * 0.04,
        body_w,
        body_h,
    )

    # Shackle arc
    shackle_w = body_w * 0.58
    shackle_h = size * 0.44
    pen = QPen(color, max(1.8, size * 0.11), Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap)
    painter.setPen(pen)
    painter.setBrush(Qt.BrushStyle.NoBrush)

    shackle_path = QPainterPath()
    sx = cx - shackle_w / 2.0
    sy = body_rect.top() - shackle_h * 0.62
    if locked:
        shackle_path.moveTo(sx, body_rect.top() + 1.0)
        shackle_path.lineTo(sx, sy + shackle_w / 2.0)
        shackle_path.arcTo(
            QRectF(sx, sy, shackle_w, shackle_w),
            180.0,
            -180.0,
        )
        shackle_path.lineTo(sx + shackle_w, body_rect.top() + 1.0)
    else:
        # Open shackle pivoted subtly upward and right
        shift = shackle_w * 0.35
        shackle_path.moveTo(sx + shift, body_rect.top() + 1.0)
        shackle_path.lineTo(sx + shift, sy + shackle_w / 2.0 - 2.0)
        shackle_path.arcTo(
            QRectF(sx + shift, sy - 2.0, shackle_w, shackle_w),
            180.0,
            -180.0,
        )
        shackle_path.lineTo(sx + shift + shackle_w, body_rect.top() - 4.0)
    painter.drawPath(shackle_path)

    # Lock body
    painter.setPen(Qt.PenStyle.NoPen)
    painter.setBrush(color)
    painter.drawRoundedRect(body_rect, size * 0.14, size * 0.14)

    # Keyhole
    key_col = _contrasting_ink(color)
    painter.setBrush(key_col)
    hole_r = max(1.3, size * 0.085)
    hole_cy = body_rect.center().y() - size * 0.03
    painter.drawEllipse(QPointF(cx, hole_cy), hole_r, hole_r)
    painter.drawRoundedRect(
        QRectF(cx - hole_r * 0.55, hole_cy, hole_r * 1.1, body_h * 0.36),
        0.8,
        0.8,
    )
    painter.restore()


def _semantic_colors(
    state: ProcessState, palette: ThemePalette, force_red: bool = False
) -> tuple[QColor, QColor, QColor]:
    """Return (fg, bg, border) colors for Green (Running) / Yellow (Ready) / Red (Blocked)."""
    if force_red or state == ProcessState.BLOCKED:
        return (
            QColor(palette.red_fg),
            QColor(palette.red_bg),
            QColor(palette.red_border),
        )
    if state == ProcessState.READY:
        return (
            QColor(palette.yellow_fg),
            QColor(palette.yellow_bg),
            QColor(palette.yellow_border),
        )
    return (
        QColor(palette.green_fg),
        QColor(palette.green_bg),
        QColor(palette.green_border),
    )


def _cubic_bezier_point(
    p0: QPointF, p1: QPointF, p2: QPointF, p3: QPointF, t: float
) -> QPointF:
    """Evaluate a cubic Bezier curve at parameter t in [0, 1]."""
    u = 1.0 - t
    tt = t * t
    uu = u * u
    uuu = uu * u
    ttt = tt * t
    x = uuu * p0.x() + 3.0 * uu * t * p1.x() + 3.0 * u * tt * p2.x() + ttt * p3.x()
    y = uuu * p0.y() + 3.0 * uu * t * p1.y() + 3.0 * u * tt * p2.y() + ttt * p3.y()
    return QPointF(x, y)


# ---------------------------------------------------------------------------
# Custom QGraphicsScene with Architectural Dot Grid
# ---------------------------------------------------------------------------


class ConcurrencyScene(QGraphicsScene):
    """Precision dot-grid drafting canvas supporting Light and Dark themes."""

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(SCENE_RECT, parent)
        self._palette: ThemePalette = LIGHT_THEME

    def set_palette(self, palette: ThemePalette) -> None:
        self._palette = palette
        self.invalidate(self.sceneRect(), QGraphicsScene.SceneLayer.BackgroundLayer)
        self.update()

    def drawBackground(self, painter: QPainter, rect: QRectF) -> None:
        painter.save()
        painter.fillRect(rect, QColor(self._palette.bg_canvas))

        # Subtle architectural dot grid across the visible viewport rect
        grid_step = 24
        left = int(math.floor(rect.left() / grid_step)) * grid_step
        top = int(math.floor(rect.top() / grid_step)) * grid_step
        right = int(math.ceil(rect.right()))
        bottom = int(math.ceil(rect.bottom()))

        dot_color = QColor(self._palette.canvas_grid)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(dot_color)

        # Draw dots cleanly; keep performant even when zoomed out
        if (right - left) * (bottom - top) < 4_500_000:
            r = 1.25
            y = top
            while y <= bottom:
                x = left
                while x <= right:
                    painter.drawEllipse(QPointF(float(x), float(y)), r, r)
                    x += grid_step
                y += grid_step

        # Delicate drafting corner ticks around the active diagram workspace
        frame = QRectF(6.0, 106.0, SCENE_WIDTH - 12.0, SCENE_HEIGHT - 138.0)
        tick_col = _qcolor(self._palette.border_strong, 110)
        painter.setPen(QPen(tick_col, 1.0))
        tick = 10.0
        for cx, cy, dx, dy in (
            (frame.left(), frame.top(), 1, 1),
            (frame.right(), frame.top(), -1, 1),
            (frame.left(), frame.bottom(), 1, -1),
            (frame.right(), frame.bottom(), -1, -1),
        ):
            painter.drawLine(QPointF(cx, cy), QPointF(cx + dx * tick, cy))
            painter.drawLine(QPointF(cx, cy), QPointF(cx, cy + dy * tick))

        painter.restore()


# ---------------------------------------------------------------------------
# Backdrop Layer: Column Headers, Bezier Dataflow Tracks & Control Bus
# ---------------------------------------------------------------------------


class FlowTrackLayer(QGraphicsItem):
    """Paints column headers, curved Producer/Consumer dataflow tracks, and semaphore control bus."""

    def __init__(self) -> None:
        super().__init__()
        self.setZValue(1.0)
        self._palette: ThemePalette = LIGHT_THEME
        self._snapshot: Optional[SimSnapshot] = None
        self._producer_anchors: dict[str, QPointF] = {}
        self._consumer_anchors: dict[str, QPointF] = {}
        self._sem_bottom_anchors: dict[str, QPointF] = {}

    def boundingRect(self) -> QRectF:
        return SCENE_RECT

    def set_palette(self, palette: ThemePalette) -> None:
        self._palette = palette
        self.update()

    def update_layout(
        self,
        snapshot: Optional[SimSnapshot],
        producer_anchors: dict[str, QPointF],
        consumer_anchors: dict[str, QPointF],
        sem_bottom_anchors: dict[str, QPointF],
    ) -> None:
        self._snapshot = snapshot
        self._producer_anchors = dict(producer_anchors)
        self._consumer_anchors = dict(consumer_anchors)
        self._sem_bottom_anchors = dict(sem_bottom_anchors)
        self.update()

    def paint(
        self,
        painter: QPainter,
        option: QStyleOptionGraphicsItem,
        widget: Optional[QWidget] = None,
    ) -> None:
        painter.save()
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        p = self._palette
        snap = self._snapshot

        # 1. Column Section Headers (PRODUCERS & CONSUMERS)
        producers = [
            pr for pr in (snap.processes if snap else ()) if pr.role == ProcessRole.PRODUCER
        ]
        consumers = [
            pr for pr in (snap.processes if snap else ()) if pr.role == ProcessRole.CONSUMER
        ]
        self._paint_column_header(
            painter,
            QRectF(LEFT_COL_X, PROC_HEADER_Y, COL_CARD_W, PROC_HEADER_H),
            "PRODUCERS",
            f"{len(producers)} thread{'s' if len(producers) != 1 else ''}",
            QColor(p.accent),
        )
        self._paint_column_header(
            painter,
            QRectF(RIGHT_COL_X, PROC_HEADER_Y, COL_CARD_W, PROC_HEADER_H),
            "CONSUMERS",
            f"{len(consumers)} thread{'s' if len(consumers) != 1 else ''}",
            QColor(p.green_fg),
        )

        # 2. Curved Bezier Flow Tracks (Producers -> Buffer -> Consumers)
        proc_map = {pr.pid: pr for pr in (snap.processes if snap else ())}
        latest = snap.latest_transfer if snap else None

        self._paint_flow_bundle(
            painter,
            anchors=self._producer_anchors,
            is_producer=True,
            proc_map=proc_map,
            latest=latest,
        )
        self._paint_flow_bundle(
            painter,
            anchors=self._consumer_anchors,
            is_producer=False,
            proc_map=proc_map,
            latest=latest,
        )

        # Subtle corridor flow direction labels aligned with column headers (always clear of curves)
        dir_font = _scene_font(8, QFont.Weight.DemiBold)
        dir_font.setLetterSpacing(QFont.SpacingType.AbsoluteSpacing, 0.5)
        painter.setFont(dir_font)
        painter.setPen(_qcolor(p.text_muted, 200))
        corridor_w = CENTER_COL_X - (LEFT_COL_X + COL_CARD_W)
        painter.drawText(
            QRectF(LEFT_COL_X + COL_CARD_W, PROC_HEADER_Y + 5.0, corridor_w, 18.0),
            Qt.AlignmentFlag.AlignCenter,
            "WRITE→",
        )
        painter.drawText(
            QRectF(CENTER_COL_X + CENTER_COL_W, PROC_HEADER_Y + 5.0, corridor_w, 18.0),
            Qt.AlignmentFlag.AlignCenter,
            "READ→",
        )

        # 3. Control Bus from Semaphores -> Critical Section
        self._paint_control_bus(painter)

        painter.restore()

    def _paint_column_header(
        self,
        painter: QPainter,
        rect: QRectF,
        title: str,
        count_label: str,
        dot_color: QColor,
    ) -> None:
        p = self._palette
        # Subtle status dot
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(dot_color)
        painter.drawEllipse(QPointF(rect.left() + 6.0, rect.center().y()), 3.5, 3.5)

        # Section title
        title_font = _scene_font(11, QFont.Weight.Bold)
        title_font.setLetterSpacing(QFont.SpacingType.AbsoluteSpacing, 1.1)
        painter.setFont(title_font)
        painter.setPen(QColor(p.text_secondary))
        painter.drawText(
            QRectF(rect.left() + 16.0, rect.top(), 130.0, rect.height()),
            Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft,
            title,
        )

        # Count badge pill
        badge_font = _scene_font(10, QFont.Weight.DemiBold, mono=True)
        bw = max(56.0, _pill_width(badge_font, count_label, 7.0))
        badge_rect = QRectF(rect.right() - bw, rect.center().y() - 9.5, bw, 19.0)
        _draw_pill(
            painter,
            badge_rect,
            count_label,
            QColor(p.bg_card_elevated),
            QColor(p.text_secondary),
            QColor(p.border),
            badge_font,
            radius=9.5,
        )

        # Crisp hairline separator
        painter.setPen(QPen(QColor(p.border), 1.0))
        painter.drawLine(
            QPointF(rect.left(), rect.bottom() + 4.0),
            QPointF(rect.right(), rect.bottom() + 4.0),
        )

    def _paint_flow_bundle(
        self,
        painter: QPainter,
        anchors: dict[str, QPointF],
        is_producer: bool,
        proc_map: dict[str, ProcessSnapshot],
        latest: Optional[TransferAnimation],
    ) -> None:
        if not anchors:
            return
        p = self._palette
        ordered = sorted(anchors.items(), key=lambda kv: kv[1].y())
        count = len(ordered)
        port_center_y = BUFFER_STAGE_RECT.center().y()
        port_spread = min(130.0, max(24.0, (count - 1) * 26.0))

        for idx, (pid, proc_pt) in enumerate(ordered):
            frac = 0.0 if count == 1 else (idx / (count - 1) - 0.5)
            port_y = port_center_y + frac * port_spread
            if is_producer:
                start = proc_pt
                end = QPointF(CENTER_COL_X, port_y)
                c1 = QPointF(start.x() + 23.0, start.y())
                c2 = QPointF(end.x() - 23.0, end.y())
            else:
                start = QPointF(CENTER_COL_X + CENTER_COL_W, port_y)
                end = proc_pt
                c1 = QPointF(start.x() + 23.0, start.y())
                c2 = QPointF(end.x() - 23.0, end.y())

            path = QPainterPath(start)
            path.cubicTo(c1, c2, end)

            proc = proc_map.get(pid)
            is_transfer_actor = (
                latest is not None
                and ((is_producer and latest.source_id == pid) or (not is_producer and latest.target_id == pid))
            )
            is_in_cs = bool(proc and proc.in_critical_section)
            is_conflict = bool(proc and proc.conflict)

            if is_conflict:
                stroke = QColor(p.red_fg)
                width = 2.4
            elif is_in_cs or is_transfer_actor:
                stroke = QColor(p.accent) if is_producer else QColor(p.green_fg)
                width = 2.2
            else:
                stroke = _qcolor(p.border_strong, 145)
                width = 1.35

            painter.setBrush(Qt.BrushStyle.NoBrush)
            pen = QPen(stroke, width, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap)
            painter.setPen(pen)
            painter.drawPath(path)

            # Port terminal dot on process end and subtle directional chevron on destination
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(stroke)
            painter.drawEllipse(start, 2.6 if (is_in_cs or is_transfer_actor) else 2.0, 2.6 if (is_in_cs or is_transfer_actor) else 2.0)

            # Arrowhead pointing right into destination port
            tip = end
            arrow_len = 6.5 if (is_in_cs or is_transfer_actor) else 5.2
            arrow_half = 3.4 if (is_in_cs or is_transfer_actor) else 2.7
            poly = QPolygonF(
                [
                    tip,
                    QPointF(tip.x() - arrow_len, tip.y() - arrow_half),
                    QPointF(tip.x() - arrow_len, tip.y() + arrow_half),
                ]
            )
            painter.drawPolygon(poly)

    def _paint_control_bus(self, painter: QPainter) -> None:
        p = self._palette
        snap = self._snapshot
        is_unsync = snap is not None and snap.scenario == ScenarioMode.UNSYNCHRONIZED
        is_deadlock_mode = snap is not None and snap.scenario == ScenarioMode.DEADLOCK_SWAP
        is_deadlocked = bool(snap and snap.metrics.deadlock_detected)
        mutex_snap = snap.semaphores.get("mutex") if snap else None
        mutex_locked = mutex_snap is not None and mutex_snap.value == 0

        top_y = CONTROL_BUS_TOP
        bot_y = CS_FRAME_RECT.top()
        mid_y = (top_y + bot_y) / 2.0

        labels = {"empty": "empty", "mutex": "mutex", "full": "full"}
        for name in ("empty", "mutex", "full"):
            anchor = self._sem_bottom_anchors.get(name)
            if anchor is None:
                continue
            x = anchor.x()
            if is_unsync:
                line_col = _qcolor(p.border_strong, 100)
                pen_style = Qt.PenStyle.DotLine
                pen_w = 1.2
            elif name == "mutex" and (is_deadlocked or (snap and len(snap.metrics.active_cs_holders) > 1)):
                line_col = QColor(p.red_fg)
                pen_style = Qt.PenStyle.SolidLine
                pen_w = 2.2
            elif name == "mutex" and mutex_locked:
                line_col = QColor(p.accent)
                pen_style = Qt.PenStyle.SolidLine
                pen_w = 2.0
            else:
                line_col = _qcolor(p.border_strong, 190)
                pen_style = Qt.PenStyle.DashLine
                pen_w = 1.35

            painter.setPen(QPen(line_col, pen_w, pen_style))
            painter.drawLine(QPointF(x, top_y + 2.0), QPointF(x, bot_y - 5.0))

            # Downward arrowhead into Critical Section
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(line_col)
            arrow = QPolygonF(
                [
                    QPointF(x, bot_y - 1.0),
                    QPointF(x - 3.8, bot_y - 7.5),
                    QPointF(x + 3.8, bot_y - 7.5),
                ]
            )
            painter.drawPolygon(arrow)

            # Tiny semantic bus pill
            if not is_unsync:
                lbl_font = _scene_font(9, QFont.Weight.DemiBold, mono=True)
                txt = labels[name]
                w = _pill_width(lbl_font, txt, 6.0)
                _draw_pill(
                    painter,
                    QRectF(x - w / 2.0, mid_y - 8.5, w, 17.0),
                    txt,
                    QColor(p.bg_canvas),
                    QColor(p.red_fg if (name == "mutex" and is_deadlocked) else p.text_muted),
                    QColor(p.border),
                    lbl_font,
                    radius=8.5,
                )

        # In Unsynchronized mode, clearly mark the control bus as bypassed
        if is_unsync:
            warn_font = _scene_font(9, QFont.Weight.Bold, mono=True)
            txt = "✕  SEMAPHORE GATES BYPASSED — DIRECT UNSAFE ACCESS"
            w = _pill_width(warn_font, txt, 10.0)
            cx = CENTER_COL_X + CENTER_COL_W / 2.0
            _draw_pill(
                painter,
                QRectF(cx - w / 2.0, mid_y - 10.0, w, 20.0),
                txt,
                QColor(p.red_bg),
                QColor(p.red_fg),
                QColor(p.red_border),
                warn_font,
                radius=10.0,
            )
        elif is_deadlock_mode:
            # Draw subtle swapped-order cue between empty and mutex control traces
            e_pt = self._sem_bottom_anchors.get("empty")
            m_pt = self._sem_bottom_anchors.get("mutex")
            if e_pt and m_pt:
                cx = (e_pt.x() + m_pt.x()) / 2.0
                swap_font = _scene_font(8, QFont.Weight.Bold, mono=True)
                txt = "⇄ SWAPPED"
                w = _pill_width(swap_font, txt, 5.0)
                _draw_pill(
                    painter,
                    QRectF(cx - w / 2.0, mid_y - 8.0, w, 16.0),
                    txt,
                    QColor(p.red_bg if is_deadlocked else p.yellow_bg),
                    QColor(p.red_fg if is_deadlocked else p.yellow_fg),
                    QColor(p.red_border if is_deadlocked else p.yellow_border),
                    swap_font,
                    radius=8.0,
                )


# ---------------------------------------------------------------------------
# Process Card Item (Producer / Consumer)
# ---------------------------------------------------------------------------


class ProcessNodeItem(QGraphicsItem):
    """Refined rounded card representing a single Producer or Consumer thread."""

    def __init__(
        self,
        snapshot: ProcessSnapshot,
        card_height: float,
        palette: ThemePalette,
        on_select: Callable[[str, str], None],
        on_ask_ai: Callable[[str], None],
        on_focus: Callable[[str], None],
        on_fit_all: Callable[[], None],
    ) -> None:
        super().__init__()
        self._snapshot = snapshot
        self._width = COL_CARD_W
        self._height = card_height
        self._palette = palette
        self._selected_state = False
        self._hovered = False
        self._on_select = on_select
        self._on_ask_ai = on_ask_ai
        self._on_focus = on_focus
        self._on_fit_all = on_fit_all

        self.setZValue(10.0)
        self.setAcceptHoverEvents(True)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self._sync_tooltip()

    @property
    def pid(self) -> str:
        return self._snapshot.pid

    def boundingRect(self) -> QRectF:
        # Include slight bleed for shadow and selection glow
        return QRectF(-4.0, -4.0, self._width + 8.0, self._height + 10.0)

    def card_rect(self) -> QRectF:
        return QRectF(0.0, 0.0, self._width, self._height)

    def flow_anchor(self) -> QPointF:
        """Scene point where the curved Bezier track attaches to this card."""
        if self._snapshot.role == ProcessRole.PRODUCER:
            return self.mapToScene(QPointF(self._width, self._height / 2.0))
        return self.mapToScene(QPointF(0.0, self._height / 2.0))

    def set_card_height(self, height: float) -> None:
        if abs(height - self._height) > 0.25:
            self.prepareGeometryChange()
            self._height = height
            self.update()

    def set_data(self, snapshot: ProcessSnapshot, palette: ThemePalette) -> None:
        self._snapshot = snapshot
        self._palette = palette
        self._sync_tooltip()
        self.update()

    def set_selected_state(self, selected: bool) -> None:
        if self._selected_state != selected:
            self._selected_state = selected
            self.update()

    def _sync_tooltip(self) -> None:
        s = self._snapshot
        role_word = "Produced" if s.role == ProcessRole.PRODUCER else "Consumed"
        cs_text = " | IN CRITICAL SECTION" if s.in_critical_section else ""
        self.setToolTip(
            f"{s.name} ({s.pid}) — {s.state_detail}{cs_text}\n"
            f"Line: {s.pc_label}\n"
            f"Speed: {s.speed:.1f}x | {role_word}: {s.items_processed} | Wait steps: {s.wait_steps}\n"
            f"Click to inspect · Double-click to ask AI"
        )

    def _state_badge_text(self) -> str:
        s = self._snapshot
        if s.conflict:
            return "Race Conflict"
        if s.deadlocked:
            return "Deadlocked"
        if s.paused:
            return "Paused"
        if s.state == ProcessState.BLOCKED:
            target = s.blocked_on or "mutex"
            return f"Blocked: {target}"
        if s.state == ProcessState.READY:
            return "Ready"
        return "Running"

    def paint(
        self,
        painter: QPainter,
        option: QStyleOptionGraphicsItem,
        widget: Optional[QWidget] = None,
    ) -> None:
        painter.save()
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        p = self._palette
        s = self._snapshot
        rect = self.card_rect()
        radius = 10.0

        force_red = s.conflict or s.deadlocked or s.paused
        fg, bg_tint, border_tint = _semantic_colors(s.state, p, force_red=force_red)

        # Soft architectural drop shadow (pure vector — crisp at any zoom)
        shadow_alpha = 26 if p.name == "light" else 75
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor(0, 0, 0, shadow_alpha))
        painter.drawRoundedRect(rect.translated(0.0, 2.2), radius, radius)

        # Card surface fill
        card_fill = QColor(p.bg_card)
        if s.conflict or s.deadlocked:
            # Subtle crimson wash so hazards pop immediately
            card_fill = QColor(p.red_bg)
        elif s.in_critical_section:
            card_fill = QColor(p.cs_bg) if p.name == "light" else QColor(p.bg_card)

        if self._selected_state:
            # Crisp selection halo
            painter.setPen(QPen(_qcolor(p.accent, 65), 5.0))
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.drawRoundedRect(rect, radius, radius)

        # Card border color
        if self._selected_state:
            border_pen = QPen(QColor(p.accent), 2.0)
        elif s.conflict or s.deadlocked:
            border_pen = QPen(QColor(p.red_fg), 1.6)
        elif s.in_critical_section:
            border_pen = QPen(QColor(p.accent), 1.6)
        elif self._hovered:
            border_pen = QPen(QColor(p.border_strong), 1.4)
        else:
            border_pen = QPen(QColor(p.border), 1.1)

        painter.setBrush(card_fill)
        painter.setPen(border_pen)
        painter.drawRoundedRect(rect, radius, radius)

        # Left 4px semantic status bar clipped cleanly to the rounded card contour
        painter.save()
        clip_path = QPainterPath()
        clip_path.addRoundedRect(rect.adjusted(0.5, 0.5, -0.5, -0.5), radius - 0.5, radius - 0.5)
        painter.setClipPath(clip_path)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(fg)
        painter.drawRect(QRectF(0.0, 0.0, 4.5, self._height))
        painter.restore()

        # ---------------- Row 1: Dot + PID + Title + Speed/Count ----------------
        row1_y = 8.0
        dot_center = QPointF(16.5, row1_y + 10.0)
        # Glowing status halo
        halo = QRadialGradient(dot_center, 8.5)
        halo.setColorAt(0.0, _qcolor(fg.name(), 110))
        halo.setColorAt(1.0, _qcolor(fg.name(), 0))
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(halo)
        painter.drawEllipse(dot_center, 8.5, 8.5)
        # Solid inner status dot
        painter.setBrush(fg)
        painter.drawEllipse(dot_center, 4.0, 4.0)

        # Bold PID pill
        pid_font = _scene_font(11, QFont.Weight.Bold, mono=True)
        pid_rect = QRectF(26.0, row1_y + 0.5, 29.0, 19.0)
        _draw_pill(painter, pid_rect, s.pid, bg_tint, fg, border_tint, pid_font, radius=6.0)

        # Process name title
        title_font = _scene_font(12, QFont.Weight.DemiBold)
        painter.setFont(title_font)
        painter.setPen(QColor(p.text_primary))
        meta_text = f"{s.speed:.1f}x · ×{s.items_processed}"
        meta_font = _scene_font(10, QFont.Weight.Medium, mono=True)
        meta_w = float(QFontMetrics(meta_font).horizontalAdvance(meta_text)) + 4.0
        title_max_w = max(40.0, self._width - 60.0 - meta_w - 12.0)
        painter.drawText(
            QRectF(60.0, row1_y, title_max_w, 20.0),
            Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft,
            _elide_text(title_font, s.name, title_max_w),
        )

        # Right-aligned speed + processed counter
        painter.setFont(meta_font)
        painter.setPen(QColor(p.text_secondary))
        painter.drawText(
            QRectF(self._width - meta_w - 10.0, row1_y, meta_w, 20.0),
            Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignRight,
            meta_text,
        )

        # ---------------- Row 2: State Badge + Optional CS / Mutex Badge --------
        row2_y = 33.0
        badge_font = _scene_font(10, QFont.Weight.DemiBold)
        inner_left = 13.0
        inner_right = self._width - 10.0

        # Secondary right-side lock badge if inside CS or holding mutex
        right_badge_w = 0.0
        if s.in_critical_section and s.conflict:
            lock_txt = "CS RACE!"
            lock_font = _scene_font(9, QFont.Weight.Bold, mono=True)
            right_badge_w = _pill_width(lock_font, lock_txt, 6.0)
            _draw_pill(
                painter,
                QRectF(inner_right - right_badge_w, row2_y, right_badge_w, 19.0),
                lock_txt,
                QColor(p.red_fg),
                QColor("#FFFFFF"),
                None,
                lock_font,
                radius=6.0,
            )
        elif s.in_critical_section:
            lock_txt = "IN CS • LOCK"
            lock_font = _scene_font(9, QFont.Weight.Bold, mono=True)
            right_badge_w = _pill_width(lock_font, lock_txt, 6.0)
            _draw_pill(
                painter,
                QRectF(inner_right - right_badge_w, row2_y, right_badge_w, 19.0),
                lock_txt,
                QColor(p.accent),
                QColor("#FFFFFF"),
                None,
                lock_font,
                radius=6.0,
            )
        elif s.holding_mutex:
            lock_txt = "HOLDS MUTEX"
            lock_font = _scene_font(9, QFont.Weight.Bold, mono=True)
            right_badge_w = _pill_width(lock_font, lock_txt, 6.0)
            _draw_pill(
                painter,
                QRectF(inner_right - right_badge_w, row2_y, right_badge_w, 19.0),
                lock_txt,
                QColor(p.red_bg if s.deadlocked else p.accent_soft),
                QColor(p.red_fg if s.deadlocked else p.accent_text),
                QColor(p.red_border if s.deadlocked else p.accent),
                lock_font,
                radius=6.0,
            )

        state_txt = self._state_badge_text()
        avail_state_w = (inner_right - inner_left) - (right_badge_w + 6.0 if right_badge_w > 0 else 0.0)
        state_w = min(avail_state_w, max(62.0, _pill_width(badge_font, state_txt, 8.0)))
        _draw_pill(
            painter,
            QRectF(inner_left, row2_y, state_w, 19.0),
            state_txt,
            bg_tint,
            fg,
            border_tint,
            badge_font,
            radius=9.5,
        )

        # ---------------- Row 3: Live Monospace Pseudocode Line -----------------
        code_h = 18.0
        code_y = self._height - 26.5
        code_rect = QRectF(inner_left, code_y, self._width - inner_left - 10.0, code_h)
        painter.setPen(Qt.PenStyle.NoPen)
        code_bg = QColor(p.bg_card_elevated) if not (s.conflict or s.deadlocked) else _qcolor(p.bg_card, 190)
        painter.setBrush(code_bg)
        painter.drawRoundedRect(code_rect, 5.0, 5.0)

        # Optional live carried item badge (#07) docked cleanly on right of code strip
        item_chip_reserve = 0.0
        if s.current_item is not None:
            it = s.current_item
            it_font = _scene_font(9, QFont.Weight.Bold, mono=True)
            it_w = max(28.0, min(42.0, _pill_width(it_font, it.label, 5.0)))
            swatch = QColor(p.item_colors[it.color_index % len(p.item_colors)])
            it_rect = QRectF(code_rect.right() - it_w - 2.0, code_rect.top() + 1.5, it_w, code_h - 3.0)
            _draw_pill(
                painter,
                it_rect,
                it.label,
                swatch,
                _contrasting_ink(swatch),
                None,
                it_font,
                radius=4.0,
            )
            item_chip_reserve = it_w + 6.0

        code_font = _scene_font(10, QFont.Weight.Medium, mono=True)
        painter.setFont(code_font)
        painter.setPen(QColor(p.text_primary if s.in_critical_section else p.text_secondary))
        code_line = f"→ {s.pc_label}"
        text_avail = max(40.0, code_rect.width() - 12.0 - item_chip_reserve)
        painter.drawText(
            QRectF(code_rect.left() + 6.0, code_rect.top(), text_avail, code_rect.height()),
            Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft,
            _elide_text(code_font, code_line, text_avail),
        )

        # ---------------- Bottom Hairline Work Progress Bar ---------------------
        prog_y = self._height - 5.5
        prog_rect = QRectF(inner_left, prog_y, self._width - inner_left - 10.0, 3.0)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(_qcolor(p.border, 160))
        painter.drawRoundedRect(prog_rect, 1.5, 1.5)

        frac = max(0.0, min(1.0, float(s.progress)))
        if frac > 0.01:
            fill_rect = QRectF(prog_rect.left(), prog_rect.top(), prog_rect.width() * frac, 3.0)
            painter.setBrush(QColor(p.accent) if s.in_critical_section else fg)
            painter.drawRoundedRect(fill_rect, 1.5, 1.5)

        painter.restore()

    def hoverEnterEvent(self, event: QGraphicsSceneHoverEvent) -> None:
        self._hovered = True
        self.update()
        super().hoverEnterEvent(event)

    def hoverLeaveEvent(self, event: QGraphicsSceneHoverEvent) -> None:
        self._hovered = False
        self.update()
        super().hoverLeaveEvent(event)

    def mousePressEvent(self, event: QGraphicsSceneMouseEvent) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            self._on_select("process", self._snapshot.pid)
            event.accept()
            return
        super().mousePressEvent(event)

    def mouseDoubleClickEvent(self, event: QGraphicsSceneMouseEvent) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            s = self._snapshot
            self._on_ask_ai(
                f"Explain what {s.name} ({s.pid}) is doing right now and why it is in this state."
            )
            event.accept()
            return
        super().mouseDoubleClickEvent(event)

    def contextMenuEvent(self, event: QGraphicsSceneContextMenuEvent) -> None:
        s = self._snapshot
        menu = QMenu()
        ask_act = menu.addAction(f"Ask AI about {s.pid} ({s.name})")
        focus_act = menu.addAction(f"Focus camera on {s.pid}")
        menu.addSeparator()
        fit_act = menu.addAction("Fit Entire Diagram")
        chosen = menu.exec(event.screenPos())
        if chosen == ask_act:
            self._on_ask_ai(
                f"Explain what {s.name} ({s.pid}) is doing right now and why it is in this state."
            )
        elif chosen == focus_act:
            self._on_focus(s.pid)
        elif chosen == fit_act:
            self._on_fit_all()


# ---------------------------------------------------------------------------
# Semaphore Control Unit Frame & Individual Instrument Cards
# ---------------------------------------------------------------------------


class SemaphoreBankFrameItem(QGraphicsItem):
    """Outer precision chassis housing the empty, mutex, and full semaphore instruments."""

    def __init__(self, palette: ThemePalette) -> None:
        super().__init__()
        self._palette = palette
        self._scenario: ScenarioMode = ScenarioMode.SYNCHRONIZED
        self._deadlocked: bool = False
        self.setZValue(4.0)

    def boundingRect(self) -> QRectF:
        return SEM_BANK_RECT.adjusted(-3.0, -3.0, 3.0, 6.0)

    def set_data(self, scenario: ScenarioMode, deadlocked: bool, palette: ThemePalette) -> None:
        self._scenario = scenario
        self._deadlocked = deadlocked
        self._palette = palette
        self.update()

    def paint(
        self,
        painter: QPainter,
        option: QStyleOptionGraphicsItem,
        widget: Optional[QWidget] = None,
    ) -> None:
        painter.save()
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        p = self._palette
        r = SEM_BANK_RECT

        is_unsync = self._scenario == ScenarioMode.UNSYNCHRONIZED
        is_swap = self._scenario == ScenarioMode.DEADLOCK_SWAP

        # Subtle chassis shadow
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor(0, 0, 0, 18 if p.name == "light" else 65))
        painter.drawRoundedRect(r.translated(0.0, 2.0), 12.0, 12.0)

        # Chassis fill & border
        fill = QColor(p.bg_panel)
        if is_unsync:
            border_pen = QPen(QColor(p.red_border), 1.3, Qt.PenStyle.DashLine)
        elif self._deadlocked:
            border_pen = QPen(QColor(p.red_fg), 1.6)
        elif is_swap:
            border_pen = QPen(QColor(p.yellow_border), 1.4)
        else:
            border_pen = QPen(QColor(p.border), 1.1)

        painter.setBrush(fill)
        painter.setPen(border_pen)
        painter.drawRoundedRect(r, 12.0, 12.0)

        # Header strip
        dot_col = (
            QColor(p.red_fg)
            if (is_unsync or self._deadlocked)
            else (QColor(p.yellow_fg) if is_swap else QColor(p.green_fg))
        )
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(dot_col)
        painter.drawEllipse(QPointF(r.left() + 16.0, r.top() + 20.0), 3.6, 3.6)

        hdr_font = _scene_font(11, QFont.Weight.Bold)
        hdr_font.setLetterSpacing(QFont.SpacingType.AbsoluteSpacing, 1.0)
        painter.setFont(hdr_font)
        painter.setPen(QColor(p.text_secondary))
        painter.drawText(
            QRectF(r.left() + 26.0, r.top() + 8.0, 230.0, 24.0),
            Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft,
            "SEMAPHORE CONTROL UNIT",
        )

        # Right-side mode badge pill
        pill_font = _scene_font(9, QFont.Weight.Bold, mono=True)
        if is_unsync:
            txt = "DISABLED — UNSAFE"
            p_bg, p_fg, p_bd = QColor(p.red_bg), QColor(p.red_fg), QColor(p.red_border)
        elif self._deadlocked:
            txt = "DEADLOCKED — CIRCULAR WAIT"
            p_bg, p_fg, p_bd = QColor(p.red_bg), QColor(p.red_fg), QColor(p.red_border)
        elif is_swap:
            txt = "SWAPPED WAIT ORDER!"
            p_bg, p_fg, p_bd = QColor(p.yellow_bg), QColor(p.yellow_fg), QColor(p.yellow_border)
        else:
            txt = "SYNCHRONIZED • FIFO"
            p_bg, p_fg, p_bd = QColor(p.green_bg), QColor(p.green_fg), QColor(p.green_border)

        pw = _pill_width(pill_font, txt, 8.0)
        _draw_pill(
            painter,
            QRectF(r.right() - pw - 12.0, r.top() + 10.5, pw, 19.0),
            txt,
            p_bg,
            p_fg,
            p_bd,
            pill_font,
            radius=9.5,
        )

        # Subtle header rule
        painter.setPen(QPen(QColor(p.border), 1.0))
        painter.drawLine(
            QPointF(r.left() + 12.0, r.top() + 36.0),
            QPointF(r.right() - 12.0, r.top() + 36.0),
        )

        painter.restore()


class SemaphoreCardItem(QGraphicsItem):
    """Instrument card for a single semaphore (empty, mutex, or full) with live FIFO queue."""

    CARD_W = 142.0
    CARD_H = 156.0

    def __init__(
        self,
        sem_name: str,
        palette: ThemePalette,
        on_select: Callable[[str, str], None],
        on_ask_ai: Callable[[str], None],
        on_focus: Callable[[str], None],
    ) -> None:
        super().__init__()
        self._sem_name = sem_name
        self._snapshot: Optional[SemaphoreSnapshot] = None
        self._scenario: ScenarioMode = ScenarioMode.SYNCHRONIZED
        self._palette = palette
        self._selected_state = False
        self._hovered = False
        self._on_select = on_select
        self._on_ask_ai = on_ask_ai
        self._on_focus = on_focus

        self.setZValue(10.0)
        self.setAcceptHoverEvents(True)
        self.setCursor(Qt.CursorShape.PointingHandCursor)

    @property
    def sem_name(self) -> str:
        return self._sem_name

    def boundingRect(self) -> QRectF:
        return QRectF(-3.0, -3.0, self.CARD_W + 6.0, self.CARD_H + 8.0)

    def bottom_center_scene(self) -> QPointF:
        return self.mapToScene(QPointF(self.CARD_W / 2.0, self.CARD_H))

    def set_data(
        self,
        snapshot: Optional[SemaphoreSnapshot],
        scenario: ScenarioMode,
        palette: ThemePalette,
    ) -> None:
        self._snapshot = snapshot
        self._scenario = scenario
        self._palette = palette
        if snapshot:
            is_disabled = bool(getattr(snapshot, "disabled", False)) or (
                scenario == ScenarioMode.UNSYNCHRONIZED
            )
            if is_disabled:
                self.setToolTip(
                    f"Semaphore '{snapshot.name}' — DISABLED (Unsynchronized Mode)\n"
                    f"Bypassed: threads do not wait on or acquire this primitive.\n"
                    f"Click to inspect · Double-click to ask AI"
                )
            else:
                queue_str = ", ".join(snapshot.waiting_queue) if snapshot.waiting_queue else "empty"
                holder_str = f" | Holder: {snapshot.holder_id}" if snapshot.holder_id else ""
                self.setToolTip(
                    f"Semaphore '{snapshot.name}' = {snapshot.value} / {snapshot.max_value}{holder_str}\n"
                    f"FIFO Waiting Queue: [{queue_str}]\n"
                    f"Last op: {snapshot.last_op or '—'}\n"
                    f"Click to inspect · Double-click to ask AI"
                )
        self.update()

    def set_selected_state(self, selected: bool) -> None:
        if self._selected_state != selected:
            self._selected_state = selected
            self.update()

    def paint(
        self,
        painter: QPainter,
        option: QStyleOptionGraphicsItem,
        widget: Optional[QWidget] = None,
    ) -> None:
        painter.save()
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        p = self._palette
        sem = self._snapshot
        is_mutex = self._sem_name == "mutex"
        is_disabled = bool(sem and getattr(sem, "disabled", False)) or (
            self._scenario == ScenarioMode.UNSYNCHRONIZED
        )
        rect = QRectF(0.0, 0.0, self.CARD_W, self.CARD_H)

        if is_disabled:
            painter.setOpacity(0.68)

        # Selection glow
        if self._selected_state:
            painter.setPen(QPen(_qcolor(p.accent, 65), 4.5))
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.drawRoundedRect(rect, 9.0, 9.0)

        # Border determination
        has_waiters = bool(sem and sem.waiting_queue)
        if self._selected_state:
            bpen = QPen(QColor(p.accent), 1.8)
        elif has_waiters and is_mutex:
            bpen = QPen(QColor(p.red_border), 1.4)
        elif has_waiters:
            bpen = QPen(QColor(p.yellow_border), 1.4)
        elif self._hovered:
            bpen = QPen(QColor(p.border_strong), 1.3)
        else:
            bpen = QPen(QColor(p.border), 1.0)

        painter.setBrush(QColor(p.bg_card))
        painter.setPen(bpen)
        painter.drawRoundedRect(rect, 9.0, 9.0)

        # Header Row: Semaphore name + Type badge
        name_font = _scene_font(13, QFont.Weight.Bold, mono=True)
        painter.setFont(name_font)
        painter.setPen(QColor(p.text_primary))
        painter.drawText(
            QRectF(10.0, 7.0, 72.0, 20.0),
            Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft,
            self._sem_name,
        )

        kind_txt = "OFF" if is_disabled else ("MUTEX" if is_mutex else "COUNT")
        kind_font = _scene_font(8, QFont.Weight.Bold, mono=True)
        kw = _pill_width(kind_font, kind_txt, 5.5)
        _draw_pill(
            painter,
            QRectF(self.CARD_W - kw - 9.0, 9.0, kw, 16.0),
            kind_txt,
            QColor(p.red_bg if is_disabled else (p.accent_soft if is_mutex else p.bg_card_elevated)),
            QColor(p.red_fg if is_disabled else (p.accent_text if is_mutex else p.text_muted)),
            None,
            kind_font,
            radius=5.0,
        )

        # Middle Primary Readout
        val = sem.value if sem else 0
        max_val = max(1, sem.max_value) if sem else 1
        if is_disabled and is_mutex:
            _draw_padlock(painter, 22.0, 49.0, 21.0, locked=False, color=QColor(p.red_fg))

            val_font = _scene_font(20, QFont.Weight.Bold, mono=True)
            painter.setFont(val_font)
            painter.setPen(QColor(p.red_fg))
            painter.drawText(
                QRectF(39.0, 33.0, 28.0, 28.0),
                Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft,
                "--",
            )

            st_txt = "DISABLED"
            st_font = _scene_font(8, QFont.Weight.Bold, mono=True)
            sw = _pill_width(st_font, st_txt, 5.5)
            _draw_pill(
                painter,
                QRectF(69.0, 38.0, min(64.0, sw), 18.0),
                st_txt,
                QColor(p.red_bg),
                QColor(p.red_fg),
                QColor(p.red_border),
                st_font,
                radius=6.0,
            )

            holder_font = _scene_font(10, QFont.Weight.DemiBold, mono=True)
            painter.setFont(holder_font)
            painter.setPen(QColor(p.text_muted))
            painter.drawText(
                QRectF(10.0, 65.0, self.CARD_W - 20.0, 16.0),
                Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft,
                "Bypassed (No Lock)",
            )
        elif is_disabled:
            val_font = _scene_font(22, QFont.Weight.Bold, mono=True)
            painter.setFont(val_font)
            painter.setPen(QColor(p.red_fg))
            painter.drawText(
                QRectF(11.0, 31.0, 32.0, 30.0),
                Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft,
                "--",
            )

            denom_font = _scene_font(12, QFont.Weight.Bold, mono=True)
            painter.setFont(denom_font)
            painter.setPen(QColor(p.text_muted))
            painter.drawText(
                QRectF(42.0, 37.0, 44.0, 22.0),
                Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft,
                "/ OFF",
            )

            st_font = _scene_font(8, QFont.Weight.Bold, mono=True)
            st_txt = "DISABLED"
            sw = _pill_width(st_font, st_txt, 4.5)
            _draw_pill(
                painter,
                QRectF(self.CARD_W - sw - 9.0, 39.0, sw, 17.0),
                st_txt,
                QColor(p.red_bg),
                QColor(p.red_fg),
                QColor(p.red_border),
                st_font,
                radius=5.0,
            )

            pip_area_w = self.CARD_W - 20.0
            n_pips = max(1, min(12, max_val))
            gap = 3.0 if n_pips <= 8 else 2.0
            pip_w = (pip_area_w - (n_pips - 1) * gap) / n_pips
            pip_y = 66.0
            pip_h = 8.0
            for i in range(n_pips):
                px = 10.0 + i * (pip_w + gap)
                pr = QRectF(px, pip_y, pip_w, pip_h)
                painter.setPen(QPen(QColor(p.border), 0.8))
                painter.setBrush(QColor(p.bg_card_elevated))
                painter.drawRoundedRect(pr, 2.5, 2.5)
        elif is_mutex:
            locked = val == 0
            lock_color = QColor(p.red_fg if locked else p.green_fg)
            _draw_padlock(painter, 22.0, 49.0, 21.0, locked=locked, color=lock_color)

            val_font = _scene_font(20, QFont.Weight.Bold, mono=True)
            painter.setFont(val_font)
            painter.setPen(QColor(p.text_primary))
            painter.drawText(
                QRectF(41.0, 33.0, 20.0, 28.0),
                Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft,
                str(val),
            )

            st_txt = "LOCKED" if locked else "FREE"
            st_font = _scene_font(9, QFont.Weight.Bold, mono=True)
            sw = _pill_width(st_font, st_txt, 5.5)
            _draw_pill(
                painter,
                QRectF(63.0, 38.0, min(70.0, sw), 18.0),
                st_txt,
                QColor(p.red_bg if locked else p.green_bg),
                QColor(p.red_fg if locked else p.green_fg),
                QColor(p.red_border if locked else p.green_border),
                st_font,
                radius=6.0,
            )

            holder_font = _scene_font(10, QFont.Weight.DemiBold, mono=True)
            painter.setFont(holder_font)
            holder = sem.holder_id if sem else None
            if locked and holder:
                painter.setPen(QColor(p.text_primary))
                holder_txt = f"Holder: {holder}"
            elif locked:
                painter.setPen(QColor(p.red_fg))
                holder_txt = "Locked"
            else:
                painter.setPen(QColor(p.text_muted))
                holder_txt = "Unlocked"
            painter.drawText(
                QRectF(10.0, 65.0, self.CARD_W - 20.0, 16.0),
                Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft,
                _elide_text(holder_font, holder_txt, self.CARD_W - 20.0),
            )
        else:
            # Counting Semaphore (empty / full): Large tabular counter + capacity pips
            val_font = _scene_font(24, QFont.Weight.Bold, mono=True)
            val_str = str(val)
            painter.setFont(val_font)
            if val == 0 and has_waiters:
                painter.setPen(QColor(p.yellow_fg))
            elif val == 0:
                painter.setPen(QColor(p.text_secondary))
            else:
                painter.setPen(QColor(p.text_primary))
            val_w = float(QFontMetrics(val_font).horizontalAdvance(val_str))
            painter.drawText(
                QRectF(11.0, 31.0, val_w + 4.0, 30.0),
                Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft,
                val_str,
            )

            denom_font = _scene_font(12, QFont.Weight.Medium, mono=True)
            painter.setFont(denom_font)
            painter.setPen(QColor(p.text_muted))
            painter.drawText(
                QRectF(15.0 + val_w, 37.0, 48.0, 22.0),
                Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft,
                f"/ {max_val}",
            )

            # Subtitle cue on right ("free" / "filled")
            sub_font = _scene_font(9, QFont.Weight.Medium)
            painter.setFont(sub_font)
            painter.setPen(QColor(p.text_muted))
            painter.drawText(
                QRectF(72.0, 38.0, self.CARD_W - 82.0, 20.0),
                Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignRight,
                "free slots" if self._sem_name == "empty" else "filled",
            )

            # Capacity Pips Gauge (2..12 clean segmented bars)
            pip_area_w = self.CARD_W - 20.0
            n_pips = max(1, min(12, max_val))
            gap = 3.0 if n_pips <= 8 else 2.0
            pip_w = (pip_area_w - (n_pips - 1) * gap) / n_pips
            pip_y = 66.0
            pip_h = 8.0
            fill_col = QColor(p.green_fg if self._sem_name == "empty" else p.accent)
            empty_col = QColor(p.yellow_bg if (val == 0 and has_waiters) else p.bg_card_elevated)
            empty_bd = QColor(p.yellow_border if (val == 0 and has_waiters) else p.border)

            for i in range(n_pips):
                px = 10.0 + i * (pip_w + gap)
                pr = QRectF(px, pip_y, pip_w, pip_h)
                if i < val:
                    painter.setPen(Qt.PenStyle.NoPen)
                    painter.setBrush(fill_col)
                else:
                    painter.setPen(QPen(empty_bd, 0.8))
                    painter.setBrush(empty_col)
                painter.drawRoundedRect(pr, 2.5, 2.5)

        # Last operation micro-line
        op_font = _scene_font(9, QFont.Weight.Normal, mono=True)
        painter.setFont(op_font)
        painter.setPen(QColor(p.text_muted))
        last_op = (sem.last_op if sem and sem.last_op else "idle")
        if is_disabled:
            last_op = "bypassed"
        painter.drawText(
            QRectF(10.0, 84.0, self.CARD_W - 20.0, 15.0),
            Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft,
            _elide_text(op_font, f"op: {last_op}", self.CARD_W - 20.0),
        )

        # FIFO Waiting Queue Tray
        tray_rect = QRectF(7.0, 102.0, self.CARD_W - 14.0, 46.0)
        if has_waiters:
            tray_bg = _qcolor(p.red_bg if is_mutex else p.yellow_bg, 185)
            tray_bd = QColor(p.red_border if is_mutex else p.yellow_border)
        else:
            tray_bg = QColor(p.bg_card_elevated)
            tray_bd = QColor(p.border)

        painter.setBrush(tray_bg)
        painter.setPen(QPen(tray_bd, 1.0))
        painter.drawRoundedRect(tray_rect, 7.0, 7.0)

        q_hdr_font = _scene_font(8, QFont.Weight.Bold)
        q_hdr_font.setLetterSpacing(QFont.SpacingType.AbsoluteSpacing, 0.6)
        painter.setFont(q_hdr_font)
        painter.setPen(
            QColor(
                (p.red_fg if is_mutex else p.yellow_fg)
                if has_waiters
                else p.text_muted
            )
        )
        painter.drawText(
            QRectF(tray_rect.left() + 6.0, tray_rect.top() + 3.0, 80.0, 13.0),
            Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft,
            "FIFO QUEUE",
        )

        queue = sem.waiting_queue if sem else ()
        if queue:
            cnt_font = _scene_font(8, QFont.Weight.Bold, mono=True)
            painter.setFont(cnt_font)
            painter.drawText(
                QRectF(tray_rect.right() - 40.0, tray_rect.top() + 3.0, 34.0, 13.0),
                Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignRight,
                f"{len(queue)}",
            )

            # Render up to 4 crisp queued PID badges cleanly inside tray
            chip_font = _scene_font(9, QFont.Weight.Bold, mono=True)
            chip_bg = QColor(p.red_bg if is_mutex else p.yellow_bg)
            chip_fg = QColor(p.red_fg if is_mutex else p.yellow_fg)
            chip_bd = QColor(p.red_border if is_mutex else p.yellow_border)

            max_show = 4 if len(queue) <= 4 else 3
            shown_items = list(queue[:max_show])
            if len(queue) > max_show:
                shown_items.append(f"+{len(queue) - max_show}")

            chip_w = 26.5
            chip_h = 19.0
            gap = 3.0
            cx = tray_rect.left() + 6.0
            cy = tray_rect.top() + 21.0
            for label in shown_items:
                _draw_pill(
                    painter,
                    QRectF(cx, cy, chip_w, chip_h),
                    label,
                    chip_bg,
                    chip_fg,
                    chip_bd,
                    chip_font,
                    radius=5.0,
                )
                cx += chip_w + gap
        else:
            empty_font = _scene_font(10, QFont.Weight.Normal)
            painter.setFont(empty_font)
            painter.setPen(QColor(p.text_muted))
            painter.drawText(
                QRectF(tray_rect.left(), tray_rect.top() + 19.0, tray_rect.width(), 22.0),
                Qt.AlignmentFlag.AlignCenter,
                "Disabled" if is_disabled else "Empty",
            )

        painter.restore()

    def hoverEnterEvent(self, event: QGraphicsSceneHoverEvent) -> None:
        self._hovered = True
        self.update()
        super().hoverEnterEvent(event)

    def hoverLeaveEvent(self, event: QGraphicsSceneHoverEvent) -> None:
        self._hovered = False
        self.update()
        super().hoverLeaveEvent(event)

    def mousePressEvent(self, event: QGraphicsSceneMouseEvent) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            self._on_select("semaphore", self._sem_name)
            event.accept()
            return
        super().mousePressEvent(event)

    def mouseDoubleClickEvent(self, event: QGraphicsSceneMouseEvent) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            self._on_ask_ai(
                f"Explain the role of the '{self._sem_name}' semaphore right now, its current value, and any queued threads."
            )
            event.accept()
            return
        super().mouseDoubleClickEvent(event)

    def contextMenuEvent(self, event: QGraphicsSceneContextMenuEvent) -> None:
        menu = QMenu()
        ask_act = menu.addAction(f"Ask AI about '{self._sem_name}' semaphore")
        focus_act = menu.addAction(f"Focus camera on '{self._sem_name}'")
        chosen = menu.exec(event.screenPos())
        if chosen == ask_act:
            self._on_ask_ai(
                f"Explain the role of the '{self._sem_name}' semaphore right now, its current value, and any queued threads."
            )
        elif chosen == focus_act:
            self._on_focus(self._sem_name)


# ---------------------------------------------------------------------------
# Critical Section Chamber & Bounded Buffer Slots + IN/OUT Pointer Overlay
# ---------------------------------------------------------------------------


class CriticalSectionFrameItem(QGraphicsItem):
    """Critical Section (Mutual Exclusion Bay) frame, buffer stage card, and occupancy bar."""

    def __init__(
        self,
        palette: ThemePalette,
        on_select: Callable[[str, str], None],
        on_ask_ai: Callable[[str], None],
    ) -> None:
        super().__init__()
        self._palette = palette
        self._snapshot: Optional[SimSnapshot] = None
        self._selected_state = False
        self._hovered = False
        self._on_select = on_select
        self._on_ask_ai = on_ask_ai

        self.setZValue(4.0)
        self.setAcceptHoverEvents(True)
        self.setCursor(Qt.CursorShape.PointingHandCursor)

    def boundingRect(self) -> QRectF:
        return CS_FRAME_RECT.adjusted(-4.0, -4.0, 4.0, 8.0)

    def set_data(self, snapshot: Optional[SimSnapshot], palette: ThemePalette) -> None:
        self._snapshot = snapshot
        self._palette = palette
        if snapshot:
            occ = snapshot.metrics.buffer_occupancy
            cap = snapshot.buffer_capacity
            holders = ", ".join(snapshot.metrics.active_cs_holders) or "Idle"
            self.setToolTip(
                f"Critical Section & Shared Bounded Buffer\n"
                f"Occupancy: {occ} / {cap} slots | in = {snapshot.in_ptr}, out = {snapshot.out_ptr}\n"
                f"Active CS Holder: {holders}\n"
                f"Click to inspect · Double-click to ask AI"
            )
        self.update()

    def set_selected_state(self, selected: bool) -> None:
        if self._selected_state != selected:
            self._selected_state = selected
            self.update()

    def paint(
        self,
        painter: QPainter,
        option: QStyleOptionGraphicsItem,
        widget: Optional[QWidget] = None,
    ) -> None:
        painter.save()
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        p = self._palette
        snap = self._snapshot
        r = CS_FRAME_RECT

        holders = snap.metrics.active_cs_holders if snap else ()
        has_race = len(holders) >= 2
        is_deadlocked = bool(snap and snap.metrics.deadlock_detected)
        is_unsync = bool(snap and snap.scenario == ScenarioMode.UNSYNCHRONIZED)

        # Subtle architectural shadow
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor(0, 0, 0, 22 if p.name == "light" else 75))
        painter.drawRoundedRect(r.translated(0.0, 2.5), 14.0, 14.0)

        # Selection halo
        if self._selected_state:
            painter.setPen(QPen(_qcolor(p.accent, 60), 5.0))
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.drawRoundedRect(r, 14.0, 14.0)

        # Outer chamber surface
        if has_race or is_deadlocked:
            chamber_bg = _qcolor(p.red_bg, 220)
            chamber_pen = QPen(QColor(p.red_fg), 2.0)
        elif is_unsync:
            chamber_bg = QColor(p.cs_bg)
            chamber_pen = QPen(QColor(p.red_border), 1.6, Qt.PenStyle.DashLine)
        elif len(holders) == 1:
            chamber_bg = QColor(p.cs_bg)
            chamber_pen = QPen(QColor(p.accent), 1.8)
        else:
            chamber_bg = QColor(p.cs_bg)
            chamber_pen = QPen(
                QColor(p.accent if self._selected_state else p.cs_border),
                1.5,
                Qt.PenStyle.DashLine if not self._selected_state else Qt.PenStyle.SolidLine,
            )

        painter.setBrush(chamber_bg)
        painter.setPen(chamber_pen)
        painter.drawRoundedRect(r, 14.0, 14.0)

        # Chamber Header (Lock Icon + Title + Active CS Holder Badge)
        lock_col = (
            QColor(p.red_fg)
            if (has_race or is_deadlocked)
            else (QColor(p.accent) if holders else QColor(p.text_muted))
        )
        _draw_padlock(
            painter,
            r.left() + 24.0,
            r.top() + 24.0,
            16.0,
            locked=bool(holders),
            color=lock_col,
        )

        title_font = _scene_font(12, QFont.Weight.Bold)
        title_font.setLetterSpacing(QFont.SpacingType.AbsoluteSpacing, 0.8)
        painter.setFont(title_font)
        painter.setPen(QColor(p.text_primary))
        painter.drawText(
            QRectF(r.left() + 39.0, r.top() + 10.0, 210.0, 17.0),
            Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft,
            "CRITICAL SECTION",
        )

        sub_font = _scene_font(10, QFont.Weight.Medium)
        painter.setFont(sub_font)
        painter.setPen(QColor(p.text_secondary))
        painter.drawText(
            QRectF(r.left() + 39.0, r.top() + 26.0, 220.0, 14.0),
            Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft,
            "Mutual Exclusion Bay · Shared Bounded Buffer",
        )

        # Active CS Holder Pill (right-aligned in header)
        holder_font = _scene_font(10, QFont.Weight.Bold, mono=True)
        if has_race:
            h_txt = f"⚠ RACE: {' + '.join(holders)}"
            h_bg, h_fg, h_bd = QColor(p.red_fg), QColor("#FFFFFF"), None
        elif len(holders) == 1:
            h_txt = f"● Holder: {holders[0]}"
            h_bg, h_fg, h_bd = QColor(p.accent), QColor("#FFFFFF"), None
        elif is_deadlocked:
            h_txt = "● Deadlocked"
            h_bg, h_fg, h_bd = QColor(p.red_bg), QColor(p.red_fg), QColor(p.red_border)
        else:
            h_txt = "○ Idle (Unlocked)"
            h_bg, h_fg, h_bd = QColor(p.bg_card), QColor(p.text_secondary), QColor(p.border)

        hw = min(200.0, max(106.0, _pill_width(holder_font, h_txt, 9.0)))
        _draw_pill(
            painter,
            QRectF(r.right() - hw - 16.0, r.top() + 14.0, hw, 22.0),
            h_txt,
            h_bg,
            h_fg,
            h_bd,
            holder_font,
            radius=11.0,
        )

        # Inner Bounded Buffer Stage Card
        painter.setBrush(QColor(p.bg_card))
        painter.setPen(QPen(QColor(p.border), 1.1))
        painter.drawRoundedRect(BUFFER_STAGE_RECT, 10.0, 10.0)

        # Subtle labels inside stage header
        stage_lbl_font = _scene_font(9, QFont.Weight.Bold)
        stage_lbl_font.setLetterSpacing(QFont.SpacingType.AbsoluteSpacing, 0.7)
        painter.setFont(stage_lbl_font)
        painter.setPen(QColor(p.text_muted))
        painter.drawText(
            QRectF(BUFFER_STAGE_RECT.left() + 12.0, BUFFER_STAGE_RECT.top() + 7.0, 180.0, 14.0),
            Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft,
            "CIRCULAR BUFFER SLOTS",
        )
        ring_font = _scene_font(9, QFont.Weight.Medium, mono=True)
        painter.setFont(ring_font)
        painter.drawText(
            QRectF(BUFFER_STAGE_RECT.right() - 140.0, BUFFER_STAGE_RECT.top() + 7.0, 128.0, 14.0),
            Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignRight,
            "↻ (ptr + 1) % N",
        )

        # Occupancy Footer (ratio + in/out indices + segmented progress gauge)
        occ = snap.metrics.buffer_occupancy if snap else 0
        cap = max(1, snap.buffer_capacity if snap else 6)
        in_ptr = snap.in_ptr if snap else 0
        out_ptr = snap.out_ptr if snap else 0
        pct = int(round(100.0 * occ / cap))

        foot = OCCUPANCY_FOOTER_RECT
        lbl_font = _scene_font(11, QFont.Weight.DemiBold)
        painter.setFont(lbl_font)
        painter.setPen(QColor(p.text_primary))
        painter.drawText(
            QRectF(foot.left() + 2.0, foot.top() + 2.0, 240.0, 18.0),
            Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft,
            f"Occupancy: {occ} / {cap} slots ({pct}%)",
        )

        ptr_font = _scene_font(10, QFont.Weight.DemiBold, mono=True)
        painter.setFont(ptr_font)
        painter.setPen(QColor(p.text_secondary))
        painter.drawText(
            QRectF(foot.right() - 210.0, foot.top() + 2.0, 208.0, 18.0),
            Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignRight,
            f"in = {in_ptr}  ·  out = {out_ptr}  ·  N = {cap}",
        )

        # Calibrated occupancy gauge bar
        bar_rect = QRectF(foot.left() + 2.0, foot.top() + 27.0, foot.width() - 4.0, 10.0)
        painter.setPen(QPen(QColor(p.border), 0.9))
        painter.setBrush(QColor(p.bg_card))
        painter.drawRoundedRect(bar_rect, 5.0, 5.0)

        ratio = max(0.0, min(1.0, occ / float(cap)))
        if ratio > 0.0:
            if has_race or (snap and (snap.metrics.overflows > 0 or snap.metrics.underflows > 0) and is_unsync):
                bar_col = QColor(p.red_fg)
            elif occ == cap:
                bar_col = QColor(p.yellow_fg)
            else:
                bar_col = QColor(p.accent)
            fill_w = max(8.0, bar_rect.width() * ratio)
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(bar_col)
            painter.drawRoundedRect(
                QRectF(bar_rect.left(), bar_rect.top(), fill_w, bar_rect.height()),
                5.0,
                5.0,
            )

        # Calibrated slot tick marks across bar
        if cap <= 12:
            tick_pen = QPen(_qcolor(p.bg_card, 175), 1.0)
            painter.setPen(tick_pen)
            for i in range(1, cap):
                tx = bar_rect.left() + (bar_rect.width() * i) / cap
                painter.drawLine(QPointF(tx, bar_rect.top() + 1.0), QPointF(tx, bar_rect.bottom() - 1.0))

        painter.restore()

    def hoverEnterEvent(self, event: QGraphicsSceneHoverEvent) -> None:
        self._hovered = True
        self.update()
        super().hoverEnterEvent(event)

    def hoverLeaveEvent(self, event: QGraphicsSceneHoverEvent) -> None:
        self._hovered = False
        self.update()
        super().hoverLeaveEvent(event)

    def mousePressEvent(self, event: QGraphicsSceneMouseEvent) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            self._on_select("buffer", "buffer")
            event.accept()
            return
        super().mousePressEvent(event)

    def mouseDoubleClickEvent(self, event: QGraphicsSceneMouseEvent) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            self._on_ask_ai(
                "Explain the current state of the Critical Section and Shared Bounded Buffer, including in/out pointers and occupancy."
            )
            event.accept()
            return
        super().mouseDoubleClickEvent(event)


class BufferSlotItem(QGraphicsItem):
    """Single slot inside the circular bounded buffer showing index and optional Item Token."""

    def __init__(
        self,
        slot_index: int,
        slot_w: float,
        slot_h: float,
        compact: bool,
        palette: ThemePalette,
        on_select: Callable[[str, str], None],
        on_ask_ai: Callable[[str], None],
    ) -> None:
        super().__init__()
        self._index = slot_index
        self._w = slot_w
        self._h = slot_h
        self._compact = compact
        self._palette = palette
        self._item: Optional[BufferItem] = None
        self._is_in = False
        self._is_out = False
        self._selected_state = False
        self._hovered = False
        self._on_select = on_select
        self._on_ask_ai = on_ask_ai

        self.setZValue(10.0)
        self.setAcceptHoverEvents(True)
        self.setCursor(Qt.CursorShape.PointingHandCursor)

    @property
    def slot_index(self) -> int:
        return self._index

    def boundingRect(self) -> QRectF:
        # Extra bottom margin for slot index label [i]
        return QRectF(-3.0, -3.0, self._w + 6.0, self._h + 24.0)

    def center_scene(self) -> QPointF:
        return self.mapToScene(QPointF(self._w / 2.0, self._h / 2.0))

    def slot_rect_scene(self) -> QRectF:
        return self.mapRectToScene(QRectF(0.0, 0.0, self._w, self._h))

    def set_data(
        self,
        item: Optional[BufferItem],
        is_in: bool,
        is_out: bool,
        palette: ThemePalette,
    ) -> None:
        self._item = item
        self._is_in = is_in
        self._is_out = is_out
        self._palette = palette
        ptrs = []
        if is_in:
            ptrs.append("IN (next write)")
        if is_out:
            ptrs.append("OUT (next read)")
        ptr_str = f" | Pointers: {', '.join(ptrs)}" if ptrs else ""
        if item:
            self.setToolTip(
                f"Buffer Slot [{self._index}] — Occupied by {item.label}\n"
                f"Produced by {item.producer_id} at step {item.created_step}{ptr_str}\n"
                f"Click to inspect · Double-click to ask AI"
            )
        else:
            self.setToolTip(
                f"Buffer Slot [{self._index}] — Empty{ptr_str}\n"
                f"Click to inspect · Double-click to ask AI"
            )
        self.update()

    def set_selected_state(self, selected: bool) -> None:
        if self._selected_state != selected:
            self._selected_state = selected
            self.update()

    def paint(
        self,
        painter: QPainter,
        option: QStyleOptionGraphicsItem,
        widget: Optional[QWidget] = None,
    ) -> None:
        painter.save()
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        p = self._palette
        rect = QRectF(0.0, 0.0, self._w, self._h)
        r = 8.0

        # Slot shell
        if self._item is None:
            painter.setBrush(QColor(p.slot_empty_bg))
            bcol = QColor(p.accent if self._selected_state else p.border_strong)
            pen_style = Qt.PenStyle.SolidLine if self._selected_state else Qt.PenStyle.DashLine
            painter.setPen(QPen(bcol, 1.5 if self._selected_state else 1.15, pen_style))
            painter.drawRoundedRect(rect, r, r)

            empty_font = _scene_font(9 if self._compact else 10, QFont.Weight.Medium)
            painter.setFont(empty_font)
            painter.setPen(QColor(p.text_muted))
            painter.drawText(rect, Qt.AlignmentFlag.AlignCenter, "empty")
        else:
            painter.setBrush(QColor(p.slot_filled_bg))
            bcol = QColor(
                p.accent
                if self._selected_state
                else (p.border_strong if self._hovered else p.border)
            )
            painter.setPen(QPen(bcol, 1.8 if self._selected_state else 1.1))
            painter.drawRoundedRect(rect, r, r)

            # Crisp inset Item Token
            inset = 4.5 if not self._compact else 3.5
            token_rect = rect.adjusted(inset, inset, -inset, -inset)
            swatch_hex = p.item_colors[self._item.color_index % len(p.item_colors)]
            base_col = QColor(swatch_hex)

            # Subtle vertical specular gradient for tactile precision token look
            grad = QLinearGradient(token_rect.topLeft(), token_rect.bottomLeft())
            grad.setColorAt(0.0, base_col.lighter(108))
            grad.setColorAt(1.0, base_col.darker(104))

            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(grad)
            painter.drawRoundedRect(token_rect, 6.0, 6.0)

            # Subtle inner specular top highlight line
            painter.setPen(QPen(QColor(255, 255, 255, 70), 1.0))
            painter.drawLine(
                QPointF(token_rect.left() + 5.0, token_rect.top() + 1.2),
                QPointF(token_rect.right() - 5.0, token_rect.top() + 1.2),
            )

            ink = _contrasting_ink(base_col)
            lbl_font = _scene_font(12 if self._compact or self._w < 54 else 14, QFont.Weight.Bold, mono=True)
            painter.setFont(lbl_font)
            painter.setPen(ink)
            painter.drawText(
                QRectF(token_rect.left(), token_rect.top() + 2.0, token_rect.width(), token_rect.height() * 0.56),
                Qt.AlignmentFlag.AlignCenter,
                _elide_text(lbl_font, self._item.label, token_rect.width() - 4.0),
            )

            # Producer origin sub-badge
            orig_font = _scene_font(9 if self._compact or self._w < 54 else 10, QFont.Weight.DemiBold, mono=True)
            orig_ink = QColor(ink)
            orig_ink.setAlpha(215)
            painter.setFont(orig_font)
            painter.setPen(orig_ink)
            painter.drawText(
                QRectF(
                    token_rect.left(),
                    token_rect.top() + token_rect.height() * 0.54,
                    token_rect.width(),
                    token_rect.height() * 0.40,
                ),
                Qt.AlignmentFlag.AlignCenter,
                self._item.producer_id,
            )

        # Top/Bottom subtle rail highlights for active IN / OUT slots
        if self._is_in:
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(QColor(p.accent))
            painter.drawRoundedRect(QRectF(8.0, -1.0, self._w - 16.0, 3.0), 1.5, 1.5)
        if self._is_out:
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(QColor(p.yellow_fg))
            painter.drawRoundedRect(QRectF(8.0, self._h - 2.0, self._w - 16.0, 3.0), 1.5, 1.5)

        # Slot Index Label [i] underneath slot
        idx_font = _scene_font(10 if not self._compact else 9, QFont.Weight.DemiBold, mono=True)
        painter.setFont(idx_font)
        painter.setPen(QColor(p.text_primary if (self._is_in or self._is_out) else p.text_muted))
        painter.drawText(
            QRectF(0.0, self._h + 3.0, self._w, 16.0),
            Qt.AlignmentFlag.AlignCenter,
            f"[{self._index}]",
        )

        painter.restore()

    def hoverEnterEvent(self, event: QGraphicsSceneHoverEvent) -> None:
        self._hovered = True
        self.update()
        super().hoverEnterEvent(event)

    def hoverLeaveEvent(self, event: QGraphicsSceneHoverEvent) -> None:
        self._hovered = False
        self.update()
        super().hoverLeaveEvent(event)

    def mousePressEvent(self, event: QGraphicsSceneMouseEvent) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            self._on_select("slot", str(self._index))
            event.accept()
            return
        super().mousePressEvent(event)

    def mouseDoubleClickEvent(self, event: QGraphicsSceneMouseEvent) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            self._on_ask_ai(
                f"What is currently in buffer slot [{self._index}] and how do the in/out pointers relate to it?"
            )
            event.accept()
            return
        super().mouseDoubleClickEvent(event)


class PointerOverlayItem(QGraphicsItem):
    """Draws crisp animated IN (write) and OUT (read) pointer callout badges & arrows."""

    def __init__(self, palette: ThemePalette) -> None:
        super().__init__()
        self._palette = palette
        self._in_rect: Optional[QRectF] = None
        self._out_rect: Optional[QRectF] = None
        self._in_idx: int = 0
        self._out_idx: int = 0
        self._compact: bool = False
        self.setZValue(14.0)

    def boundingRect(self) -> QRectF:
        return BUFFER_STAGE_RECT.adjusted(-12.0, -8.0, 12.0, 8.0)

    def set_data(
        self,
        in_rect: Optional[QRectF],
        out_rect: Optional[QRectF],
        in_idx: int,
        out_idx: int,
        compact: bool,
        palette: ThemePalette,
    ) -> None:
        self._in_rect = in_rect
        self._out_rect = out_rect
        self._in_idx = in_idx
        self._out_idx = out_idx
        self._compact = compact
        self._palette = palette
        self.update()

    def paint(
        self,
        painter: QPainter,
        option: QStyleOptionGraphicsItem,
        widget: Optional[QWidget] = None,
    ) -> None:
        painter.save()
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        p = self._palette

        if self._in_rect is not None:
            self._draw_in_pointer(painter, self._in_rect, p)
        if self._out_rect is not None:
            self._draw_out_pointer(painter, self._out_rect, p)

        painter.restore()

    def _draw_in_pointer(self, painter: QPainter, slot_rect: QRectF, p: ThemePalette) -> None:
        col = QColor(p.accent)
        cx = slot_rect.center().x()
        if self._compact:
            cx -= 14.0
        # Clamp horizontally inside buffer stage
        pill_font = _scene_font(9, QFont.Weight.Bold, mono=True)
        txt = f"IN [{self._in_idx}]" if self._compact else f"IN · write [{self._in_idx}]"
        pw = _pill_width(pill_font, txt, 6.5)
        px = max(BUFFER_STAGE_RECT.left() + 8.0, min(BUFFER_STAGE_RECT.right() - pw - 8.0, cx - pw / 2.0))
        stem_x = max(slot_rect.left() + 10.0, min(slot_rect.right() - 10.0, cx))

        if self._compact:
            pill_rect = QRectF(px, slot_rect.top() - 22.0, pw, 15.0)
            tip_y = slot_rect.top() - 1.5
        else:
            pill_rect = QRectF(px, slot_rect.top() - 36.0, pw, 18.0)
            tip_y = slot_rect.top() - 4.0

        _draw_pill(
            painter,
            pill_rect,
            txt,
            QColor(p.accent_soft),
            QColor(p.accent_text),
            col,
            pill_font,
            radius=6.0,
        )

        # Stem + downward arrowhead
        painter.setPen(QPen(col, 1.6))
        painter.drawLine(QPointF(stem_x, pill_rect.bottom()), QPointF(stem_x, tip_y - 4.0))
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(col)
        arrow = QPolygonF(
            [
                QPointF(stem_x, tip_y),
                QPointF(stem_x - 4.2, tip_y - 6.0),
                QPointF(stem_x + 4.2, tip_y - 6.0),
            ]
        )
        painter.drawPolygon(arrow)

    def _draw_out_pointer(self, painter: QPainter, slot_rect: QRectF, p: ThemePalette) -> None:
        col = QColor(p.yellow_fg)
        cx = slot_rect.center().x()
        if self._compact:
            cx += 14.0
        pill_font = _scene_font(9, QFont.Weight.Bold, mono=True)
        txt = f"OUT [{self._out_idx}]" if self._compact else f"OUT · read [{self._out_idx}]"
        pw = _pill_width(pill_font, txt, 6.5)
        px = max(BUFFER_STAGE_RECT.left() + 8.0, min(BUFFER_STAGE_RECT.right() - pw - 8.0, cx - pw / 2.0))
        stem_x = max(slot_rect.left() + 10.0, min(slot_rect.right() - 10.0, cx))

        if self._compact:
            tip_y = slot_rect.bottom() + 17.0
            pill_rect = QRectF(px, tip_y + 4.0, pw, 15.0)
        else:
            tip_y = slot_rect.bottom() + 21.0
            pill_rect = QRectF(px, tip_y + 13.0, pw, 18.0)

        _draw_pill(
            painter,
            pill_rect,
            txt,
            QColor(p.yellow_bg),
            QColor(p.yellow_fg),
            QColor(p.yellow_border),
            pill_font,
            radius=6.0,
        )

        # Stem + upward arrowhead
        painter.setPen(QPen(col, 1.6))
        painter.drawLine(QPointF(stem_x, pill_rect.top()), QPointF(stem_x, tip_y + 4.0))
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(col)
        arrow = QPolygonF(
            [
                QPointF(stem_x, tip_y),
                QPointF(stem_x - 4.2, tip_y + 6.0),
                QPointF(stem_x + 4.2, tip_y + 6.0),
            ]
        )
        painter.drawPolygon(arrow)


# ---------------------------------------------------------------------------
# Animated Floating Item Packet & Pulsing Focus Highlight Ring
# ---------------------------------------------------------------------------


class TransferTokenItem(QGraphicsItem):
    """Smooth 60fps floating item packet animated along a Bezier transfer arc."""

    W = 62.0
    H = 30.0

    def __init__(self, item: BufferItem, palette: ThemePalette) -> None:
        super().__init__()
        self._item = item
        self._palette = palette
        self.setZValue(30.0)

    def boundingRect(self) -> QRectF:
        return QRectF(-self.W / 2.0 - 6.0, -self.H / 2.0 - 6.0, self.W + 12.0, self.H + 14.0)

    def set_palette(self, palette: ThemePalette) -> None:
        self._palette = palette
        self.update()

    def paint(
        self,
        painter: QPainter,
        option: QStyleOptionGraphicsItem,
        widget: Optional[QWidget] = None,
    ) -> None:
        painter.save()
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        p = self._palette
        rect = QRectF(-self.W / 2.0, -self.H / 2.0, self.W, self.H)
        swatch = QColor(p.item_colors[self._item.color_index % len(p.item_colors)])

        # Outer luminous halo
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(_qcolor(swatch.name(), 65))
        painter.drawRoundedRect(rect.adjusted(-3.5, -3.5, 3.5, 3.5), 11.0, 11.0)

        # Drop shadow
        painter.setBrush(QColor(0, 0, 0, 55))
        painter.drawRoundedRect(rect.translated(0.0, 2.5), 9.0, 9.0)

        # Jewel token body
        grad = QLinearGradient(rect.topLeft(), rect.bottomLeft())
        grad.setColorAt(0.0, swatch.lighter(112))
        grad.setColorAt(1.0, swatch.darker(104))
        painter.setBrush(grad)
        painter.setPen(QPen(QColor("#FFFFFF"), 1.3))
        painter.drawRoundedRect(rect, 9.0, 9.0)

        # Label
        ink = _contrasting_ink(swatch)
        font = _scene_font(12, QFont.Weight.Bold, mono=True)
        painter.setFont(font)
        painter.setPen(ink)
        painter.drawText(rect, Qt.AlignmentFlag.AlignCenter, self._item.label)
        painter.restore()


class HighlightRingItem(QGraphicsItem):
    """Pulsing spotlight ring around a focused or highlighted component."""

    def __init__(self, palette: ThemePalette) -> None:
        super().__init__()
        self._palette = palette
        self._target_rect = QRectF()
        self._phase = 0.0
        self.setZValue(25.0)
        self.setVisible(False)

    def boundingRect(self) -> QRectF:
        if self._target_rect.isNull():
            return QRectF()
        return self._target_rect.adjusted(-20.0, -20.0, 20.0, 20.0)

    def set_palette(self, palette: ThemePalette) -> None:
        self._palette = palette
        self.update()

    def set_highlight(self, rect: QRectF, phase: float) -> None:
        self.prepareGeometryChange()
        self._target_rect = rect
        self._phase = phase
        self.setVisible(not rect.isNull())
        self.update()

    def paint(
        self,
        painter: QPainter,
        option: QStyleOptionGraphicsItem,
        widget: Optional[QWidget] = None,
    ) -> None:
        if self._target_rect.isNull():
            return
        painter.save()
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        # Smooth two-pulse breathing envelope over phase in [0, 1]
        pulse = math.sin(self._phase * math.pi * 2.0) * 0.5 + 0.5
        fade = 1.0 - max(0.0, (self._phase - 0.72) / 0.28)
        alpha_outer = int(115 * (0.45 + 0.55 * pulse) * fade)
        alpha_inner = int(235 * fade)

        expand = 4.0 + 4.5 * pulse
        outer_rect = self._target_rect.adjusted(-expand, -expand, expand, expand)
        inner_rect = self._target_rect.adjusted(-2.5, -2.5, 2.5, 2.5)

        accent = QColor(self._palette.accent)
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.setPen(QPen(_qcolor(accent.name(), alpha_outer), 6.0))
        painter.drawRoundedRect(outer_rect, 15.0, 15.0)

        painter.setPen(QPen(_qcolor(accent.name(), alpha_inner), 2.2))
        painter.drawRoundedRect(inner_rect, 13.0, 13.0)
        painter.restore()


# ---------------------------------------------------------------------------
# Viewport-Pinned HUD Overlay Widgets (Zoom-Independent!)
# ---------------------------------------------------------------------------


class _LegendDot(QWidget):
    """Crisp anti-aliased semantic color circle for the Process State Key."""

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self._color = QColor("#15803D")
        self._ring = QColor("#86DCA6")
        self.setFixedSize(14, 14)

    def set_colors(self, fg: str, border: str) -> None:
        self._color = QColor(fg)
        self._ring = QColor(border)
        self.update()

    def paintEvent(self, event) -> None:  # noqa: N802
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        c = QPointF(self.width() / 2.0, self.height() / 2.0)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(_qcolor(self._ring.name(), 155))
        painter.drawEllipse(c, 6.2, 6.2)
        painter.setBrush(self._color)
        painter.drawEllipse(c, 4.0, 4.0)


class StateKeyHUD(QFrame):
    """Mandatory Top-Left Thread State Key pinned cleanly to the canvas viewport."""

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.setObjectName("CanvasStateKeyHUD")
        self.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)

        layout = QHBoxLayout(self)
        layout.setContentsMargins(10, 4, 12, 4)
        layout.setSpacing(12)

        self._title_lbl = QLabel("THREAD STATE KEY")
        layout.addWidget(self._title_lbl)

        self._sep = QFrame()
        self._sep.setFixedWidth(1)
        self._sep.setFixedHeight(24)
        layout.addWidget(self._sep)

        self._compact = False
        self._items: list[tuple[_LegendDot, QLabel, QLabel, str, str, str]] = []
        specs = (
            ("green", "Running", "Active on CPU / In CS", "Active / CPU"),
            ("yellow", "Ready", "Runnable Queue", "Runnable Queue"),
            ("red", "Blocked", "Semaphore / Mutex", "Sem / Mutex"),
        )
        for key, primary, full_sub, short_sub in specs:
            group = QWidget()
            g_lay = QHBoxLayout(group)
            g_lay.setContentsMargins(0, 0, 0, 0)
            g_lay.setSpacing(6)

            dot = _LegendDot(group)
            g_lay.addWidget(dot, 0, Qt.AlignmentFlag.AlignVCenter)

            text_col = QVBoxLayout()
            text_col.setContentsMargins(0, 0, 0, 0)
            text_col.setSpacing(0)

            lbl_main = QLabel(primary)
            lbl_sub = QLabel(full_sub)
            text_col.addWidget(lbl_main)
            text_col.addWidget(lbl_sub)
            g_lay.addLayout(text_col)

            layout.addWidget(group)
            self._items.append((dot, lbl_main, lbl_sub, key, full_sub, short_sub))

        self.apply_theme(LIGHT_THEME)

    def set_compact(self, compact: bool) -> None:
        if self._compact == compact:
            return
        self._compact = compact
        for _, _, lbl_sub, _, full_sub, short_sub in self._items:
            lbl_sub.setText(short_sub if compact else full_sub)
        self.adjustSize()

    def apply_theme(self, palette: ThemePalette) -> None:
        p = palette
        bg = "rgba(255, 255, 255, 238)" if p.name == "light" else "rgba(26, 30, 39, 238)"
        self.setStyleSheet(
            f"QFrame#CanvasStateKeyHUD {{"
            f"  background-color: {bg};"
            f"  border: 1px solid {p.border_strong};"
            f"  border-radius: 10px;"
            f"}}"
        )
        self._title_lbl.setStyleSheet(
            f"color: {p.text_muted}; font-size: 9.5px; font-weight: 700; "
            f"letter-spacing: 0.8px; background: transparent;"
        )
        self._sep.setStyleSheet(f"background-color: {p.border}; border: none;")

        color_map = {
            "green": (p.green_fg, p.green_border),
            "yellow": (p.yellow_fg, p.yellow_border),
            "red": (p.red_fg, p.red_border),
        }
        for dot, lbl_main, lbl_sub, key, _, _ in self._items:
            fg, bd = color_map[key]
            dot.set_colors(fg, bd)
            lbl_main.setStyleSheet(
                f"color: {p.text_primary}; font-size: 11px; font-weight: 700; background: transparent;"
            )
            lbl_sub.setStyleSheet(
                f"color: {p.text_secondary}; font-size: 9.5px; font-weight: 500; background: transparent;"
            )
        self.adjustSize()


class CpuReadyQueueHUD(QFrame):
    """Compact CPU Core & Ready Queue HUD strip pinned below Thread State Key."""

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.setObjectName("CanvasCpuReadyHUD")
        self.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
        self._palette: ThemePalette = LIGHT_THEME
        self._active_pid: Optional[str] = None
        self._ready_queue: tuple[str, ...] = ()

        layout = QHBoxLayout(self)
        layout.setContentsMargins(10, 4, 12, 4)
        layout.setSpacing(8)

        self._cpu_dot = _LegendDot(self)
        layout.addWidget(self._cpu_dot, 0, Qt.AlignmentFlag.AlignVCenter)

        self._cpu_lbl = QLabel("CPU: Idle")
        layout.addWidget(self._cpu_lbl, 0, Qt.AlignmentFlag.AlignVCenter)

        self._sep = QFrame()
        self._sep.setFixedWidth(1)
        self._sep.setFixedHeight(16)
        layout.addWidget(self._sep)

        self._ready_dot = _LegendDot(self)
        layout.addWidget(self._ready_dot, 0, Qt.AlignmentFlag.AlignVCenter)

        self._ready_lbl = QLabel("Ready Queue: []")
        layout.addWidget(self._ready_lbl, 0, Qt.AlignmentFlag.AlignVCenter)

        self.apply_theme(LIGHT_THEME)

    def update_snapshot(self, snapshot: Optional[SimSnapshot]) -> None:
        if snapshot is None:
            self._active_pid = None
            self._ready_queue = ()
        else:
            self._active_pid = getattr(snapshot, "active_pid", None)
            self._ready_queue = tuple(getattr(snapshot, "ready_queue", ()) or ())
        self._refresh_labels()

    def _refresh_labels(self) -> None:
        p = self._palette
        if self._active_pid:
            self._cpu_dot.set_colors(p.green_fg, p.green_border)
            self._cpu_lbl.setText(f"CPU: {self._active_pid}")
            self._cpu_lbl.setStyleSheet(
                f"color: {p.green_fg}; font-family: 'Cascadia Code', 'Consolas', monospace; "
                f"font-size: 11px; font-weight: 700; background: transparent;"
            )
        else:
            self._cpu_dot.set_colors(p.text_muted, p.border_strong)
            self._cpu_lbl.setText("CPU: Idle")
            self._cpu_lbl.setStyleSheet(
                f"color: {p.text_secondary}; font-family: 'Cascadia Code', 'Consolas', monospace; "
                f"font-size: 11px; font-weight: 700; background: transparent;"
            )

        q_items = self._ready_queue
        full_q = ", ".join(q_items)
        if len(q_items) > 6:
            shown_q = ", ".join(q_items[:6]) + f", +{len(q_items) - 6}"
        else:
            shown_q = full_q
        self._ready_lbl.setText(f"Ready Queue: [{shown_q}]")
        self._ready_lbl.setToolTip(
            f"Runnable threads waiting for CPU dispatch: [{full_q}]"
            if q_items
            else "Ready Queue is currently empty"
        )
        self._ready_dot.set_colors(
            p.yellow_fg if q_items else p.text_muted,
            p.yellow_border if q_items else p.border_strong,
        )
        self._ready_lbl.setStyleSheet(
            f"color: {p.yellow_fg if q_items else p.text_secondary}; "
            f"font-family: 'Cascadia Code', 'Consolas', monospace; "
            f"font-size: 10.5px; font-weight: 600; background: transparent;"
        )
        self.adjustSize()

    def apply_theme(self, palette: ThemePalette) -> None:
        self._palette = palette
        p = palette
        bg = "rgba(255, 255, 255, 238)" if p.name == "light" else "rgba(26, 30, 39, 238)"
        self.setStyleSheet(
            f"QFrame#CanvasCpuReadyHUD {{"
            f"  background-color: {bg};"
            f"  border: 1px solid {p.border_strong};"
            f"  border-radius: 9px;"
            f"}}"
        )
        self._sep.setStyleSheet(f"background-color: {p.border}; border: none;")
        self._refresh_labels()


class AlertBannerHUD(QFrame):
    """High-contrast alert pill (Deadlock / Race Condition) with 2-line wrap and 'Ask AI to Explain'."""

    explain_clicked = Signal(str)

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.setObjectName("CanvasAlertBannerHUD")
        self.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
        self._alert_text = ""

        layout = QHBoxLayout(self)
        layout.setContentsMargins(12, 7, 8, 7)
        layout.setSpacing(10)

        self._icon_lbl = QLabel("⚠")
        self._icon_lbl.setFixedWidth(18)
        layout.addWidget(self._icon_lbl, 0, Qt.AlignmentFlag.AlignVCenter)

        self._msg_lbl = QLabel("")
        self._msg_lbl.setWordWrap(True)
        msg_font = QFont("Segoe UI Variable Text")
        msg_font.setPixelSize(12)
        msg_font.setWeight(QFont.Weight.Bold)
        self._msg_lbl.setFont(msg_font)
        self._msg_lbl.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)
        layout.addWidget(self._msg_lbl, 1, Qt.AlignmentFlag.AlignVCenter)

        self._ask_btn = QPushButton("Ask AI to Explain")
        self._ask_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self._ask_btn.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
        self._ask_btn.clicked.connect(self._on_explain)
        layout.addWidget(self._ask_btn, 0, Qt.AlignmentFlag.AlignVCenter)

        self.apply_theme(LIGHT_THEME)
        self.hide()

    def _on_explain(self) -> None:
        if self._alert_text:
            self.explain_clicked.emit(
                f"Explain why this alert happened right now and how to prevent it: {self._alert_text}"
            )

    def single_line_width(self) -> int:
        """Ideal single-line banner width without wrapping."""
        if not self._alert_text:
            return 0
        fm = QFontMetrics(self._msg_lbl.font())
        btn_w = max(116, self._ask_btn.sizeHint().width())
        return fm.horizontalAdvance(self._alert_text) + btn_w + 68

    def set_alert(self, text: Optional[str], max_width: int = 560) -> None:
        clean = (text or "").strip()
        self._alert_text = clean
        if not clean:
            self.hide()
            return
        self.fit_to_width(max_width)
        self.show()

    def fit_to_width(self, max_width: int) -> None:
        """Wrap cleanly up to 2–3 lines with zero mid-word clipping and dynamic height."""
        if not self._alert_text:
            return
        clamped_w = max(260, int(max_width))
        fm = QFontMetrics(self._msg_lbl.font())
        btn_w = max(116, self._ask_btn.sizeHint().width())
        overhead = 12 + 18 + 10 + 10 + btn_w + 8 + 6  # margins + icon + gaps + button + safety
        single_w = fm.horizontalAdvance(self._alert_text)

        if single_w + overhead <= clamped_w:
            target_w = min(clamped_w, single_w + overhead + 8)
            msg_w = single_w + 12
        else:
            target_w = clamped_w
            msg_w = max(130, target_w - overhead)

        self._msg_lbl.setText(self._alert_text)
        self._msg_lbl.setToolTip(self._alert_text)
        self._msg_lbl.setFixedWidth(msg_w)

        wrapped_rect = fm.boundingRect(
            0,
            0,
            msg_w,
            240,
            Qt.TextFlag.TextWordWrap,
            self._alert_text,
        )
        text_h = max(20, wrapped_rect.height() + 6)
        self._msg_lbl.setFixedHeight(text_h)

        banner_h = max(36, text_h + 16)
        self.setFixedSize(int(target_w), int(banner_h))

    def apply_theme(self, palette: ThemePalette) -> None:
        p = palette
        self.setStyleSheet(
            f"QFrame#CanvasAlertBannerHUD {{"
            f"  background-color: {p.red_bg};"
            f"  border: 1.5px solid {p.red_border};"
            f"  border-radius: 10px;"
            f"}}"
        )
        self._icon_lbl.setStyleSheet(
            f"color: {p.red_fg}; font-size: 13px; font-weight: 700; background: transparent;"
        )
        self._msg_lbl.setStyleSheet(
            f"color: {p.red_fg}; font-size: 11.5px; font-weight: 700; background: transparent;"
        )
        btn_hover = "#B91C1C" if p.name == "light" else "#EF4444"
        self._ask_btn.setStyleSheet(
            f"QPushButton {{"
            f"  background-color: {p.red_fg};"
            f"  color: {'#FFFFFF' if p.name == 'light' else '#111318'};"
            f"  border: none;"
            f"  border-radius: 7px;"
            f"  padding: 4px 10px;"
            f"  font-size: 11px;"
            f"  font-weight: 700;"
            f"  min-height: 18px;"
            f"}}"
            f"QPushButton:hover {{ background-color: {btn_hover}; }}"
        )
        if self._alert_text:
            self.fit_to_width(max(260, self.width()))
        else:
            self.adjustSize()


class ZoomPillHUD(QFrame):
    """Floating bottom-right zoom & navigation pill (− | 100% | + | Fit)."""

    zoom_out_clicked = Signal()
    zoom_in_clicked = Signal()
    reset_clicked = Signal()
    fit_clicked = Signal()

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.setObjectName("CanvasZoomPillHUD")
        self.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)

        layout = QHBoxLayout(self)
        layout.setContentsMargins(6, 4, 6, 4)
        layout.setSpacing(3)

        self._out_btn = QPushButton("−")
        self._out_btn.setToolTip("Zoom out")
        self._out_btn.setFixedSize(26, 24)
        self._out_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self._out_btn.clicked.connect(self.zoom_out_clicked.emit)

        self._pct_btn = QPushButton("100%")
        self._pct_btn.setToolTip("Reset zoom to 100%")
        self._pct_btn.setFixedHeight(24)
        self._pct_btn.setMinimumWidth(46)
        self._pct_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self._pct_btn.clicked.connect(self.reset_clicked.emit)

        self._in_btn = QPushButton("+")
        self._in_btn.setToolTip("Zoom in")
        self._in_btn.setFixedSize(26, 24)
        self._in_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self._in_btn.clicked.connect(self.zoom_in_clicked.emit)

        self._sep = QFrame()
        self._sep.setFixedWidth(1)
        self._sep.setFixedHeight(16)

        self._fit_btn = QPushButton("Fit")
        self._fit_btn.setToolTip("Fit entire diagram into view")
        self._fit_btn.setFixedSize(36, 24)
        self._fit_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self._fit_btn.clicked.connect(self.fit_clicked.emit)

        layout.addWidget(self._out_btn)
        layout.addWidget(self._pct_btn)
        layout.addWidget(self._in_btn)
        layout.addWidget(self._sep)
        layout.addWidget(self._fit_btn)

        self.apply_theme(LIGHT_THEME)

    def set_zoom_percent(self, percent: int) -> None:
        self._pct_btn.setText(f"{percent}%")

    def apply_theme(self, palette: ThemePalette) -> None:
        p = palette
        bg = "rgba(255, 255, 255, 238)" if p.name == "light" else "rgba(26, 30, 39, 238)"
        hover = p.bg_card_elevated
        self.setStyleSheet(
            f"QFrame#CanvasZoomPillHUD {{"
            f"  background-color: {bg};"
            f"  border: 1px solid {p.border_strong};"
            f"  border-radius: 10px;"
            f"}}"
            f"QFrame#CanvasZoomPillHUD QPushButton {{"
            f"  background: transparent;"
            f"  border: none;"
            f"  border-radius: 6px;"
            f"  color: {p.text_primary};"
            f"  font-size: 11.5px;"
            f"  font-weight: 600;"
            f"  padding: 0px 4px;"
            f"  min-height: 0px;"
            f"}}"
            f"QFrame#CanvasZoomPillHUD QPushButton:hover {{"
            f"  background-color: {hover};"
            f"  color: {p.accent_text};"
            f"}}"
        )
        self._pct_btn.setStyleSheet(
            f"font-family: 'Cascadia Code', 'Consolas', monospace; font-size: 11px; "
            f"font-weight: 600; color: {p.text_secondary};"
        )
        self._sep.setStyleSheet(f"background-color: {p.border}; border: none;")
        self.adjustSize()


# ---------------------------------------------------------------------------
# Public Centerpiece Widget: ConcurrencyCanvasView
# ---------------------------------------------------------------------------


class ConcurrencyCanvasView(QGraphicsView):
    """Interactive zoomable/pannable 2D Producer-Consumer Bounded Buffer canvas."""

    node_selected = Signal(str, str)  # (kind, node_id)
    ask_ai_requested = Signal(str)    # prompt sent directly to Local AI chat
    zoom_changed = Signal(int)        # current zoom percentage (40..250)

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self._palette: ThemePalette = LIGHT_THEME
        self._snapshot: Optional[SimSnapshot] = None

        # Selection & camera state
        self._selected_key: Optional[tuple[str, str]] = None
        self._zoom_percent: float = 100.0
        self._target_zoom_percent: float = 100.0
        self._focused_target: Optional[str] = None
        self._user_adjusted_camera: bool = False
        self._initial_fit_done: bool = False

        # Manual background panning state (preserves crisp item clicks)
        self._panning: bool = False
        self._pan_moved: bool = False
        self._pan_start_pos: QPoint = QPoint()

        # Transfer animation deduplication & lifetime tracking
        self._last_transfer_sig: Optional[tuple[int, int, str, int]] = None
        self._active_transfer_anims: list[tuple[QVariantAnimation, TransferTokenItem]] = []
        self._camera_anim: Optional[QVariantAnimation] = None
        self._highlight_anim: Optional[QVariantAnimation] = None

        # Scene & persistent structural items
        self._scene = ConcurrencyScene(self)
        self.setScene(self._scene)

        self._flow_layer = FlowTrackLayer()
        self._scene.addItem(self._flow_layer)

        self._sem_bank_frame = SemaphoreBankFrameItem(self._palette)
        self._scene.addItem(self._sem_bank_frame)

        self._sem_cards: dict[str, SemaphoreCardItem] = {}
        self._build_semaphore_cards()

        self._cs_frame = CriticalSectionFrameItem(
            self._palette,
            on_select=self._handle_select,
            on_ask_ai=self.ask_ai_requested.emit,
        )
        self._scene.addItem(self._cs_frame)

        self._pointer_overlay = PointerOverlayItem(self._palette)
        self._scene.addItem(self._pointer_overlay)

        self._highlight_ring = HighlightRingItem(self._palette)
        self._scene.addItem(self._highlight_ring)

        # Dynamic node registries (reused in-place across frames!)
        self._process_items: dict[str, ProcessNodeItem] = {}
        self._slot_items: list[BufferSlotItem] = []
        self._slot_capacity: int = 0
        self._slot_compact: bool = False

        # High-craft anti-aliased rendering flags
        self.setRenderHints(
            QPainter.RenderHint.Antialiasing
            | QPainter.RenderHint.TextAntialiasing
            | QPainter.RenderHint.SmoothPixmapTransform
        )
        self.setFrameShape(QFrame.Shape.NoFrame)
        self.setViewportUpdateMode(QGraphicsView.ViewportUpdateMode.FullViewportUpdate)
        self.setTransformationAnchor(QGraphicsView.ViewportAnchor.AnchorViewCenter)
        self.setResizeAnchor(QGraphicsView.ViewportAnchor.AnchorViewCenter)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.setMinimumSize(QSize(360, 320))
        self.setBackgroundBrush(QBrush(QColor(self._palette.bg_canvas)))

        # Viewport-pinned HUD overlays
        self._state_key_hud = StateKeyHUD(self.viewport())
        self._cpu_queue_hud = CpuReadyQueueHUD(self.viewport())
        self._alert_hud = AlertBannerHUD(self.viewport())
        self._alert_hud.explain_clicked.connect(self.ask_ai_requested.emit)

        self._zoom_hud = ZoomPillHUD(self.viewport())
        self._zoom_hud.zoom_out_clicked.connect(self.zoom_out)
        self._zoom_hud.zoom_in_clicked.connect(self.zoom_in)
        self._zoom_hud.reset_clicked.connect(self.reset_zoom)
        self._zoom_hud.fit_clicked.connect(self.fit_all)

        self.apply_theme(self._palette)
        self._position_overlays()

    # ------------------------------------------------------------------
    # Static Scene Sub-Builders
    # ------------------------------------------------------------------

    def _build_semaphore_cards(self) -> None:
        card_w = SemaphoreCardItem.CARD_W
        gap = 8.0
        start_x = SEM_BANK_RECT.left() + 10.0
        card_y = SEM_BANK_RECT.top() + 40.0
        for idx, name in enumerate(("empty", "mutex", "full")):
            card = SemaphoreCardItem(
                sem_name=name,
                palette=self._palette,
                on_select=self._handle_select,
                on_ask_ai=self.ask_ai_requested.emit,
                on_focus=self.focus_target,
            )
            card.setPos(start_x + idx * (card_w + gap), card_y)
            self._scene.addItem(card)
            self._sem_cards[name] = card

    def _rebuild_slots_if_needed(self, capacity: int) -> None:
        capacity = max(2, min(12, int(capacity)))
        if capacity == self._slot_capacity and len(self._slot_items) == capacity:
            return

        for old in self._slot_items:
            self._scene.removeItem(old)
        self._slot_items.clear()
        self._slot_capacity = capacity
        self._slot_compact = capacity > 8

        usable_w = BUFFER_STAGE_RECT.width() - 24.0
        if not self._slot_compact:
            gap = 9.0 if capacity <= 6 else 6.0
            slot_w = min(68.0, (usable_w - (capacity - 1) * gap) / capacity)
            slot_h = 84.0
            row_w = capacity * slot_w + (capacity - 1) * gap
            start_x = BUFFER_STAGE_RECT.left() + (BUFFER_STAGE_RECT.width() - row_w) / 2.0
            slot_y = BUFFER_STAGE_RECT.top() + 60.0

            for idx in range(capacity):
                slot = BufferSlotItem(
                    slot_index=idx,
                    slot_w=slot_w,
                    slot_h=slot_h,
                    compact=False,
                    palette=self._palette,
                    on_select=self._handle_select,
                    on_ask_ai=self.ask_ai_requested.emit,
                )
                slot.setPos(start_x + idx * (slot_w + gap), slot_y)
                self._scene.addItem(slot)
                self._slot_items.append(slot)
        else:
            top_count = (capacity + 1) // 2
            bot_count = capacity - top_count
            gap = 8.0
            slot_w = min(62.0, (usable_w - (top_count - 1) * gap) / top_count)
            slot_h = 52.0

            row1_w = top_count * slot_w + (top_count - 1) * gap
            row1_x = BUFFER_STAGE_RECT.left() + (BUFFER_STAGE_RECT.width() - row1_w) / 2.0
            row1_y = BUFFER_STAGE_RECT.top() + 34.0

            row2_w = bot_count * slot_w + (bot_count - 1) * gap
            row2_x = BUFFER_STAGE_RECT.left() + (BUFFER_STAGE_RECT.width() - row2_w) / 2.0
            row2_y = BUFFER_STAGE_RECT.top() + 144.0

            for idx in range(capacity):
                slot = BufferSlotItem(
                    slot_index=idx,
                    slot_w=slot_w,
                    slot_h=slot_h,
                    compact=True,
                    palette=self._palette,
                    on_select=self._handle_select,
                    on_ask_ai=self.ask_ai_requested.emit,
                )
                if idx < top_count:
                    slot.setPos(row1_x + idx * (slot_w + gap), row1_y)
                else:
                    col = idx - top_count
                    slot.setPos(row2_x + col * (slot_w + gap), row2_y)
                self._scene.addItem(slot)
                self._slot_items.append(slot)

    def _sync_process_column(
        self,
        processes: list[ProcessSnapshot],
        col_x: float,
    ) -> dict[str, QPointF]:
        """Create/reuse and vertically center process cards for a column (1..6)."""
        n = len(processes)
        if n <= 4:
            card_h = 90.0
            gap = 16.0
        elif n == 5:
            card_h = 86.0
            gap = 13.0
        else:
            card_h = 82.0
            gap = 11.0

        total_h = n * card_h + max(0, n - 1) * gap
        avail_h = PROC_AREA_BOTTOM - PROC_AREA_TOP
        start_y = PROC_AREA_TOP + max(0.0, (avail_h - total_h) / 2.0)

        anchors: dict[str, QPointF] = {}
        for idx, proc in enumerate(processes):
            item = self._process_items.get(proc.pid)
            if item is None:
                item = ProcessNodeItem(
                    snapshot=proc,
                    card_height=card_h,
                    palette=self._palette,
                    on_select=self._handle_select,
                    on_ask_ai=self.ask_ai_requested.emit,
                    on_focus=self.focus_target,
                    on_fit_all=self.fit_all,
                )
                self._scene.addItem(item)
                self._process_items[proc.pid] = item
            else:
                item.set_card_height(card_h)
                item.set_data(proc, self._palette)

            item.setPos(col_x, start_y + idx * (card_h + gap))
            item.set_selected_state(self._selected_key == ("process", proc.pid))
            anchors[proc.pid] = item.flow_anchor()
        return anchors

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def apply_theme(self, palette: ThemePalette) -> None:
        """Apply Light or Dark ThemePalette across scene, vector items, and HUD overlays."""
        self._palette = palette
        self.setBackgroundBrush(QBrush(QColor(palette.bg_canvas)))
        self._scene.set_palette(palette)
        self._flow_layer.set_palette(palette)
        self._highlight_ring.set_palette(palette)

        for _, token in self._active_transfer_anims:
            token.set_palette(palette)

        self._state_key_hud.apply_theme(palette)
        self._cpu_queue_hud.apply_theme(palette)
        self._alert_hud.apply_theme(palette)
        self._zoom_hud.apply_theme(palette)

        if self._snapshot is not None:
            self.update_snapshot(self._snapshot, animate=False)
        else:
            self._sem_bank_frame.set_data(ScenarioMode.SYNCHRONIZED, False, palette)
            self._cs_frame.set_data(None, palette)
            for card in self._sem_cards.values():
                card.set_data(None, ScenarioMode.SYNCHRONIZED, palette)

        self._position_overlays()

    def update_snapshot(self, snapshot: SimSnapshot, animate: bool = True) -> None:
        """Update all visual nodes from an immutable SimSnapshot (with optional transfer animation)."""
        self._snapshot = snapshot

        # 1. Process columns (reusing existing cards in-place)
        active_pids = {pr.pid for pr in snapshot.processes}
        for stale_pid in list(self._process_items.keys()):
            if stale_pid not in active_pids:
                stale_item = self._process_items.pop(stale_pid)
                self._scene.removeItem(stale_item)

        producers = [pr for pr in snapshot.processes if pr.role == ProcessRole.PRODUCER]
        consumers = [pr for pr in snapshot.processes if pr.role == ProcessRole.CONSUMER]
        prod_anchors = self._sync_process_column(producers, LEFT_COL_X)
        cons_anchors = self._sync_process_column(consumers, RIGHT_COL_X)

        # 2. Semaphore Control Unit
        self._sem_bank_frame.set_data(
            snapshot.scenario,
            snapshot.metrics.deadlock_detected,
            self._palette,
        )
        sem_bottom_anchors: dict[str, QPointF] = {}
        for name, card in self._sem_cards.items():
            card.set_data(snapshot.semaphores.get(name), snapshot.scenario, self._palette)
            card.set_selected_state(self._selected_key == ("semaphore", name))
            sem_bottom_anchors[name] = card.bottom_center_scene()

        # 3. Critical Section & Bounded Buffer Slots
        self._cs_frame.set_data(snapshot, self._palette)
        self._cs_frame.set_selected_state(self._selected_key == ("buffer", "buffer"))
        self._rebuild_slots_if_needed(snapshot.buffer_capacity)

        in_rect: Optional[QRectF] = None
        out_rect: Optional[QRectF] = None
        for idx, slot in enumerate(self._slot_items):
            item_val = snapshot.buffer_slots[idx] if idx < len(snapshot.buffer_slots) else None
            is_in = idx == snapshot.in_ptr
            is_out = idx == snapshot.out_ptr
            slot.set_data(item_val, is_in, is_out, self._palette)
            slot.set_selected_state(self._selected_key == ("slot", str(idx)))
            if is_in:
                in_rect = slot.slot_rect_scene()
            if is_out:
                out_rect = slot.slot_rect_scene()

        self._pointer_overlay.set_data(
            in_rect=in_rect,
            out_rect=out_rect,
            in_idx=snapshot.in_ptr,
            out_idx=snapshot.out_ptr,
            compact=self._slot_compact,
            palette=self._palette,
        )

        # 4. Curved Flow Tracks & Control Bus
        self._flow_layer.update_layout(
            snapshot=snapshot,
            producer_anchors=prod_anchors,
            consumer_anchors=cons_anchors,
            sem_bottom_anchors=sem_bottom_anchors,
        )

        # 5. CPU/Ready Queue HUD & Conditional Alert Banner HUD
        self._cpu_queue_hud.update_snapshot(snapshot)
        max_banner_w = max(280, self.viewport().width() - 32)
        self._alert_hud.set_alert(snapshot.alert_banner, max_width=max_banner_w)
        self._position_overlays()

        # 6. 60fps Animated Item Transfer Packet
        if not animate:
            self._clear_transfer_animations()
        transfer = snapshot.latest_transfer
        if transfer is not None:
            sig = (transfer.step, transfer.item.item_id, transfer.kind, transfer.slot_index)
            if animate and sig != self._last_transfer_sig:
                self._last_transfer_sig = sig
                self._spawn_transfer_animation(transfer)
            elif not animate:
                self._last_transfer_sig = sig

    def zoom_in(self, factor: float = 1.2) -> None:
        """Zoom in around center by multiplier factor."""
        self._stop_camera_anim()
        self._user_adjusted_camera = True
        self.set_zoom_percent(self._zoom_percent * max(1.05, float(factor)))

    def zoom_out(self, factor: float = 1.2) -> None:
        """Zoom out around center by divisor factor."""
        self._stop_camera_anim()
        self._user_adjusted_camera = True
        self.set_zoom_percent(self._zoom_percent / max(1.05, float(factor)))

    def set_zoom_percent(self, percent: float) -> None:
        """Set exact zoom percentage clamped to [40, 250]."""
        self._stop_camera_anim()
        self._user_adjusted_camera = True
        clamped = max(MIN_ZOOM_PERCENT, min(MAX_ZOOM_PERCENT, float(percent)))
        self._apply_scale_preserving_center(clamped / 100.0)
        self._target_zoom_percent = clamped
        self._sync_zoom_ui()

    def reset_zoom(self) -> None:
        """Reset canvas zoom to crisp 100% centered on the diagram."""
        self._stop_camera_anim()
        self._stop_highlight_anim()
        self._user_adjusted_camera = True
        self._focused_target = None
        self.setTransform(QTransform.fromScale(1.0, 1.0))
        self.centerOn(SCENE_RECT.center())
        self._zoom_percent = 100.0
        self._target_zoom_percent = 100.0
        self._sync_zoom_ui()

    def fit_all(self) -> None:
        """Fit the entire concurrency architecture cleanly inside the viewport."""
        self._stop_camera_anim()
        self._stop_highlight_anim()
        self._focused_target = None
        vw = max(1, self.viewport().width())
        vh = max(1, self.viewport().height())
        if vw <= 10 or vh <= 10:
            return

        pad_x = 4.0
        pad_y = 6.0
        scale = min((vw - pad_x * 2.0) / SCENE_WIDTH, (vh - pad_y * 2.0) / SCENE_HEIGHT)
        clamped_pct = max(MIN_ZOOM_PERCENT, min(MAX_ZOOM_PERCENT, scale * 100.0))
        final_scale = clamped_pct / 100.0

        self.setTransform(QTransform.fromScale(final_scale, final_scale))
        self.centerOn(SCENE_RECT.center())
        self._zoom_percent = clamped_pct
        self._target_zoom_percent = clamped_pct
        self._sync_zoom_ui()

    def focus_target(self, target: str) -> bool:
        """Focus camera cleanly on a named target with smooth settle glide & highlight pulse."""
        canonical, rect = self._resolve_target(target)
        if canonical is None:
            return False
        if canonical == "all":
            self._user_adjusted_camera = False
            self.fit_all()
            return True
        if rect is None or rect.isNull():
            return False

        self._stop_camera_anim()
        self._user_adjusted_camera = True
        self._focused_target = canonical

        raw_vw = self.viewport().width()
        raw_vh = self.viewport().height()
        vw = raw_vw if raw_vw > 40 else 800
        vh = raw_vh if raw_vh > 40 else 680

        # Account for top-left State Key HUD & bottom Zoom Pill when computing focus framing
        top_hud_h = max(54, self._state_key_hud.height() + 14)
        usable_vh = max(240, vh - top_hud_h - 34)

        pad_x = 110.0 if rect.width() < 300 else 76.0
        pad_y = 110.0 if rect.height() < 220 else 68.0
        desired_scale = min(
            vw / (rect.width() + pad_x),
            usable_vh / (rect.height() + pad_y),
        )
        # Ensure focus feels unmistakably zoomed-in while framing cleanly below top HUD
        min_focus_scale = 1.15 if rect.width() < 520 else 0.95
        max_focus_scale = 1.85 if rect.width() < 300 else 1.48
        target_scale = max(
            MIN_ZOOM_PERCENT / 100.0,
            min(MAX_ZOOM_PERCENT / 100.0, max(min_focus_scale, min(max_focus_scale, desired_scale))),
        )
        target_pct = target_scale * 100.0
        self._target_zoom_percent = target_pct

        # Shift camera center slightly upward in scene coords (~26-34px) so the focused
        # node/Critical Section frames cleanly below the top-left STATE KEY HUD.
        y_shift = min(34.0, max(24.0, (top_hud_h * 0.56) / target_scale))
        center_pt = QPointF(rect.center().x(), rect.center().y() - y_shift)

        # Immediately frame target at 92% of final zoom (so synchronous screenshots
        # and state checks are instantly centered & zoomed!), then smoothly ease
        # the final 8% settle glide when visible.
        if not self.isVisible():
            self.setTransform(QTransform.fromScale(target_scale, target_scale))
            self.centerOn(center_pt)
            self._zoom_percent = target_pct
            self._sync_zoom_ui()
        else:
            start_scale = max(MIN_ZOOM_PERCENT / 100.0, target_scale * 0.92)
            self.setTransform(QTransform.fromScale(start_scale, start_scale))
            self.centerOn(center_pt)
            self._zoom_percent = target_pct
            self._sync_zoom_ui()

            anim = QVariantAnimation(self)
            anim.setDuration(190)
            anim.setStartValue(0.0)
            anim.setEndValue(1.0)
            anim.setEasingCurve(QEasingCurve.Type.OutCubic)

            def _on_step(val: float) -> None:
                s = start_scale + (target_scale - start_scale) * float(val)
                self.setTransform(QTransform.fromScale(s, s))
                self.centerOn(center_pt)
                self._zoom_percent = s * 100.0
                self._zoom_hud.set_zoom_percent(int(round(self._zoom_percent)))

            def _on_done() -> None:
                self._zoom_percent = target_pct
                self._sync_zoom_ui()
                self._camera_anim = None

            anim.valueChanged.connect(_on_step)
            anim.finished.connect(_on_done)
            self._camera_anim = anim
            anim.start()

        self._pulse_highlight_rect(rect)
        return True

    def highlight_target(self, target: str) -> bool:
        """Pulse a luminous focus ring around a named diagram component."""
        canonical, rect = self._resolve_target(target)
        if canonical is None:
            return False
        if canonical == "all":
            self._pulse_highlight_rect(QRectF(24.0, 104.0, SCENE_WIDTH - 48.0, 620.0))
            return True
        if rect is None or rect.isNull():
            return False
        self._pulse_highlight_rect(rect)
        return True

    def get_camera_state(self) -> dict:
        """Return the current camera zoom percentage and focused target."""
        zoom_val = self._target_zoom_percent if self._camera_anim is not None else self._zoom_percent
        return {
            "zoom_percent": int(round(zoom_val)),
            "focused_target": self._focused_target,
        }

    # ------------------------------------------------------------------
    # Target Resolution & Animation Internals
    # ------------------------------------------------------------------

    def _resolve_target(self, raw: str) -> tuple[Optional[str], Optional[QRectF]]:
        """Map flexible natural/API target names to canonical key + scene QRectF."""
        key = (raw or "").strip().lower().replace("-", "_").replace(" ", "_")
        if not key:
            return None, None

        if key in ("all", "overview", "reset", "scene", "diagram", "everything"):
            return "all", SCENE_RECT

        if key in ("buffer", "bounded_buffer", "shared_buffer", "slots", "ring_buffer"):
            return "buffer", CS_FRAME_RECT

        if key in ("critical_section", "cs", "critical", "mutual_exclusion", "bay"):
            return "critical_section", CS_FRAME_RECT

        if key in ("semaphores", "semaphore", "semaphore_bank", "control_unit", "sem"):
            return "semaphores", SEM_BANK_RECT

        if key in ("empty", "full", "mutex"):
            card = self._sem_cards.get(key)
            if card is not None:
                return key, card.mapRectToScene(QRectF(0.0, 0.0, SemaphoreCardItem.CARD_W, SemaphoreCardItem.CARD_H))
            return None, None

        if key in ("producers", "producer", "producer_column"):
            rects = [
                it.mapRectToScene(it.card_rect())
                for pid, it in self._process_items.items()
                if pid.upper().startswith("P")
            ]
            if rects:
                united = rects[0]
                for r in rects[1:]:
                    united = united.united(r)
                return "producers", united.adjusted(0.0, -34.0, 0.0, 6.0)
            return "producers", QRectF(LEFT_COL_X, PROC_HEADER_Y, COL_CARD_W, 460.0)

        if key in ("consumers", "consumer", "consumer_column"):
            rects = [
                it.mapRectToScene(it.card_rect())
                for pid, it in self._process_items.items()
                if pid.upper().startswith("C")
            ]
            if rects:
                united = rects[0]
                for r in rects[1:]:
                    united = united.united(r)
                return "consumers", united.adjusted(0.0, -34.0, 0.0, 6.0)
            return "consumers", QRectF(RIGHT_COL_X, PROC_HEADER_Y, COL_CARD_W, 460.0)

        # Normalize "producer_1" / "producer1" -> "P1", "consumer_2" / "consumer2" -> "C2"
        compact = key.replace("_", "")
        if compact.startswith("producer") and compact[8:].isdigit():
            compact = f"p{compact[8:]}"
        elif compact.startswith("consumer") and compact[8:].isdigit():
            compact = f"c{compact[8:]}"

        pid_upper = compact.upper()
        if pid_upper in self._process_items:
            item = self._process_items[pid_upper]
            return pid_upper, item.mapRectToScene(item.card_rect())

        # Support buffer slot target ("slot_0", "slot0", "0".."11")
        slot_str = compact[4:] if compact.startswith("slot") else compact
        if slot_str.isdigit():
            idx = int(slot_str)
            if 0 <= idx < len(self._slot_items):
                return f"slot_{idx}", self._slot_items[idx].slot_rect_scene()

        return None, None

    def _pulse_highlight_rect(self, rect: QRectF) -> None:
        if self._highlight_anim is not None:
            self._highlight_anim.stop()
            self._highlight_anim = None

        self._highlight_ring.set_highlight(rect, 0.15)
        anim = QVariantAnimation(self)
        anim.setDuration(1250)
        anim.setStartValue(0.0)
        anim.setEndValue(1.0)
        anim.setEasingCurve(QEasingCurve.Type.Linear)

        def _on_val(v: float) -> None:
            self._highlight_ring.set_highlight(rect, float(v))

        def _on_fin() -> None:
            self._highlight_ring.setVisible(False)
            self._highlight_anim = None

        anim.valueChanged.connect(_on_val)
        anim.finished.connect(_on_fin)
        self._highlight_anim = anim
        anim.start()

    def _spawn_transfer_animation(self, transfer: TransferAnimation) -> None:
        """Animate a crisp floating Item Token along a smooth Bezier path over ~380ms."""
        if not (0 <= transfer.slot_index < len(self._slot_items)):
            return
        slot_center = self._slot_items[transfer.slot_index].center_scene()

        if transfer.kind == "produce":
            proc_item = self._process_items.get(transfer.source_id)
            if proc_item is None:
                return
            p0 = proc_item.flow_anchor()
            p3 = slot_center
            c1 = QPointF(p0.x() + 85.0, p0.y() - 18.0)
            c2 = QPointF(p3.x() - 75.0, p3.y() - 36.0)
        else:
            proc_item = self._process_items.get(transfer.target_id)
            if proc_item is None:
                return
            p0 = slot_center
            p3 = proc_item.flow_anchor()
            c1 = QPointF(p0.x() + 75.0, p0.y() - 36.0)
            c2 = QPointF(p3.x() - 85.0, p3.y() - 18.0)

        # Keep concurrent token count tidy
        while len(self._active_transfer_anims) >= 4:
            old_anim, old_tok = self._active_transfer_anims.pop(0)
            old_anim.stop()
            if old_tok.scene() is self._scene:
                self._scene.removeItem(old_tok)

        token = TransferTokenItem(transfer.item, self._palette)
        token.setPos(p0)
        self._scene.addItem(token)

        anim = QVariantAnimation(self)
        anim.setDuration(380)
        anim.setStartValue(0.0)
        anim.setEndValue(1.0)
        anim.setEasingCurve(QEasingCurve.Type.InOutCubic)

        pair = (anim, token)
        self._active_transfer_anims.append(pair)

        def _on_tick(val: float) -> None:
            t = float(val)
            token.setPos(_cubic_bezier_point(p0, c1, c2, p3, t))
            # Subtle entrance & landing scale/opacity polish
            if t < 0.14:
                op = t / 0.14
                sc = 0.85 + 0.15 * op
            elif t > 0.86:
                rem = (1.0 - t) / 0.14
                op = rem
                sc = 0.88 + 0.12 * rem
            else:
                op = 1.0
                sc = 1.0
            token.setOpacity(max(0.0, min(1.0, op)))
            token.setScale(sc)

        def _on_done() -> None:
            if pair in self._active_transfer_anims:
                self._active_transfer_anims.remove(pair)
            if token.scene() is self._scene:
                self._scene.removeItem(token)

        anim.valueChanged.connect(_on_tick)
        anim.finished.connect(_on_done)
        anim.start()

    def _clear_transfer_animations(self) -> None:
        while self._active_transfer_anims:
            anim, tok = self._active_transfer_anims.pop()
            anim.stop()
            if tok.scene() is self._scene:
                self._scene.removeItem(tok)

    def _stop_highlight_anim(self) -> None:
        if self._highlight_anim is not None:
            self._highlight_anim.stop()
            self._highlight_anim = None
        self._highlight_ring.setVisible(False)

    def _stop_camera_anim(self) -> None:
        if self._camera_anim is not None:
            self._camera_anim.stop()
            self._camera_anim = None

    def _apply_scale_preserving_center(self, scale: float) -> None:
        center = self.mapToScene(self.viewport().rect().center())
        self.setTransform(QTransform.fromScale(scale, scale))
        self.centerOn(center)
        self._zoom_percent = scale * 100.0

    def _sync_zoom_ui(self) -> None:
        pct = int(round(self._zoom_percent))
        self._zoom_hud.set_zoom_percent(pct)
        self.zoom_changed.emit(pct)

    def _handle_select(self, kind: str, node_id: str) -> None:
        self._selected_key = (kind, node_id)
        for pid, item in self._process_items.items():
            item.set_selected_state(kind == "process" and pid == node_id)
        for name, card in self._sem_cards.items():
            card.set_selected_state(kind == "semaphore" and name == node_id)
        self._cs_frame.set_selected_state(kind == "buffer" and node_id == "buffer")
        for idx, slot in enumerate(self._slot_items):
            slot.set_selected_state(kind == "slot" and str(idx) == node_id)
        self.node_selected.emit(kind, node_id)

    def _clear_selection(self) -> None:
        if self._selected_key is None:
            return
        self._selected_key = None
        for item in self._process_items.values():
            item.set_selected_state(False)
        for card in self._sem_cards.values():
            card.set_selected_state(False)
        self._cs_frame.set_selected_state(False)
        for slot in self._slot_items:
            slot.set_selected_state(False)

    # ------------------------------------------------------------------
    # Viewport HUD Overlay Positioning
    # ------------------------------------------------------------------

    def _position_overlays(self) -> None:
        vw = self.viewport().width()
        vh = self.viewport().height()
        if vw <= 0 or vh <= 0:
            return

        # 1. Top-Left Thread State Key (switches cleanly to compact mode on narrow panes)
        self._state_key_hud.set_compact(vw < 540)
        self._state_key_hud.adjustSize()
        self._state_key_hud.move(12, 10)
        self._state_key_hud.raise_()

        sk_w = self._state_key_hud.width()
        sk_h = self._state_key_hud.height()

        # 2. Compact CPU & Ready Queue Strip directly below State Key
        self._cpu_queue_hud.adjustSize()
        self._cpu_queue_hud.move(12, 10 + sk_h + 5)
        self._cpu_queue_hud.raise_()
        cq_h = self._cpu_queue_hud.height()

        # 3. Top Alert Banner (side-by-side when single-line fits, else wrapped below HUDs)
        if self._alert_hud.isVisible():
            side_space = vw - (12 + sk_w + 24)
            if side_space >= self._alert_hud.single_line_width() and side_space >= 360:
                self._alert_hud.fit_to_width(side_space)
                b_w = self._alert_hud.width()
                b_h = self._alert_hud.height()
                bx = 12 + sk_w + 12 + max(0, (side_space - b_w) // 2)
                by = 10 + max(0, (sk_h - b_h) // 2)
            else:
                self._alert_hud.fit_to_width(max(260, vw - 28))
                b_w = self._alert_hud.width()
                bx = max(14, (vw - b_w) // 2)
                by = 10 + sk_h + 5 + cq_h + 6
            self._alert_hud.move(bx, by)
            self._alert_hud.raise_()

        # 3. Bottom-Right Mini Zoom Pill
        self._zoom_hud.adjustSize()
        zw = self._zoom_hud.width()
        zh = self._zoom_hud.height()
        self._zoom_hud.move(max(12, vw - zw - 14), max(12, vh - zh - 12))
        self._zoom_hud.raise_()

    # ------------------------------------------------------------------
    # Qt Interaction Events (Wheel Zoom, Background Pan, Auto-Fit)
    # ------------------------------------------------------------------

    def showEvent(self, event) -> None:  # noqa: N802
        super().showEvent(event)
        self._position_overlays()
        if not self._initial_fit_done:
            self._initial_fit_done = True
            self.fit_all()

    def resizeEvent(self, event) -> None:  # noqa: N802
        super().resizeEvent(event)
        self._position_overlays()
        if not self._user_adjusted_camera and self._focused_target is None:
            self.fit_all()

    def wheelEvent(self, event: QWheelEvent) -> None:
        delta = event.angleDelta().y()
        if delta == 0:
            event.ignore()
            return
        self._stop_camera_anim()
        self._user_adjusted_camera = True

        factor = 1.12 if delta > 0 else (1.0 / 1.12)
        new_pct = max(MIN_ZOOM_PERCENT, min(MAX_ZOOM_PERCENT, self._zoom_percent * factor))
        if abs(new_pct - self._zoom_percent) < 0.05:
            event.accept()
            return

        # Zoom smoothly around mouse cursor using Qt's native AnchorUnderMouse
        old_anchor = self.transformationAnchor()
        self.setTransformationAnchor(QGraphicsView.ViewportAnchor.AnchorUnderMouse)
        cur_scale = self.transform().m11() or 1.0
        ratio = (new_pct / 100.0) / cur_scale
        self.scale(ratio, ratio)
        self.setTransformationAnchor(old_anchor)

        self._zoom_percent = new_pct
        self._target_zoom_percent = new_pct
        self._sync_zoom_ui()
        event.accept()

    def mousePressEvent(self, event) -> None:  # noqa: N802
        if event.button() == Qt.MouseButton.LeftButton:
            clicked = self.itemAt(event.position().toPoint())
            # Interactive nodes handle selection; empty canvas / backdrop initiates pan
            if clicked is None or isinstance(
                clicked, (FlowTrackLayer, SemaphoreBankFrameItem, PointerOverlayItem, HighlightRingItem)
            ):
                self._stop_camera_anim()
                self._panning = True
                self._pan_moved = False
                self._pan_start_pos = event.position().toPoint()
                self.viewport().setCursor(Qt.CursorShape.ClosedHandCursor)
                event.accept()
                return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event) -> None:  # noqa: N802
        if self._panning:
            cur = event.position().toPoint()
            delta = cur - self._pan_start_pos
            if delta.manhattanLength() > 3:
                self._pan_moved = True
                self._user_adjusted_camera = True
            self._pan_start_pos = cur
            h_bar = self.horizontalScrollBar()
            v_bar = self.verticalScrollBar()
            h_bar.setValue(h_bar.value() - delta.x())
            v_bar.setValue(v_bar.value() - delta.y())
            event.accept()
            return
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event) -> None:  # noqa: N802
        if event.button() == Qt.MouseButton.LeftButton and self._panning:
            self._panning = False
            self.viewport().unsetCursor()
            if not self._pan_moved:
                self._clear_selection()
            event.accept()
            return
        super().mouseReleaseEvent(event)
