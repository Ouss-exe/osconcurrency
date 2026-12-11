"""Left-hand Local AI Assistant chat sidebar with non-blocking QThread execution."""

from __future__ import annotations

import html
import re
from typing import TYPE_CHECKING, Any

from PySide6.QtCore import QPoint, QRect, QSize, Qt, QThread, QTimer, Signal
from PySide6.QtGui import QKeyEvent
from PySide6.QtWidgets import (
    QApplication,
    QComboBox,
    QDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLayout,
    QPlainTextEdit,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

from ui.theme import FONT_MONO, LIGHT_THEME, ThemePalette

if TYPE_CHECKING:
    from ai.assistant import AssistantReply, LocalAssistant, PlannedResponse


QUICK_PROMPTS: list[tuple[str, str]] = [
    ("Slow prod, fast cons", "Slow down the producer threads and increase the speed of the consumer threads"),
    ("Zoom in on buffer", "Zoom in on the buffer"),
    ("Why is a thread blocked?", "Why is a thread blocked right now?"),
    ("Ready / Running / Blocked", "Explain the Ready, Running, and Blocked thread states"),
    ("Show deadlock demo", "Show deadlock demo"),
    ("Explain semaphores", "Explain how empty, full, and mutex semaphores work together"),
]


def _format_pct(val: Any) -> str:
    if val is None:
        return "—"
    try:
        f = float(val)
    except (TypeError, ValueError):
        return str(val)
    pct = f * 100.0 if 0.0 <= f <= 1.0 else f
    return f"{pct:.1f}%"


def _format_last_prediction(pred: Any) -> str:
    if not pred:
        return "None yet"
    if isinstance(pred, dict):
        intent = pred.get("intent") or pred.get("predicted_intent") or pred.get("label") or "—"
        conf = pred.get("confidence")
        if conf is not None:
            return f"{intent} ({_format_pct(conf)})"
        return str(intent)
    if isinstance(pred, (tuple, list)) and len(pred) >= 2:
        return f"{pred[0]} ({_format_pct(pred[1])})"
    return str(pred)


def _safe_model_info(assistant: Any) -> dict[str, Any]:
    fn = getattr(assistant, "model_info", None)
    if callable(fn):
        try:
            res = fn()
            if isinstance(res, dict):
                return res
        except Exception:
            pass
    return {}


class FlowLayout(QLayout):
    """Responsive wrapping flow layout for prompt chips and executed action chips."""

    def __init__(self, parent: QWidget | None = None, margin: int = 0, h_spacing: int = 6, v_spacing: int = 6) -> None:
        super().__init__(parent)
        self._items: list[Any] = []
        self._h_space = h_spacing
        self._v_space = v_spacing
        self.setContentsMargins(margin, margin, margin, margin)

    def addItem(self, item) -> None:  # noqa: N802
        self._items.append(item)

    def count(self) -> int:
        return len(self._items)

    def itemAt(self, index: int):  # noqa: N802
        if 0 <= index < len(self._items):
            return self._items[index]
        return None

    def takeAt(self, index: int):  # noqa: N802
        if 0 <= index < len(self._items):
            return self._items.pop(index)
        return None

    def expandingDirections(self) -> Qt.Orientations:  # noqa: N802
        return Qt.Orientations(0)

    def hasHeightForWidth(self) -> bool:  # noqa: N802
        return True

    def heightForWidth(self, width: int) -> int:  # noqa: N802
        return self._do_layout(QRect(0, 0, width, 0), test_only=True)

    def setGeometry(self, rect: QRect) -> None:  # noqa: N802
        super().setGeometry(rect)
        self._do_layout(rect, test_only=False)

    def sizeHint(self) -> QSize:  # noqa: N802
        return self.minimumSize()

    def minimumSize(self) -> QSize:  # noqa: N802
        size = QSize()
        for item in self._items:
            size = size.expandedTo(item.minimumSize())
        margins = self.contentsMargins()
        size += QSize(margins.left() + margins.right(), margins.top() + margins.bottom())
        return size

    def _do_layout(self, rect: QRect, test_only: bool) -> int:
        margins = self.contentsMargins()
        effective = rect.adjusted(margins.left(), margins.top(), -margins.right(), -margins.bottom())
        x = effective.x()
        y = effective.y()
        line_height = 0

        for item in self._items:
            hint = item.sizeHint()
            next_x = x + hint.width() + self._h_space
            if next_x - self._h_space > effective.right() + 1 and line_height > 0:
                x = effective.x()
                y = y + line_height + self._v_space
                next_x = x + hint.width() + self._h_space
                line_height = 0
            if not test_only:
                item.setGeometry(QRect(QPoint(x, y), hint))
            x = next_x
            line_height = max(line_height, hint.height())

        return y + line_height - rect.y() + margins.bottom()


def _markdown_to_html(text: str, palette: ThemePalette) -> str:
    """Convert lightweight Markdown (bold, inline code, fences, lists) to crisp Qt rich HTML."""
    p = palette
    # Split out fenced code blocks first so their contents stay verbatim
    parts = re.split(r"```(?:[a-zA-Z0-9_+-]*)\n?(.*?)```", text, flags=re.DOTALL)
    out_blocks: list[str] = []

    def format_inline(segment: str) -> str:
        escaped = html.escape(segment)
        # Inline code
        escaped = re.sub(
            r"`([^`]+)`",
            lambda m: (
                f"<code style='font-family:{FONT_MONO}; font-size:11.5px; "
                f"background:{p.bg_card_elevated}; color:{p.accent_text}; "
                f"padding:1px 4px;'>{m.group(1)}</code>"
            ),
            escaped,
        )
        # Bold
        escaped = re.sub(r"\*\*([^*]+)\*\*", r"<b>\1</b>", escaped)
        # Italic
        escaped = re.sub(r"(?<!\*)\*([^*]+)\*(?!\*)", r"<i>\1</i>", escaped)
        return escaped

    for idx, part in enumerate(parts):
        if idx % 2 == 1:
            code_escaped = html.escape(part.strip("\n"))
            out_blocks.append(
                f"<pre style='background:{p.bg_card_elevated}; border:1px solid {p.border}; "
                f"padding:7px 9px; margin:6px 0; font-family:{FONT_MONO}; font-size:11px; "
                f"color:{p.text_primary}; white-space:pre-wrap;'>{code_escaped}</pre>"
            )
            continue

        lines = part.splitlines()
        in_ul = False
        in_ol = False
        buf: list[str] = []

        def close_lists() -> None:
            nonlocal in_ul, in_ol
            if in_ul:
                buf.append("</ul>")
                in_ul = False
            if in_ol:
                buf.append("</ol>")
                in_ol = False

        for raw_line in lines:
            stripped = raw_line.strip()
            if not stripped:
                close_lists()
                buf.append("<div style='height:5px;'></div>")
                continue

            heading_m = re.match(r"^(#{1,3})\s+(.*)$", stripped)
            if heading_m:
                close_lists()
                buf.append(
                    f"<div style='font-weight:700; color:{p.text_primary}; margin:5px 0 3px 0;'>"
                    f"{format_inline(heading_m.group(2))}</div>"
                )
                continue

            ul_m = re.match(r"^[-*•]\s+(.*)$", stripped)
            if ul_m:
                if in_ol:
                    buf.append("</ol>")
                    in_ol = False
                if not in_ul:
                    buf.append("<ul style='margin:3px 0 4px 16px; padding:0;'>")
                    in_ul = True
                buf.append(f"<li style='margin:2px 0;'>{format_inline(ul_m.group(1))}</li>")
                continue

            ol_m = re.match(r"^\d+\.\s+(.*)$", stripped)
            if ol_m:
                if in_ul:
                    buf.append("</ul>")
                    in_ul = False
                if not in_ol:
                    buf.append("<ol style='margin:3px 0 4px 18px; padding:0;'>")
                    in_ol = True
                buf.append(f"<li style='margin:2px 0;'>{format_inline(ol_m.group(1))}</li>")
                continue

            close_lists()
            buf.append(f"<div style='margin:2px 0;'>{format_inline(stripped)}</div>")

        close_lists()
        out_blocks.append("".join(buf))

    return f"<div style='line-height:1.45; font-size:12.5px;'>{''.join(out_blocks)}</div>"


class _ChatInputEdit(QPlainTextEdit):
    """Compact chat composer: Enter sends, Shift+Enter inserts a newline."""

    submit_requested = Signal()

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setPlaceholderText("Ask about semaphores or command the simulation...")
        self.setFixedHeight(58)
        self.setTabChangesFocus(True)

    def keyPressEvent(self, event: QKeyEvent) -> None:  # noqa: N802
        if event.key() in (Qt.Key_Return, Qt.Key_Enter) and not (event.modifiers() & Qt.ShiftModifier):
            event.accept()
            self.submit_requested.emit()
            return
        super().keyPressEvent(event)


class _AssistantPlanWorker(QThread):
    """Runs assistant.plan_response() off the GUI thread so 60fps canvas never stutters."""

    plan_ready = Signal(object)
    plan_failed = Signal(str)

    def __init__(self, assistant: "LocalAssistant", message: str, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._assistant = assistant
        self._message = message

    def run(self) -> None:
        try:
            planned = self._assistant.plan_response(self._message)
            self.plan_ready.emit(planned)
        except Exception as exc:  # pragma: no cover - defensive UI guard
            self.plan_failed.emit(str(exc))


class _RefreshLLMWorker(QThread):
    """Non-blocking probe for local Ollama / LM Studio models."""

    refreshed = Signal(dict)

    def __init__(self, assistant: "LocalAssistant", parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._assistant = assistant

    def run(self) -> None:
        try:
            status = self._assistant.refresh_local_llm()
        except Exception:  # pragma: no cover
            status = self._assistant.status_summary()
        self.refreshed.emit(status)


class LocalLLMDialog(QDialog):
    """Local AI Inspector & Ollama Setup modal (Trained Naive Bayes + Optional Ollama)."""

    models_updated = Signal(dict)
    nb_retrained = Signal(dict)

    def __init__(
        self,
        assistant: "LocalAssistant",
        palette: ThemePalette,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._assistant = assistant
        self._palette = palette
        self._worker: _RefreshLLMWorker | None = None

        self.setWindowTitle("Local AI Model & Ollama Setup (Zero API Keys)")
        self.setMinimumWidth(480)
        self.setModal(True)
        self._build_ui()
        self._render_nb_info(_safe_model_info(self._assistant))
        self._render_status(self._assistant.status_summary())

    def _build_ui(self) -> None:
        p = self._palette
        root = QVBoxLayout(self)
        root.setContentsMargins(16, 16, 16, 16)
        root.setSpacing(12)

        hdr = QLabel("100% Local AI Engine — Trained Naive Bayes + Optional Ollama")
        hdr.setProperty("role", "title")
        root.addWidget(hdr)

        sub = QLabel(
            "This app ships with a trained Pure-Python Naive Bayes classifier (plus live simulation "
            "diagnostics and command parsing) that works completely offline. "
            "Optionally, connect local Ollama for open-weight LLM explanations."
        )
        sub.setProperty("role", "subtitle")
        sub.setWordWrap(True)
        root.addWidget(sub)

        # Trained Naive Bayes AI Model Card
        nb_card = QFrame()
        nb_card.setProperty("card", "true")
        nb_lay = QVBoxLayout(nb_card)
        nb_lay.setContentsMargins(12, 10, 12, 10)
        nb_lay.setSpacing(6)

        nb_top = QHBoxLayout()
        lbl_nb_h = QLabel("TRAINED NAIVE BAYES AI MODEL")
        lbl_nb_h.setProperty("role", "section")
        self.lbl_nb_badge = QLabel("Checking...")
        self.lbl_nb_badge.setProperty("badge", "neutral")
        nb_top.addWidget(lbl_nb_h, 1)
        nb_top.addWidget(self.lbl_nb_badge)
        nb_lay.addLayout(nb_top)

        self.lbl_nb_details = QLabel("")
        self.lbl_nb_details.setWordWrap(True)
        self.lbl_nb_details.setTextFormat(Qt.RichText)
        self.lbl_nb_details.setProperty("role", "subtitle")
        nb_lay.addWidget(self.lbl_nb_details)

        self.btn_retrain = QPushButton("Retrain Model")
        self.btn_retrain.setProperty("variant", "primary")
        self.btn_retrain.setCursor(Qt.PointingHandCursor)
        self.btn_retrain.clicked.connect(self._on_retrain)
        nb_lay.addWidget(self.btn_retrain)
        root.addWidget(nb_card)

        # Status card
        status_card = QFrame()
        status_card.setProperty("card", "true")
        s_lay = QVBoxLayout(status_card)
        s_lay.setContentsMargins(12, 10, 12, 10)
        s_lay.setSpacing(6)

        s_top = QHBoxLayout()
        lbl_st_h = QLabel("LOCAL SERVER STATUS")
        lbl_st_h.setProperty("role", "section")
        self.lbl_status_pill = QLabel("Checking...")
        self.lbl_status_pill.setProperty("badge", "neutral")
        s_top.addWidget(lbl_st_h, 1)
        s_top.addWidget(self.lbl_status_pill)
        s_lay.addLayout(s_top)

        self.lbl_models = QLabel("")
        self.lbl_models.setWordWrap(True)
        self.lbl_models.setProperty("role", "subtitle")
        s_lay.addWidget(self.lbl_models)

        self.btn_detect = QPushButton("Detect Local Models")
        self.btn_detect.setProperty("variant", "primary")
        self.btn_detect.setCursor(Qt.PointingHandCursor)
        self.btn_detect.clicked.connect(self._on_detect)
        s_lay.addWidget(self.btn_detect)
        root.addWidget(status_card)

        # Copyable 1-line setup card
        setup_card = QFrame()
        setup_card.setProperty("card", "true")
        u_lay = QVBoxLayout(setup_card)
        u_lay.setContentsMargins(12, 10, 12, 10)
        u_lay.setSpacing(6)

        lbl_u = QLabel("OPTIONAL 1-LINE OLLAMA UPGRADE")
        lbl_u.setProperty("role", "section")
        u_lay.addWidget(lbl_u)

        lbl_u_desc = QLabel(
            "Install Ollama from ollama.com, then run this single command in your terminal:"
        )
        lbl_u_desc.setProperty("role", "subtitle")
        lbl_u_desc.setWordWrap(True)
        u_lay.addWidget(lbl_u_desc)

        cmd_row = QHBoxLayout()
        cmd_row.setSpacing(6)
        self.lbl_cmd = QLabel("ollama pull qwen2.5:1.5b")
        self.lbl_cmd.setStyleSheet(
            f"font-family: {FONT_MONO}; font-size: 12px; padding: 6px 10px; "
            f"background: {p.bg_card_elevated}; border: 1px solid {p.border}; border-radius: 6px;"
        )
        self.lbl_cmd.setTextInteractionFlags(Qt.TextSelectableByMouse)
        self.btn_copy = QPushButton("Copy")
        self.btn_copy.setCursor(Qt.PointingHandCursor)
        self.btn_copy.clicked.connect(self._on_copy_cmd)
        cmd_row.addWidget(self.lbl_cmd, 1)
        cmd_row.addWidget(self.btn_copy)
        u_lay.addLayout(cmd_row)

        root.addWidget(setup_card)

        footer = QHBoxLayout()
        footer.addStretch(1)
        btn_close = QPushButton("Done")
        btn_close.setCursor(Qt.PointingHandCursor)
        btn_close.clicked.connect(self.accept)
        footer.addWidget(btn_close)
        root.addLayout(footer)

    def _render_nb_info(self, info: dict[str, Any]) -> None:
        trained = bool(info.get("trained", False))
        dataset_size = info.get("dataset_size", 0)
        num_intents = info.get("num_intents", 0)
        vocab_size = info.get("vocab_size", 0)
        train_acc = _format_pct(info.get("train_accuracy"))
        test_acc = _format_pct(info.get("test_accuracy"))
        last_pred = _format_last_prediction(info.get("last_prediction"))
        model_path = html.escape(str(info.get("model_path") or "model/nb_model.json"))

        if trained:
            self.lbl_nb_badge.setText("● Trained")
            self.lbl_nb_badge.setProperty("badge", "green")
        else:
            self.lbl_nb_badge.setText("● Not Trained")
            self.lbl_nb_badge.setProperty("badge", "yellow")
        self.lbl_nb_badge.style().unpolish(self.lbl_nb_badge)
        self.lbl_nb_badge.style().polish(self.lbl_nb_badge)

        self.lbl_nb_details.setText(
            f"<div style='font-family:{FONT_MONO}; font-size:11px; line-height:1.48;'>"
            f"<b>Dataset Size:</b> {dataset_size} examples ({num_intents} intents)<br/>"
            f"<b>Test Accuracy:</b> {test_acc} (Train: {train_acc})<br/>"
            f"<b>Vocab Size:</b> {vocab_size} tokens<br/>"
            f"<b>Last Intent / Confidence:</b> {html.escape(last_pred)}<br/>"
            f"<b>Artifact:</b> {model_path}"
            f"</div>"
        )

    def _on_retrain(self) -> None:
        retrain_fn = getattr(self._assistant, "retrain_model", None)
        if not callable(retrain_fn):
            return
        self.btn_retrain.setEnabled(False)
        self.btn_retrain.setText("Retraining...")
        try:
            info = retrain_fn()
            if not isinstance(info, dict):
                info = _safe_model_info(self._assistant)
            self._render_nb_info(info)
            self.nb_retrained.emit(info)
        finally:
            self.btn_retrain.setEnabled(True)
            self.btn_retrain.setText("Retrain Model")

    def _render_status(self, status: dict) -> None:
        avail = bool(status.get("available", False))
        provider = status.get("provider", "Ollama")
        models = status.get("models") or []
        if avail and models:
            self.lbl_status_pill.setText(f"● {provider} Connected")
            self.lbl_status_pill.setProperty("badge", "green")
            self.lbl_models.setText("Detected local models: " + ", ".join(models))
        else:
            self.lbl_status_pill.setText("● Built-in Offline Engine Active")
            self.lbl_status_pill.setProperty("badge", "accent")
            self.lbl_models.setText(
                "No running Ollama server detected on http://127.0.0.1:11434. "
                "Using Built-in Local Concurrency Engine (full Q&A + live diagnostics + commands)."
            )
        self.lbl_status_pill.style().unpolish(self.lbl_status_pill)
        self.lbl_status_pill.style().polish(self.lbl_status_pill)

    def _on_detect(self) -> None:
        if self._worker is not None and self._worker.isRunning():
            return
        self.btn_detect.setEnabled(False)
        self.btn_detect.setText("Scanning localhost:11434...")
        self._worker = _RefreshLLMWorker(self._assistant, self)
        self._worker.refreshed.connect(self._on_refreshed)
        self._worker.start()

    def _on_refreshed(self, status: dict) -> None:
        self.btn_detect.setEnabled(True)
        self.btn_detect.setText("Detect Local Models")
        self._render_status(status)
        self.models_updated.emit(status)

    def _on_copy_cmd(self) -> None:
        QApplication.clipboard().setText("ollama pull qwen2.5:1.5b")
        self.btn_copy.setText("Copied!")
        QTimer.singleShot(1400, lambda: self.btn_copy.setText("Copy"))

    def closeEvent(self, event) -> None:  # noqa: N802
        if self._worker is not None and self._worker.isRunning():
            self._worker.wait(1500)
        super().closeEvent(event)


class _MessageCard(QFrame):
    """Single styled chat turn card with optional Executed Action Chips."""

    def __init__(
        self,
        role: str,
        raw_text: str,
        palette: ThemePalette,
        backend_label: str = "",
        actions: list | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._role = role
        self._raw_text = raw_text
        self._backend_label = backend_label
        self._actions = list(actions or [])
        self._palette = palette

        self._body_label = QLabel()
        self._body_label.setTextFormat(Qt.RichText)
        self._body_label.setWordWrap(True)
        self._body_label.setTextInteractionFlags(Qt.TextSelectableByMouse)
        self._body_label.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Preferred)

        self._header_label = QLabel()
        self._chip_labels: list[tuple[QLabel, bool]] = []

        self._build_ui()
        self.apply_theme(palette)

    def _build_ui(self) -> None:
        lay = QVBoxLayout(self)
        lay.setContentsMargins(11, 9, 11, 9)
        lay.setSpacing(6)

        hdr_row = QHBoxLayout()
        hdr_row.setContentsMargins(0, 0, 0, 0)
        hdr_row.setSpacing(6)
        sender = "You" if self._role == "user" else "Concurrency Assistant"
        self._header_label.setText(sender)
        hdr_row.addWidget(self._header_label)
        hdr_row.addStretch(1)

        if self._role == "assistant" and self._backend_label:
            self._backend_pill = QLabel(self._backend_label)
            self._backend_pill.setProperty("role", "muted")
            hdr_row.addWidget(self._backend_pill)
        else:
            self._backend_pill = None

        lay.addLayout(hdr_row)
        lay.addWidget(self._body_label)

        if self._actions:
            chips_wrap = QWidget()
            flow = FlowLayout(chips_wrap, margin=0, h_spacing=5, v_spacing=5)
            for res in self._actions:
                ok = bool(getattr(res, "ok", True))
                summary = str(getattr(res, "summary", "")).strip()
                if not summary:
                    continue
                prefix = "✓" if ok else "!"
                chip = QLabel(f"{prefix}  {summary}")
                chip.setProperty("badge", "green" if ok else "yellow")
                flow.addWidget(chip)
                self._chip_labels.append((chip, ok))
            lay.addWidget(chips_wrap)

    def apply_theme(self, palette: ThemePalette) -> None:
        self._palette = palette
        p = palette
        if self._role == "user":
            self.setStyleSheet(
                f"_MessageCard {{ background-color: {p.accent_soft}; "
                f"border: 1px solid {p.border}; border-radius: 10px; }}"
            )
            self._header_label.setStyleSheet(
                f"font-size: 11px; font-weight: 700; color: {p.accent_text};"
            )
            self._body_label.setText(
                f"<div style='font-size:12.5px; line-height:1.42; color:{p.text_primary};'>"
                f"{html.escape(self._raw_text).replace(chr(10), '<br/>')}</div>"
            )
        else:
            self.setStyleSheet(
                f"_MessageCard {{ background-color: {p.bg_card}; "
                f"border: 1px solid {p.border}; border-radius: 10px; }}"
            )
            self._header_label.setStyleSheet(
                f"font-size: 11px; font-weight: 700; color: {p.text_secondary};"
            )
            self._body_label.setText(_markdown_to_html(self._raw_text, p))


class ChatPanel(QFrame):
    """Left AI Assistant sidebar with rich feed, action chips, prompt pills, and async execution."""

    actions_applied = Signal()

    def __init__(self, assistant: "LocalAssistant", parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("LeftChatPanel")
        self.setMinimumWidth(270)
        self._assistant = assistant
        self._palette: ThemePalette = LIGHT_THEME
        self._cards: list[_MessageCard] = []
        self._last_action_chips: list[str] = []
        self._worker: _AssistantPlanWorker | None = None
        self._refresh_worker: _RefreshLLMWorker | None = None
        self._thinking_card: QFrame | None = None
        self._pending_scroll_bottom: bool = False

        self._build_ui()
        self.apply_theme(LIGHT_THEME)
        self._sync_status_ui(self._assistant.status_summary())
        self._sync_nb_readout()
        self._add_welcome_message()

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(12, 11, 12, 11)
        root.setSpacing(8)

        # ---- Header ----
        title_row = QHBoxLayout()
        title_row.setContentsMargins(0, 0, 0, 0)
        title_row.setSpacing(6)

        lbl_title = QLabel("Concurrency Assistant")
        lbl_title.setProperty("role", "title")
        title_row.addWidget(lbl_title, 1)

        self.btn_local_llm = QPushButton("Local LLM")
        self.btn_local_llm.setProperty("variant", "ghost")
        self.btn_local_llm.setToolTip("Inspect local Ollama status or copy 1-line setup command")
        self.btn_local_llm.setCursor(Qt.PointingHandCursor)
        self.btn_local_llm.clicked.connect(self._open_local_llm_dialog)
        title_row.addWidget(self.btn_local_llm)
        root.addLayout(title_row)

        # Status pill + model dropdown row
        status_row = QHBoxLayout()
        status_row.setContentsMargins(0, 0, 0, 0)
        status_row.setSpacing(6)

        self.lbl_ai_status = QLabel("● Local Engine (Offline Ready)")
        self.lbl_ai_status.setProperty("badge", "green")
        self.lbl_ai_status.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        status_row.addWidget(self.lbl_ai_status, 1)

        self.combo_model = QComboBox()
        self.combo_model.setToolTip("Select local AI backend (zero API keys)")
        self.combo_model.setMinimumWidth(116)
        self.combo_model.setMaximumWidth(155)
        self.combo_model.currentIndexChanged.connect(self._on_model_changed)
        status_row.addWidget(self.combo_model)
        root.addLayout(status_row)

        self.lbl_nb_readout = QLabel("Naive Bayes: ready")
        self.lbl_nb_readout.setProperty("role", "muted")
        self.lbl_nb_readout.setStyleSheet(f"font-family: {FONT_MONO}; font-size: 10.5px;")
        root.addWidget(self.lbl_nb_readout)

        div_top = QFrame()
        div_top.setProperty("divider", "horizontal")
        root.addWidget(div_top)

        # ---- Scrollable Conversation Feed ----
        self.scroll = QScrollArea()
        self.scroll.setWidgetResizable(True)
        self.scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)

        self.feed_widget = QWidget()
        self.feed_layout = QVBoxLayout(self.feed_widget)
        self.feed_layout.setContentsMargins(0, 4, 4, 6)
        self.feed_layout.setSpacing(8)
        self.feed_layout.addStretch(1)

        self.scroll.setWidget(self.feed_widget)
        vbar = self.scroll.verticalScrollBar()
        vbar.rangeChanged.connect(self._on_scroll_range_changed)
        vbar.sliderPressed.connect(self._on_user_scrolled)
        root.addWidget(self.scroll, 1)

        # ---- Quick Contextual Prompt Chips ----
        chips_header = QLabel("QUICK PROMPTS")
        chips_header.setProperty("role", "section")
        root.addWidget(chips_header)

        chips_container = QWidget()
        chips_flow = FlowLayout(chips_container, margin=0, h_spacing=5, v_spacing=5)
        for label, prompt in QUICK_PROMPTS:
            btn = QPushButton(label)
            btn.setProperty("variant", "chip")
            btn.setCursor(Qt.PointingHandCursor)
            btn.setToolTip(prompt)
            btn.clicked.connect(lambda _checked=False, p_text=prompt: self.send_message(p_text))
            chips_flow.addWidget(btn)
        root.addWidget(chips_container)

        # ---- Bottom Composer ----
        composer = QFrame()
        composer.setProperty("card", "true")
        comp_lay = QVBoxLayout(composer)
        comp_lay.setContentsMargins(7, 7, 7, 7)
        comp_lay.setSpacing(6)

        self.input_edit = _ChatInputEdit()
        self.input_edit.setStyleSheet("border: none; padding: 2px 4px; background: transparent;")
        self.input_edit.submit_requested.connect(self._on_send_clicked)
        comp_lay.addWidget(self.input_edit)

        btn_row = QHBoxLayout()
        btn_row.setContentsMargins(2, 0, 2, 0)
        btn_row.setSpacing(6)

        self.btn_clear = QPushButton("Clear")
        self.btn_clear.setProperty("variant", "ghost")
        self.btn_clear.setCursor(Qt.PointingHandCursor)
        self.btn_clear.setToolTip("Clear conversation history")
        self.btn_clear.clicked.connect(self.clear_chat)

        hint_lbl = QLabel("Enter to send")
        hint_lbl.setProperty("role", "muted")

        self.btn_send = QPushButton("Send")
        self.btn_send.setProperty("variant", "primary")
        self.btn_send.setCursor(Qt.PointingHandCursor)
        self.btn_send.clicked.connect(self._on_send_clicked)

        btn_row.addWidget(self.btn_clear)
        btn_row.addWidget(hint_lbl)
        btn_row.addStretch(1)
        btn_row.addWidget(self.btn_send)
        comp_lay.addLayout(btn_row)

        root.addWidget(composer)

    # ---------------- Public API ----------------
    def apply_theme(self, palette: ThemePalette) -> None:
        self._palette = palette
        for card in self._cards:
            card.apply_theme(palette)

    def is_busy(self) -> bool:
        return self._worker is not None and self._worker.isRunning()

    def message_count(self) -> int:
        return len(self._cards)

    def last_action_chips(self) -> list[str]:
        return list(self._last_action_chips)

    def send_message(self, text: str) -> None:
        """Send a user prompt asynchronously (plans on QThread, applies on main thread)."""
        cleaned = (text or "").strip()
        if not cleaned or self.is_busy():
            return

        self._append_card(role="user", text=cleaned)
        self._show_thinking()
        self._set_input_enabled(False)

        self._worker = _AssistantPlanWorker(self._assistant, cleaned, self)
        self._worker.plan_ready.connect(self._on_plan_ready)
        self._worker.plan_failed.connect(self._on_plan_failed)
        self._worker.start()

    def send_message_sync(self, text: str) -> "AssistantReply | None":
        """Synchronous helper useful for deterministic scripts or headless tests."""
        cleaned = (text or "").strip()
        if not cleaned:
            return None
        self._append_card(role="user", text=cleaned)
        planned = self._assistant.plan_response(cleaned)
        reply = self._assistant.apply_planned_response(planned)
        self._render_reply(reply, planned=planned)
        self.actions_applied.emit()
        return reply

    def clear_chat(self) -> None:
        self._assistant.clear_history()
        self._hide_thinking()
        for card in self._cards:
            card.setParent(None)
            card.deleteLater()
        self._cards.clear()
        self._last_action_chips.clear()
        self._add_welcome_message()

    def shutdown(self) -> None:
        """Gracefully wait for any active local worker thread before window close."""
        if self._worker is not None and self._worker.isRunning():
            self._worker.wait(2000)
        if self._refresh_worker is not None and self._refresh_worker.isRunning():
            self._refresh_worker.wait(1500)

    # ---------------- Internal Handlers ----------------
    def _add_welcome_message(self) -> None:
        welcome = (
            "Ask me anything about **Running (Green) / Ready (Yellow) / Blocked (Red)** thread states, "
            "**semaphores, mutex locks, deadlocks, or this simulation**, or command the visualizer directly:\n"
            "- *\"Slow down producers and speed up consumers\"*\n"
            "- *\"Zoom in on the buffer\"* or *\"Focus on P1\"*\n"
            "- *\"Rewind 5 steps\"* or *\"Show deadlock demo\"*\n"
            "- *\"Why is P2 blocked right now?\"*\n\n"
            "Powered by the built-in **Trained Naive Bayes AI** (with optional local **Ollama** via *Local LLM*)."
        )
        self._append_card(role="assistant", text=welcome, backend_label="Local NB Ready")

    def _on_send_clicked(self) -> None:
        text = self.input_edit.toPlainText().strip()
        if not text or self.is_busy():
            return
        self.input_edit.clear()
        self.send_message(text)

    def _on_plan_ready(self, planned: "PlannedResponse") -> None:
        self._hide_thinking()
        self._set_input_enabled(True)
        try:
            reply = self._assistant.apply_planned_response(planned)
            self._render_reply(reply, planned=planned)
            self.actions_applied.emit()
        except Exception as exc:  # pragma: no cover - defensive UI guard
            self._append_card(
                role="assistant",
                text=f"Encountered an error applying actions: `{exc}`",
                backend_label="Error",
            )

    def _on_plan_failed(self, err_msg: str) -> None:
        self._hide_thinking()
        self._set_input_enabled(True)
        self._append_card(
            role="assistant",
            text=f"Local assistant error: `{err_msg}`",
            backend_label="Fallback",
        )

    def _render_reply(self, reply: "AssistantReply", planned: "PlannedResponse | None" = None) -> None:
        executed = list(getattr(reply, "actions_executed", []) or [])
        self._last_action_chips = [
            str(getattr(r, "summary", "")) for r in executed if getattr(r, "summary", "")
        ]
        backend = str(getattr(reply, "backend_used", "Local Engine"))
        confidence = getattr(reply, "confidence", None)
        if confidence is None and planned is not None:
            confidence = getattr(planned, "confidence", None)
        if confidence is not None and "ollama" not in backend.lower() and "local llm" not in backend.lower():
            try:
                c_val = float(confidence)
                pct = c_val * 100.0 if 0.0 <= c_val <= 1.0 else c_val
                backend = f"Local NB ({pct:.0f}%)"
            except (TypeError, ValueError):
                pass
        self._append_card(
            role="assistant",
            text=str(getattr(reply, "text", "")),
            backend_label=backend,
            actions=executed,
        )
        self._sync_nb_readout()

    def _append_card(
        self,
        role: str,
        text: str,
        backend_label: str = "",
        actions: list | None = None,
    ) -> None:
        card = _MessageCard(
            role=role,
            raw_text=text,
            palette=self._palette,
            backend_label=backend_label,
            actions=actions,
        )
        # Insert just above the trailing stretch
        insert_idx = max(0, self.feed_layout.count() - 1)
        self.feed_layout.insertWidget(insert_idx, card)
        self._cards.append(card)
        self._request_scroll_to_bottom()

    def _show_thinking(self) -> None:
        self._hide_thinking()
        frame = QFrame()
        frame.setProperty("elevated", "true")
        lay = QHBoxLayout(frame)
        lay.setContentsMargins(10, 7, 10, 7)
        lbl = QLabel("●  Thinking locally...")
        lbl.setProperty("role", "subtitle")
        lay.addWidget(lbl)
        insert_idx = max(0, self.feed_layout.count() - 1)
        self.feed_layout.insertWidget(insert_idx, frame)
        self._thinking_card = frame
        self._request_scroll_to_bottom()

    def _hide_thinking(self) -> None:
        if self._thinking_card is not None:
            self._thinking_card.setParent(None)
            self._thinking_card.deleteLater()
            self._thinking_card = None

    def _set_input_enabled(self, enabled: bool) -> None:
        self.btn_send.setEnabled(enabled)
        self.input_edit.setReadOnly(not enabled)

    def _request_scroll_to_bottom(self) -> None:
        self._pending_scroll_bottom = True
        self.feed_layout.activate()
        self.feed_widget.adjustSize()
        self._scroll_to_bottom()
        QTimer.singleShot(0, self._scroll_to_bottom)
        QTimer.singleShot(35, self._scroll_to_bottom)

    def _on_scroll_range_changed(self, _minimum: int, maximum: int) -> None:
        if self._pending_scroll_bottom:
            self.scroll.verticalScrollBar().setValue(maximum)

    def _on_user_scrolled(self) -> None:
        self._pending_scroll_bottom = False

    def _scroll_to_bottom(self) -> None:
        bar = self.scroll.verticalScrollBar()
        bar.setValue(bar.maximum())

    def _sync_status_ui(self, status: dict) -> None:
        mode_label = str(status.get("mode_label") or "Local Engine (Offline Ready)")
        avail = bool(status.get("available", False))
        models: list[str] = list(status.get("models") or [])
        selected = status.get("selected_model")

        self.lbl_ai_status.setText(f"● {mode_label}")
        self.lbl_ai_status.setProperty("badge", "green")
        self.lbl_ai_status.style().unpolish(self.lbl_ai_status)
        self.lbl_ai_status.style().polish(self.lbl_ai_status)

        self.combo_model.blockSignals(True)
        self.combo_model.clear()
        self.combo_model.addItem("Auto", "auto")
        self.combo_model.addItem("Offline Engine", "offline")
        for m in models:
            self.combo_model.addItem(m, m)

        # Select matching entry
        pref = str(status.get("preference") or "auto")
        if pref in ("offline", "none"):
            target_data = "offline"
        elif pref == "auto":
            target_data = "auto"
        elif avail and selected in models:
            target_data = selected
        else:
            target_data = "auto"
        idx = self.combo_model.findData(target_data)
        self.combo_model.setCurrentIndex(idx if idx >= 0 else 0)
        self.combo_model.blockSignals(False)

    def _on_model_changed(self, index: int) -> None:
        if index < 0:
            return
        data = self.combo_model.itemData(index)
        if data == "offline":
            self._assistant.set_model("offline")
        elif data == "auto":
            self._assistant.set_model("auto")
        elif isinstance(data, str):
            self._assistant.set_model(data)
        self._sync_status_ui(self._assistant.status_summary())

    def _sync_nb_readout(self, info: dict[str, Any] | None = None) -> None:
        data = info if info is not None else _safe_model_info(self._assistant)
        if not data:
            self.lbl_nb_readout.setText("Trained NB Model: active")
            return
        if not data.get("trained", False):
            self.lbl_nb_readout.setText("NB Model: not trained (run train_ai.py or Local LLM → Retrain)")
            return
        ds = data.get("dataset_size", 0)
        acc = _format_pct(data.get("test_accuracy"))
        last_pred = data.get("last_prediction")
        if last_pred:
            self.lbl_nb_readout.setText(f"NB ({ds} ex • {acc}) • {_format_last_prediction(last_pred)}")
        else:
            self.lbl_nb_readout.setText(f"NB Model: {ds} samples • {acc} test acc")

    def _open_local_llm_dialog(self) -> None:
        dlg = LocalLLMDialog(self._assistant, self._palette, self)
        dlg.models_updated.connect(self._sync_status_ui)
        dlg.nb_retrained.connect(self._sync_nb_readout)
        dlg.exec()
        self._sync_status_ui(self._assistant.status_summary())
        self._sync_nb_readout()
