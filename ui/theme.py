"""Precision Engineering Studio theme system (Warm Academic Light & Studio Dark)."""

from __future__ import annotations

from dataclasses import dataclass

FONT_SANS = '"Segoe UI Variable Text", "Segoe UI", "Inter", system-ui, sans-serif'
FONT_DISPLAY = '"Segoe UI Variable Display", "Segoe UI", "Inter", system-ui, sans-serif'
FONT_MONO = '"Cascadia Code", "JetBrains Mono", "Consolas", monospace'


@dataclass(frozen=True)
class ThemePalette:
    """Immutable color tokens shared across the studio shell and interactive canvas."""

    name: str
    bg_app: str
    bg_panel: str
    bg_card: str
    bg_card_elevated: str
    bg_canvas: str
    canvas_grid: str
    border: str
    border_strong: str
    text_primary: str
    text_secondary: str
    text_muted: str
    accent: str
    accent_soft: str
    accent_text: str
    green_fg: str
    green_bg: str
    green_border: str
    yellow_fg: str
    yellow_bg: str
    yellow_border: str
    red_fg: str
    red_bg: str
    red_border: str
    slot_empty_bg: str
    slot_filled_bg: str
    cs_bg: str
    cs_border: str
    item_colors: tuple[str, str, str, str, str, str]


LIGHT_THEME = ThemePalette(
    name="light",
    bg_app="#F6F5F0",
    bg_panel="#FBFAF7",
    bg_card="#FFFFFF",
    bg_card_elevated="#F1EFE7",
    bg_canvas="#F4F2EC",
    canvas_grid="#E2DFD5",
    border="#DFDDD4",
    border_strong="#C6C2B5",
    text_primary="#181C22",
    text_secondary="#57606F",
    text_muted="#858D9A",
    accent="#2563EB",
    accent_soft="#EBF2FE",
    accent_text="#1D4ED8",
    green_fg="#15803D",
    green_bg="#E8F7EE",
    green_border="#86DCA6",
    yellow_fg="#B45309",
    yellow_bg="#FEF3DC",
    yellow_border="#F3C56D",
    red_fg="#C92A2A",
    red_bg="#FDECEC",
    red_border="#F2A4A4",
    slot_empty_bg="#ECEAE2",
    slot_filled_bg="#FFFFFF",
    cs_bg="#EEF4FF",
    cs_border="#93B4F8",
    item_colors=(
        "#2563EB",
        "#0D9488",
        "#D97706",
        "#7C3AED",
        "#DB2777",
        "#0284C7",
    ),
)

DARK_THEME = ThemePalette(
    name="dark",
    bg_app="#111318",
    bg_panel="#171A21",
    bg_card="#1E222B",
    bg_card_elevated="#262B36",
    bg_canvas="#12151C",
    canvas_grid="#202532",
    border="#2B303C",
    border_strong="#40485A",
    text_primary="#EDF0F4",
    text_secondary="#9AA4B5",
    text_muted="#697386",
    accent="#3B82F6",
    accent_soft="#1A2B49",
    accent_text="#93C5FD",
    green_fg="#4ADE80",
    green_bg="#122B1F",
    green_border="#226040",
    yellow_fg="#FBBF24",
    yellow_bg="#2D2310",
    yellow_border="#6E5118",
    red_fg="#F87171",
    red_bg="#32161A",
    red_border="#7C2730",
    slot_empty_bg="#181C24",
    slot_filled_bg="#232834",
    cs_bg="#162134",
    cs_border="#36578F",
    item_colors=(
        "#60A5FA",
        "#2DD4BF",
        "#FBBF24",
        "#A78BFA",
        "#F472B6",
        "#38BDF8",
    ),
)


def get_palette(mode: str) -> ThemePalette:
    """Return the requested theme palette ('light' or 'dark')."""
    normalized = (mode or "light").strip().lower()
    if normalized in ("dark", "studio-dark", "studio_dark", "night"):
        return DARK_THEME
    return LIGHT_THEME


def build_stylesheet(palette: ThemePalette) -> str:
    """Build a crisp, cohesive Qt stylesheet for the Precision Engineering Studio."""
    p = palette
    is_dark = p.name == "dark"
    accent_hover = "#1D4ED8" if not is_dark else "#2563EB"
    accent_pressed = "#1E40AF" if not is_dark else "#1D4ED8"
    btn_hover_bg = "#EBE8DF" if not is_dark else "#2C3240"
    btn_pressed_bg = "#E1DDD2" if not is_dark else "#343B4B"
    scrollbar_handle = "#C9C5B9" if not is_dark else "#353C4C"
    scrollbar_hover = "#AEA99B" if not is_dark else "#485166"
    selection_bg = p.accent_soft

    return f"""
    /* ===== Global Base ===== */
    QMainWindow, QDialog {{
        background-color: {p.bg_app};
        color: {p.text_primary};
        font-family: {FONT_SANS};
        font-size: 13px;
    }}

    QWidget {{
        color: {p.text_primary};
        font-family: {FONT_SANS};
        font-size: 13px;
    }}

    QLabel {{
        background: transparent;
        color: {p.text_primary};
    }}

    QLabel[role="title"] {{
        font-family: {FONT_DISPLAY};
        font-size: 14px;
        font-weight: 700;
        color: {p.text_primary};
    }}

    QLabel[role="subtitle"] {{
        font-size: 12px;
        color: {p.text_secondary};
    }}

    QLabel[role="muted"] {{
        font-size: 11px;
        color: {p.text_muted};
    }}

    QLabel[role="section"] {{
        font-size: 11px;
        font-weight: 700;
        letter-spacing: 0.6px;
        color: {p.text_muted};
        text-transform: uppercase;
    }}

    QLabel[role="mono"] {{
        font-family: {FONT_MONO};
        font-size: 12px;
    }}

    /* ===== Tooltips ===== */
    QToolTip {{
        background-color: {p.bg_card};
        color: {p.text_primary};
        border: 1px solid {p.border_strong};
        border-radius: 6px;
        padding: 5px 8px;
        font-size: 12px;
    }}

    /* ===== Structural Surfaces ===== */
    QFrame#TopStudioBar {{
        background-color: {p.bg_panel};
        border-bottom: 1px solid {p.border};
    }}

    QFrame#LeftChatPanel {{
        background-color: {p.bg_panel};
        border-right: 1px solid {p.border};
    }}

    QFrame#InspectorPanel {{
        background-color: {p.bg_panel};
        border-left: 1px solid {p.border};
    }}

    QFrame#TransportBar {{
        background-color: {p.bg_panel};
        border-top: 1px solid {p.border};
    }}

    QFrame[card="true"] {{
        background-color: {p.bg_card};
        border: 1px solid {p.border};
        border-radius: 10px;
    }}

    QFrame[elevated="true"] {{
        background-color: {p.bg_card_elevated};
        border: 1px solid {p.border};
        border-radius: 8px;
    }}

    QFrame[pill="true"] {{
        background-color: {p.bg_card};
        border: 1px solid {p.border};
        border-radius: 9px;
    }}

    QFrame[divider="vertical"] {{
        background-color: {p.border};
        max-width: 1px;
        min-width: 1px;
    }}

    QFrame[divider="horizontal"] {{
        background-color: {p.border};
        max-height: 1px;
        min-height: 1px;
    }}

    /* ===== Splitters ===== */
    QSplitter::handle {{
        background-color: transparent;
    }}

    QSplitter::handle:horizontal {{
        width: 5px;
    }}

    QSplitter::handle:horizontal:hover {{
        background-color: {p.accent_soft};
    }}

    /* ===== Buttons ===== */
    QPushButton, QToolButton {{
        background-color: {p.bg_card};
        color: {p.text_primary};
        border: 1px solid {p.border};
        border-radius: 7px;
        padding: 5px 10px;
        font-weight: 500;
        min-height: 18px;
    }}

    QPushButton:hover, QToolButton:hover {{
        background-color: {btn_hover_bg};
        border-color: {p.border_strong};
    }}

    QPushButton:pressed, QToolButton:pressed {{
        background-color: {btn_pressed_bg};
    }}

    QPushButton:disabled, QToolButton:disabled {{
        color: {p.text_muted};
        background-color: {p.bg_card_elevated};
        border-color: {p.border};
    }}

    QPushButton[variant="primary"] {{
        background-color: {p.accent};
        color: #FFFFFF;
        border: 1px solid {p.accent};
        font-weight: 600;
    }}

    QPushButton[variant="primary"]:hover {{
        background-color: {accent_hover};
        border-color: {accent_hover};
    }}

    QPushButton[variant="primary"]:pressed {{
        background-color: {accent_pressed};
        border-color: {accent_pressed};
    }}

    QPushButton[variant="primary"]:disabled {{
        background-color: {p.border_strong};
        border-color: {p.border_strong};
        color: {p.bg_card};
    }}

    QPushButton[variant="soft"] {{
        background-color: {p.accent_soft};
        color: {p.accent_text};
        border: 1px solid transparent;
        font-weight: 600;
    }}

    QPushButton[variant="soft"]:hover {{
        border-color: {p.accent};
    }}

    QPushButton[variant="ghost"], QToolButton[variant="ghost"] {{
        background-color: transparent;
        border: 1px solid transparent;
        color: {p.text_secondary};
    }}

    QPushButton[variant="ghost"]:hover, QToolButton[variant="ghost"]:hover {{
        background-color: {p.bg_card_elevated};
        color: {p.text_primary};
        border-color: {p.border};
    }}

    QPushButton[variant="chip"] {{
        background-color: {p.bg_card};
        color: {p.text_secondary};
        border: 1px solid {p.border};
        border-radius: 13px;
        padding: 4px 10px;
        font-size: 11.5px;
        font-weight: 500;
    }}

    QPushButton[variant="chip"]:hover {{
        background-color: {p.accent_soft};
        color: {p.accent_text};
        border-color: {p.accent};
    }}

    QPushButton[variant="stepper"] {{
        background-color: transparent;
        border: none;
        border-radius: 5px;
        padding: 0px;
        min-width: 22px;
        max-width: 22px;
        min-height: 22px;
        max-height: 22px;
        font-weight: 700;
        color: {p.text_secondary};
    }}

    QPushButton[variant="stepper"]:hover {{
        background-color: {p.bg_card_elevated};
        color: {p.text_primary};
    }}

    QPushButton[variant="stepper"]:disabled {{
        background-color: transparent;
        color: {p.text_muted};
    }}

    QPushButton[variant="transport"] {{
        background-color: {p.bg_card};
        border: 1px solid {p.border};
        border-radius: 8px;
        padding: 4px 8px;
        min-width: 30px;
        min-height: 26px;
        font-size: 13px;
        font-weight: 600;
        color: {p.text_primary};
    }}

    QPushButton[variant="transport"]:hover {{
        background-color: {btn_hover_bg};
        border-color: {p.border_strong};
    }}

    QPushButton[variant="transport_primary"] {{
        background-color: {p.accent};
        border: 1px solid {p.accent};
        border-radius: 8px;
        padding: 4px 12px;
        min-width: 78px;
        min-height: 26px;
        font-size: 12.5px;
        font-weight: 600;
        color: #FFFFFF;
    }}

    QPushButton[variant="transport_primary"]:hover {{
        background-color: {accent_hover};
        border-color: {accent_hover};
    }}

    QPushButton[variant="speed_pill"] {{
        background-color: transparent;
        border: 1px solid transparent;
        border-radius: 6px;
        padding: 3px 7px;
        font-family: {FONT_MONO};
        font-size: 11.5px;
        font-weight: 600;
        color: {p.text_secondary};
        min-height: 18px;
    }}

    QPushButton[variant="speed_pill"]:hover {{
        background-color: {p.bg_card_elevated};
        color: {p.text_primary};
    }}

    QPushButton[variant="speed_pill"][active="true"] {{
        background-color: {p.accent_soft};
        color: {p.accent_text};
        border: 1px solid {p.accent};
    }}

    QPushButton:checked {{
        background-color: {p.accent_soft};
        color: {p.accent_text};
        border-color: {p.accent};
    }}

    /* ===== ComboBox ===== */
    QComboBox {{
        background-color: {p.bg_card};
        color: {p.text_primary};
        border: 1px solid {p.border};
        border-radius: 7px;
        padding: 5px 26px 5px 10px;
        min-height: 20px;
        font-weight: 500;
    }}

    QComboBox:hover {{
        border-color: {p.border_strong};
    }}

    QComboBox:focus {{
        border-color: {p.accent};
    }}

    QComboBox::drop-down {{
        subcontrol-origin: padding;
        subcontrol-position: top right;
        width: 22px;
        border: none;
    }}

    QComboBox::down-arrow {{
        width: 8px;
        height: 8px;
    }}

    QComboBox QAbstractItemView {{
        background-color: {p.bg_card};
        color: {p.text_primary};
        border: 1px solid {p.border_strong};
        border-radius: 8px;
        padding: 4px;
        outline: 0;
        selection-background-color: {selection_bg};
        selection-color: {p.accent_text};
    }}

    /* ===== Text Inputs & SpinBoxes ===== */
    QLineEdit, QPlainTextEdit, QTextEdit, QSpinBox {{
        background-color: {p.bg_card};
        color: {p.text_primary};
        border: 1px solid {p.border};
        border-radius: 8px;
        padding: 5px 9px;
        selection-background-color: {p.accent};
        selection-color: #FFFFFF;
    }}

    QLineEdit:focus, QPlainTextEdit:focus, QTextEdit:focus, QSpinBox:focus {{
        border-color: {p.accent};
    }}

    QSpinBox::up-button, QSpinBox::down-button {{
        background-color: {p.bg_card_elevated};
        border: none;
        width: 18px;
    }}

    QSpinBox::up-button:hover, QSpinBox::down-button:hover {{
        background-color: {btn_hover_bg};
    }}

    /* ===== Sliders ===== */
    QSlider::groove:horizontal {{
        height: 5px;
        background: {p.bg_card_elevated};
        border: 1px solid {p.border};
        border-radius: 3px;
    }}

    QSlider::sub-page:horizontal {{
        background: {p.accent};
        border-radius: 3px;
    }}

    QSlider::handle:horizontal {{
        background: {p.bg_card};
        border: 2px solid {p.accent};
        width: 13px;
        height: 13px;
        margin: -5px 0;
        border-radius: 7px;
    }}

    QSlider::handle:horizontal:hover {{
        background: {p.accent};
    }}

    /* ===== Tabs ===== */
    QTabWidget::pane {{
        border: none;
        background-color: transparent;
    }}

    QTabBar {{
        background-color: {p.bg_card_elevated};
        border-radius: 8px;
    }}

    QTabBar::tab {{
        background-color: transparent;
        color: {p.text_secondary};
        border: 1px solid transparent;
        border-radius: 7px;
        padding: 6px 10px;
        margin: 2px;
        font-size: 12px;
        font-weight: 600;
    }}

    QTabBar::tab:hover {{
        color: {p.text_primary};
    }}

    QTabBar::tab:selected {{
        background-color: {p.bg_card};
        color: {p.text_primary};
        border: 1px solid {p.border};
    }}

    /* ===== Scroll Areas & Scrollbars ===== */
    QScrollArea {{
        border: none;
        background: transparent;
    }}

    QScrollArea > QWidget > QWidget {{
        background: transparent;
    }}

    QScrollBar:vertical {{
        background: transparent;
        width: 8px;
        margin: 2px;
    }}

    QScrollBar::handle:vertical {{
        background: {scrollbar_handle};
        border-radius: 4px;
        min-height: 28px;
    }}

    QScrollBar::handle:vertical:hover {{
        background: {scrollbar_hover};
    }}

    QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical,
    QScrollBar::add-page:vertical, QScrollBar::sub-page:vertical {{
        background: none;
        border: none;
        height: 0px;
    }}

    QScrollBar:horizontal {{
        background: transparent;
        height: 8px;
        margin: 2px;
    }}

    QScrollBar::handle:horizontal {{
        background: {scrollbar_handle};
        border-radius: 4px;
        min-width: 28px;
    }}

    QScrollBar::handle:horizontal:hover {{
        background: {scrollbar_hover};
    }}

    QScrollBar::add-line:horizontal, QScrollBar::sub-line:horizontal,
    QScrollBar::add-page:horizontal, QScrollBar::sub-page:horizontal {{
        background: none;
        border: none;
        width: 0px;
    }}

    /* ===== List Widgets ===== */
    QListWidget {{
        background-color: {p.bg_card};
        border: 1px solid {p.border};
        border-radius: 9px;
        padding: 4px;
        outline: 0;
    }}

    QListWidget::item {{
        border-radius: 6px;
        padding: 5px 7px;
        margin: 1px 0;
        color: {p.text_primary};
    }}

    QListWidget::item:hover {{
        background-color: {p.bg_card_elevated};
    }}

    QListWidget::item:selected {{
        background-color: {p.accent_soft};
        color: {p.accent_text};
    }}

    /* ===== Status Pills ===== */
    QLabel[badge="green"] {{
        background-color: {p.green_bg};
        color: {p.green_fg};
        border: 1px solid {p.green_border};
        border-radius: 10px;
        padding: 2px 8px;
        font-size: 11px;
        font-weight: 600;
    }}

    QLabel[badge="yellow"] {{
        background-color: {p.yellow_bg};
        color: {p.yellow_fg};
        border: 1px solid {p.yellow_border};
        border-radius: 10px;
        padding: 2px 8px;
        font-size: 11px;
        font-weight: 600;
    }}

    QLabel[badge="red"] {{
        background-color: {p.red_bg};
        color: {p.red_fg};
        border: 1px solid {p.red_border};
        border-radius: 10px;
        padding: 2px 8px;
        font-size: 11px;
        font-weight: 600;
    }}

    QLabel[badge="accent"] {{
        background-color: {p.accent_soft};
        color: {p.accent_text};
        border: 1px solid {p.border};
        border-radius: 10px;
        padding: 2px 8px;
        font-size: 11px;
        font-weight: 600;
    }}

    QLabel[badge="neutral"] {{
        background-color: {p.bg_card_elevated};
        color: {p.text_secondary};
        border: 1px solid {p.border};
        border-radius: 10px;
        padding: 2px 8px;
        font-size: 11px;
        font-weight: 600;
    }}
    """
