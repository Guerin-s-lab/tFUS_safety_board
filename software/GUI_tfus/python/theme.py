"""Color palette, color helpers, and Qt stylesheet builder for the tFUS console."""

from PySide6.QtGui import QColor

# ---------------------------------------------------------------------------
# Base palette and semantic accent colors
# ---------------------------------------------------------------------------

COLORS = {
    "page": "#ebe8e4",
    "card": "#f8fafc",
    "border": "#4a5668",
    "text": "#05080f",
    "muted": "#2b3648",
    "primary": "#1d4ed8",
    "field": "#ffffff",
    "track": "#b8c1ce",
    "ok": "#15803d",
    "hover": "#dde4ee",
    "measured": "#e04f00",
    "grid": 0.45,
    "section": "#1e3a8a",
    "plot": "#ffffff",
    "rule": "#9aa5b5",
    "ok_bg": "#d3f0dd",
    "ok_fg": "#14532d",
    "bad_bg": "#fcd9d9",
    "bad_fg": "#991b1b",
    "warn_bg": "#fde6b0",
    "warn_fg": "#7c3a03",
    "info_bg": "#d6e2fb",
    "info_fg": "#1e40af",
}

TONES = {
    "indigo": "#4338ca",
    "teal": "#0f766e",
    "amber": "#b45309",
    "blue": "#1d4ed8",
    "cyan": "#0e7490",
    "slate": "#475569",
}

PARAMS = {
    "pri": "#7c3aed",
    "on": "#ea580c",
    "gap": "#db2777",
    "tr_on": "#0f766e",
    "tr_off": "#64748b",
}

RED = "#dc2626"
AMBER = "#d97706"
GREEN = "#16a34a"


def tint(color, alpha):
    """Return a CSS rgba() string from a hex color and an opacity in [0, 1]."""
    rgb = QColor(color)
    return f"rgba({rgb.red()}, {rgb.green()}, {rgb.blue()}, {int(alpha * 255)})"


def mix(color, base, amount):
    """Blend `color` into `base` by `amount` in [0, 1] and return a solid hex color."""
    a, b = QColor(color), QColor(base)
    return QColor(*(round(y + amount * (x - y)) for x, y in zip(a.getRgb()[:3], b.getRgb()[:3]))).name()


class Theme:
    """Builds the application-wide QSS stylesheet from a color palette."""

    def __init__(self, colors=None, tones=None):
        """Initialize the theme with optional custom palette and card-accent overrides."""
        self.colors = dict(COLORS if colors is None else colors)
        self.tones = dict(TONES if tones is None else tones)

    def build_stylesheet(self):
        """Generate the full Qt stylesheet for the main window and its cards."""
        c = self.colors
        tone_rules = "\n".join(
            f'QFrame#card[tone="{name}"] {{ background: {mix(accent, c["card"], 0.28)}; '
            f'border: 1px solid {mix(accent, c["border"], 0.70)}; }}\n'
            f'QFrame#card[tone="{name}"] QLabel[role="section"] {{ color: {accent}; '
            f'border-left: 3px solid {accent}; padding-left: 6px; }}\n'
            f'QFrame#card[tone="{name}"] QFrame#linked {{ background: {tint(accent, 0.14)}; '
            f'border: 1px solid {tint(accent, 0.55)}; }}\n'
            f'QFrame#card[tone="{name}"] QLabel[role="link"] {{ color: {accent}; }}'
            for name, accent in self.tones.items()
        )
        return f"""
            QMainWindow, QWidget#page {{ background: {c['page']}; }}
            QFrame#header {{ background: {c['card']}; border: none; border-bottom: 1px solid {c['border']}; }}
            QFrame#card {{ background: {c['card']}; border: 1px solid {c['border']}; border-radius: 8px; }}
            {tone_rules}
            QFrame#footer {{ background: {c['card']}; border: none; border-top: 1px solid {c['border']}; }}
            QFrame#logpanel {{ background: {c['card']}; border: 1px solid {c['border']}; border-radius: 8px; }}
            QFrame#rule {{ background: {c['rule']}; border: none; }}
            QLabel {{ color: {c['text']}; background: transparent; border: none; }}
            QLabel[role="muted"] {{ color: {c['muted']}; }}
            QLabel[role="section"] {{ color: {c['section']}; }}
            QPushButton {{ background: {c['primary']}; color: white; border: none; padding: 7px 14px; border-radius: 6px;
                font-weight: bold; }}
            QPushButton:hover {{ background: {c['info_fg']}; }}
            QPushButton[role="ghost"] {{ background: {c['card']}; color: {c['text']}; border: 1px solid {c['border']}; }}
            QPushButton[role="ghost"]:hover {{ background: {c['hover']}; }}
            QPushButton[role="go"] {{ background: {GREEN}; color: white; }}
            QPushButton[role="go"]:hover {{ background: #15803d; }}
            QPushButton[role="danger"] {{ background: {RED}; color: white; }}
            QPushButton[role="danger"]:hover {{ background: #b91c1c; }}
            QPushButton[scale="small"] {{ padding: 3px 10px; font-weight: normal; }}
            QPushButton[scale="tiny"] {{ padding: 2px 8px; font-weight: normal; border-radius: 4px; }}
            QPushButton#emergency {{ background: #b91c1c; color: white; border: 2px solid #7f1d1d; border-radius: 6px;
                padding: 4px 16px; font-weight: bold; letter-spacing: 1px; }}
            QPushButton#emergency:hover {{ background: #991b1b; }}
            QPushButton#emergency:pressed {{ background: #7f1d1d; }}
            QPushButton[role="seg"] {{ background: {c['field']}; color: {c['text']}; border: 1px solid {c['border']};
                border-radius: 0; padding: 5px 14px; font-weight: normal; }}
            QPushButton[role="seg"][pos="first"] {{ border-top-left-radius: 6px; border-bottom-left-radius: 6px; }}
            QPushButton[role="seg"][pos="last"] {{ border-top-right-radius: 6px; border-bottom-right-radius: 6px;
                border-left: none; }}
            QPushButton[role="seg"][pos="middle"] {{ border-left: none; }}
            QPushButton[role="seg"]:hover {{ background: {c['hover']}; }}
            QPushButton[role="seg"]:checked {{ background: {c['primary']}; color: white; border-color: {c['primary']}; }}
            QSplitter::handle {{ background: transparent; }}
            QScrollArea {{ background: transparent; border: none; }}
            QScrollBar:vertical {{ background: transparent; width: 8px; margin: 0; }}
            QScrollBar::handle:vertical {{ background: {tint(c['muted'], 0.45)}; border-radius: 4px; min-height: 30px; }}
            QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {{ height: 0; }}
            QScrollBar::add-page:vertical, QScrollBar::sub-page:vertical {{ background: none; }}
            QScrollBar:horizontal {{ background: transparent; height: 8px; margin: 0; }}
            QScrollBar::handle:horizontal {{ background: {tint(c['muted'], 0.45)}; border-radius: 4px; min-width: 30px; }}
            QScrollBar::add-line:horizontal, QScrollBar::sub-line:horizontal {{ width: 0; }}
            QScrollBar::add-page:horizontal, QScrollBar::sub-page:horizontal {{ background: none; }}
            QLineEdit, QDoubleSpinBox, QComboBox, QPlainTextEdit {{ background: {c['field']}; color: {c['text']};
                border: 1px solid {c['border']}; border-radius: 6px; padding: 4px 6px; }}
            QLineEdit:focus, QDoubleSpinBox:focus, QComboBox:focus {{ border: 1px solid {c['primary']}; }}
            QDoubleSpinBox::up-button, QDoubleSpinBox::down-button {{ width: 0px; border: none; image: none; }}
            QDoubleSpinBox[compact="true"], QComboBox[compact="true"] {{ padding: 1px 5px; border-radius: 4px; }}
            QFrame#linked {{ background: {tint(c['primary'], 0.07)}; border: 1px solid {tint(c['primary'], 0.45)};
                border-radius: 6px; }}
            QCheckBox {{ color: {c['text']}; spacing: 5px; }}
            QCheckBox:disabled {{ color: {c['muted']}; }}
            QCheckBox::indicator {{ width: 11px; height: 11px; border: 1px solid {c['border']}; border-radius: 3px;
                background: {c['field']}; }}
            QCheckBox::indicator:checked {{ background: {c['primary']}; border-color: {c['primary']}; }}
            QLabel[role="link"] {{ color: {c['primary']}; font-style: italic; }}
            QDoubleSpinBox[derived="true"] {{ background: {tint(c['primary'], 0.04)}; color: {c['muted']};
                font-style: italic; border-style: dashed; }}
            QDoubleSpinBox[invalid="true"] {{ border: 1px solid {RED}; background: {c['bad_bg']}; }}
            QComboBox QAbstractItemView {{ background: {c['card']}; color: {c['text']}; border: 1px solid {c['border']}; }}
            QTabBar {{ background: transparent; }}
            QTabBar::tab {{ background: transparent; color: {c['muted']}; padding: 8px 18px; border: none;
                border-bottom: 2px solid transparent; }}
            QTabBar::tab:selected {{ color: {c['primary']}; border-bottom: 2px solid {c['primary']}; }}
            QTabBar::tab:hover {{ color: {c['text']}; }}
            QSpinBox {{ background: {c['field']}; color: {c['text']}; border: 1px solid {c['border']};
                border-radius: 6px; padding: 4px 6px; }}
            QSpinBox:focus {{ border: 1px solid {c['primary']}; }}
            QSpinBox::up-button, QSpinBox::down-button {{ width: 0px; border: none; image: none; }}
            QRadioButton {{ color: {c['text']}; spacing: 5px; }}
            QRadioButton:disabled {{ color: {c['muted']}; }}
            QRadioButton::indicator {{ width: 11px; height: 11px; border: 1px solid {c['border']}; border-radius: 6px;
                background: {c['field']}; }}
            QRadioButton::indicator:checked {{ background: {c['primary']}; border-color: {c['primary']}; }}
            QSlider::groove:horizontal {{ height: 4px; background: {c['track']}; border-radius: 2px; }}
            QSlider::sub-page:horizontal {{ background: {c['primary']}; border-radius: 2px; }}
            QSlider::handle:horizontal {{ width: 12px; height: 12px; margin: -4px 0; border-radius: 6px;
                background: {c['primary']}; }}
            QSlider::handle:horizontal:disabled {{ background: {c['rule']}; }}
            QProgressBar {{ background: {c['field']}; color: {c['text']}; border: 1px solid {c['border']};
                border-radius: 6px; text-align: center; min-height: 16px; }}
            QProgressBar::chunk {{ background: {tint(c['primary'], 0.55)}; border-radius: 5px; }}
            QListWidget {{ background: {c['field']}; color: {c['text']}; border: 1px solid {c['border']};
                border-radius: 6px; padding: 2px; outline: none; }}
            QListWidget::item {{ padding: 4px 6px; border-radius: 4px; }}
            QListWidget::item:selected {{ background: {tint(c['primary'], 0.16)}; }}
            QToolButton {{ background: {c['card']}; color: {c['text']}; border: 1px solid {c['border']};
                border-radius: 6px; padding: 3px 10px; }}
            QToolButton:hover {{ background: {c['hover']}; }}
            QToolButton::menu-indicator {{ image: none; width: 0px; }}
            QMenu {{ background: {c['card']}; color: {c['text']}; border: 1px solid {c['border']}; padding: 3px; }}
            QMenu::item {{ padding: 5px 18px; border-radius: 4px; }}
            QMenu::item:selected {{ background: {tint(c['primary'], 0.16)}; }}
            QMessageBox, QInputDialog {{ background: {c['card']}; }}
            QToolTip {{ background: {c['card']}; color: {c['text']}; border: 1px solid {c['border']}; padding: 6px; }}
        """
