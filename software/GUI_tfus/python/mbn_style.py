"""Small building blocks that give the MBN views the look of the console (cards, section titles, ghost buttons)."""

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QFrame, QScrollArea, QVBoxLayout, QWidget

from widgets import card, label, repolish

MARGIN = 10  # page margin and spacing, as in the console tabs


class Card(QFrame):
    """Rounded card with an uppercase section title in its top-left corner; fill it with a layout set on it."""

    def __init__(self, title="", tone=""):
        """`tone` is one of the console card tones (indigo, teal, amber, blue, cyan, slate)."""
        super().__init__()
        self.setObjectName("card")
        self.setProperty("tone", tone)
        self.title = label(title, "section") if title else None
        if self.title is not None:
            self.title.setParent(self)
            self.title.move(14, 9)
            self.title.adjustSize()
        self.setContentsMargins(14, 28 if title else 10, 14, 10)

    def showEvent(self, event):
        """Size the title once the stylesheet (letter spacing) is applied, so it is not clipped."""
        if self.title is not None:
            self.title.adjustSize()
            self.title.setMinimumWidth(self.title.sizeHint().width() + 6)
            self.title.resize(self.title.sizeHint().width() + 6, self.title.sizeHint().height())
        super().showEvent(event)

    def set_title(self, text):
        """Change the section title."""
        if self.title is not None:
            self.title.setText(text.upper())
            self.title.adjustSize()


def ghost(button, small=True):
    """Secondary button style of the console (outlined, not filled)."""
    button.setProperty("role", "ghost")
    if small:
        button.setProperty("scale", "small")
    repolish(button)
    return button


def muted(widget):
    """Dimmed label, for hints."""
    widget.setProperty("role", "muted")
    repolish(widget)
    return widget


def problem(widget):
    """Style a label as an error line (same red as the console warnings)."""
    widget.setStyleSheet("color: #991b1b; font-weight: 600;")
    return widget


def scrolled(content, width=None):
    """Put `content` in a transparent vertical scroll area so tall control columns never get clipped."""
    area = QScrollArea()
    area.setWidgetResizable(True)
    area.setFrameShape(QFrame.NoFrame)
    area.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
    area.setWidget(content)
    if width:
        area.setFixedWidth(width)
    return area


def fit_width(area, minimum=300):
    """Make a scroll area just wide enough for its content (call once the content is built)."""
    area.setFixedWidth(max(minimum, area.widget().minimumSizeHint().width()) + 18)


def column(parent=None, spacing=MARGIN):
    """Transparent page-coloured widget with a zero-margin vertical layout; returns (widget, layout)."""
    holder = QWidget(parent)
    holder.setObjectName("page")
    layout = QVBoxLayout(holder)
    layout.setContentsMargins(0, 0, 0, 0)
    layout.setSpacing(spacing)
    return holder, layout


__all__ = ["Card", "MARGIN", "card", "column", "fit_width", "ghost", "muted", "problem", "scrolled"]
