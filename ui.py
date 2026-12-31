"""Visual layer: dark theme, Windows 11 title bar, and the custom painted widgets."""

from __future__ import annotations

import ctypes
import html
import time
from pathlib import Path

from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QFont, QFontDatabase, QImage, QPainter, QPainterPath, QPalette, QPen
from PySide6.QtWidgets import QApplication, QComboBox, QFrame, QLabel, QPlainTextEdit, QSizePolicy, QStyle, QStyleOptionComboBox, QStylePainter, QVBoxLayout, QWidget

# ------------------------------------------------------------------- palette
BG = "#0b0d12"
SURFACE = "#12151c"
SURFACE_2 = "#181c25"
SURFACE_3 = "#20252f"
BORDER = "#252b37"
TEXT = "#e7e9ee"
MUTED = "#8a91a3"
FAINT = "#5c6375"  # only for what is switched off, or an edge: too weak to read
QUIET = "#858da0"  # small extra text, still 4.5 : 1 on every surface
EDGE = "#6b7387"  # the outline of something to click or type in: 3 : 1
ACCENT = "#2dd4bf"
ACCENT_HOVER = "#5eead4"
WARN = "#f59e0b"
DANGER = "#ef4444"
SUCCESS = "#22c55e"
INFO = "#60a5fa"
VIOLET = "#c084fc"
TILE_HEIGHT = 128
ASSETS = Path(__file__).resolve().parent / "assets"


def _first_font(*families: str) -> str:
    available = set(QFontDatabase.families())
    return next((f for f in families if f in available), families[-1])


QSS = """
* {{ color: {TEXT}; font-family: "{UI}"; font-size: 10pt; }}
QMainWindow, #root {{ background: {BG}; }}
QToolTip {{ background: {SURFACE_3}; color: {TEXT}; border: 1px solid {BORDER}; padding: 6px; border-radius: 6px; }}

#card {{ background: {SURFACE}; border: 1px solid {BORDER}; border-radius: 14px; }}
#cardTitle {{ color: {MUTED}; font-size: 8.5pt; font-weight: 600; letter-spacing: 1px; }}
#appTitle {{ font-size: 15pt; font-weight: 700; }}
#appSubtitle {{ color: {MUTED}; font-size: 9pt; }}
#hint {{ color: {MUTED}; font-size: 9pt; }}
#warning {{ color: {WARN}; font-weight: 600; }}

QLabel#pill {{ border-radius: 11px; padding: 3px 12px; font-size: 8.5pt; font-weight: 700;
               letter-spacing: 1px; background: {SURFACE_3}; color: {MUTED}; }}
QLabel#pill[kind="ok"]      {{ background: rgba(45,212,191,0.14);  color: {ACCENT}; }}
QLabel#pill[kind="run"]     {{ background: rgba(34,197,94,0.16);   color: {SUCCESS}; }}
QLabel#pill[kind="warn"]    {{ background: rgba(245,158,11,0.16);  color: {WARN}; }}
QLabel#pill[kind="danger"]  {{ background: rgba(239,68,68,0.18);   color: #f87171; }}
QLabel#pill[kind="info"]    {{ background: rgba(96,165,250,0.15);  color: {INFO}; }}

QLineEdit, QComboBox, QDoubleSpinBox {{
    background: {SURFACE_2}; border: 1px solid {EDGE}; border-radius: 8px;
    padding: 7px 10px; selection-background-color: {ACCENT}; selection-color: {BG}; }}
QLineEdit:focus, QComboBox:focus, QDoubleSpinBox:focus {{ border: 2px solid {ACCENT}; padding: 6px 9px; }}
QSpinBox:focus, QTimeEdit:focus {{ border: 2px solid {ACCENT}; }}
QAbstractItemView:focus {{ border: 2px solid {ACCENT}; }}
QPlainTextEdit {{ background: {SURFACE_2}; border: 1px solid {BORDER}; border-radius: 8px; padding: 4px 6px;
                 selection-background-color: {ACCENT}; selection-color: {BG}; }}
QPlainTextEdit:focus, QPlainTextEdit#log:focus {{ border: 2px solid {ACCENT}; }}
QLineEdit:disabled, QComboBox:disabled {{ color: {FAINT}; border: 1px solid {BORDER}; }}
QComboBox::drop-down {{ border: none; width: 24px; }}
QComboBox::down-arrow {{ image: url("{ARROWS}/arrow_down.png"); width: 12px; height: 12px; }}
QComboBox::down-arrow:disabled {{ image: url("{ARROWS}/arrow_down_off.png"); }}
QComboBox QAbstractItemView {{ background: {SURFACE_2}; border: 1px solid {BORDER};
    selection-background-color: {SURFACE_3}; selection-color: {ACCENT}; outline: none; padding: 4px; }}
QDoubleSpinBox::up-button, QDoubleSpinBox::down-button {{ width: 0; border: none; }}

QCheckBox {{ spacing: 10px; color: {TEXT}; }}
QCheckBox::indicator {{ width: 18px; height: 18px; border-radius: 5px; border: 1px solid {EDGE};
                       background: {SURFACE_2}; }}
QCheckBox::indicator:checked {{ background: {ACCENT}; border: 1px solid {ACCENT}; }}
QCheckBox::indicator:focus, QRadioButton::indicator:focus {{ border: 2px solid {TEXT}; }}
QCheckBox:focus, QRadioButton:focus {{ text-decoration: underline; }}
QRadioButton {{ spacing: 10px; color: {TEXT}; }}
QRadioButton::indicator {{ width: 16px; height: 16px; border-radius: 9px; border: 1px solid {EDGE};
                          background: {SURFACE_2}; }}
QRadioButton::indicator:checked {{ background: {ACCENT}; border: 1px solid {ACCENT}; }}

QPushButton {{ background: {SURFACE_3}; border: 1px solid {BORDER}; border-radius: 10px;
               padding: 8px 16px; font-weight: 600; }}
QPushButton:hover {{ border: 1px solid {FAINT}; }}
QPushButton:pressed {{ background: {SURFACE_2}; }}
QPushButton:disabled {{ color: {FAINT}; background: {SURFACE_2}; border: 1px solid {SURFACE_3}; }}
QPushButton#primary {{ background: {ACCENT}; color: #04211d; border: none; font-size: 11pt; }}
QPushButton#primary:hover {{ background: {ACCENT_HOVER}; }}
QPushButton#primary:disabled {{ background: {SURFACE_2}; color: {FAINT}; border: 1px solid {SURFACE_3}; }}
QPushButton#secondary {{ color: {WARN}; font-size: 11pt; }}
QPushButton#ghost {{ background: transparent; font-size: 11pt; }}
QPushButton#danger {{ background: qlineargradient(x1:0,y1:0,x2:1,y2:0, stop:0 #dc2626, stop:1 #b91c1c);
                      color: white; border: none; font-size: 12pt; font-weight: 800; letter-spacing: 1px; }}
QPushButton#danger:hover {{ background: #ef4444; }}
QPushButton#danger:pressed {{ background: #991b1b; }}
/* Where the keyboard is. After the kinds of buttons, which have edges of their own. */
QPushButton:focus, QPushButton#ghost:focus, QPushButton#secondary:focus {{ border: 2px solid {ACCENT}; }}
QPushButton#primary:focus, QPushButton#danger:focus {{ border: 2px solid {TEXT}; }}

QTabWidget::pane {{ border: none; top: -1px; }}
QTabBar::tab {{ background: transparent; color: {MUTED}; padding: 8px 8px; margin-right: 2px;
                border-bottom: 2px solid transparent; font-weight: 600; }}
QTabBar::tab:selected {{ color: {TEXT}; border-bottom: 2px solid {ACCENT}; }}
QTabBar::tab:hover {{ color: {TEXT}; }}
QTabBar::tab:selected:focus {{ background: {SURFACE_3}; }}

QPlainTextEdit#log {{ background: {SURFACE}; border: none; font-family: "{MONO}"; font-size: 9pt;
                     selection-background-color: {SURFACE_3}; }}
QScrollBar:vertical {{ background: transparent; width: 10px; margin: 4px 2px; }}
QScrollBar::handle:vertical {{ background: {SURFACE_3}; border-radius: 3px; min-height: 30px; }}
QScrollBar::handle:vertical:hover {{ background: {FAINT}; }}
QScrollBar::add-line, QScrollBar::sub-line, QScrollBar::add-page, QScrollBar::sub-page {{ height: 0; background: none; }}
QSplitter::handle {{ background: transparent; }}
"""


def apply_theme(app: QApplication) -> None:
    app.setStyle("Fusion")
    ui = _first_font("Segoe UI Variable Text", "Segoe UI", "Arial")
    mono = _first_font("Cascadia Mono", "Cascadia Code", "Consolas")
    pal = QPalette()
    for role, col in ((QPalette.ColorRole.Window, BG), (QPalette.ColorRole.Base, SURFACE_2),
                      (QPalette.ColorRole.AlternateBase, SURFACE), (QPalette.ColorRole.Text, TEXT),
                      (QPalette.ColorRole.WindowText, TEXT), (QPalette.ColorRole.Button, SURFACE_3),
                      (QPalette.ColorRole.ButtonText, TEXT), (QPalette.ColorRole.Highlight, ACCENT),
                      (QPalette.ColorRole.HighlightedText, BG), (QPalette.ColorRole.PlaceholderText, QUIET)):
        pal.setColor(role, QColor(col))
    app.setPalette(pal)
    app.setStyleSheet(QSS.format(UI=ui, MONO=mono, ARROWS=ASSETS.as_posix(), **globals()))


def say(names: dict[QWidget, str]) -> None:
    """What a screen reader calls controls that have no label of their own."""
    for widget, name in names.items():
        widget.setAccessibleName(name)


def style_title_bar(widget: QWidget) -> None:
    """Dark Windows 11 caption matching the app background (no-op on older Windows)."""
    try:
        hwnd = int(widget.winId())
        dwm = ctypes.windll.dwmapi
        on = ctypes.c_int(1)
        dwm.DwmSetWindowAttribute(hwnd, 20, ctypes.byref(on), ctypes.sizeof(on))  # immersive dark
        c = QColor(BG)
        colorref = ctypes.c_uint(c.red() | (c.green() << 8) | (c.blue() << 16))
        dwm.DwmSetWindowAttribute(hwnd, 35, ctypes.byref(colorref), ctypes.sizeof(colorref))  # caption
        dwm.DwmSetWindowAttribute(hwnd, 34, ctypes.byref(colorref), ctypes.sizeof(colorref))  # border
    except Exception:
        pass  # only the colour of the title bar; Linux and older Windows have no such setting


# ------------------------------------------------------------------ widgets
class Card(QFrame):
    def __init__(self, title: str | None = None, parent: QWidget | None = None, margins: int = 16) -> None:
        super().__init__(parent)
        self.setObjectName("card")
        self.body = QVBoxLayout(self)
        self.body.setContentsMargins(margins, margins - 2, margins, margins)
        self.body.setSpacing(10)
        if title:
            t = QLabel(title.upper())
            t.setObjectName("cardTitle")
            self.body.addWidget(t)


class ShortCombo(QComboBox):
    """A list whose chosen text ends in "…" when it is too long, instead of in half a word."""

    def paintEvent(self, event) -> None:
        if self.isEditable():
            super().paintEvent(event)
            return
        p = QStylePainter(self)
        opt = QStyleOptionComboBox()
        self.initStyleOption(opt)
        p.drawComplexControl(QStyle.ComplexControl.CC_ComboBox, opt)
        room = self.style().subControlRect(QStyle.ComplexControl.CC_ComboBox, opt,
                                           QStyle.SubControl.SC_ComboBoxEditField, self).width() - 4
        opt.currentText = self.fontMetrics().elidedText(opt.currentText, Qt.TextElideMode.ElideRight, room)
        p.drawControl(QStyle.ControlElement.CE_ComboBoxLabel, opt)


class Pill(QLabel):
    def __init__(self, text: str = "", kind: str = "") -> None:
        super().__init__(text)
        self.setObjectName("pill")
        self.set(text, kind)

    def set(self, text: str, kind: str = "") -> None:
        self.setText(text.upper())
        if self.property("kind") != kind:
            self.setProperty("kind", kind)
            self.style().unpolish(self)
            self.style().polish(self)


class StatTile(QFrame):
    def __init__(self, title: str, value: str = "-") -> None:
        super().__init__()
        self.setObjectName("card")
        lay = QVBoxLayout(self)
        lay.setContentsMargins(14, 10, 14, 12)
        lay.setSpacing(2)
        t = QLabel(title.upper())
        t.setObjectName("cardTitle")
        self.value = QLabel(value)
        self.value.setStyleSheet("font-size: 15pt; font-weight: 700;")
        self.sub = QLabel("")
        self.sub.setObjectName("hint")
        self.sub.setWordWrap(True)  # a narrow tile cut the hint off in the middle of a word
        for w in (t, self.value, self.sub):
            lay.addWidget(w)
        lay.addStretch(1)
        self.setFixedHeight(TILE_HEIGHT)
        self.setMinimumWidth(105)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)

    def set(self, value: str, sub: str = "", color: str | None = None) -> None:
        self.value.setText(value)
        self.value.setStyleSheet(f"font-size: 15pt; font-weight: 700; color: {color or TEXT};")
        self.sub.setText(sub)


class VideoView(QWidget):
    """Letterboxed, rounded video surface with a centred placeholder message."""

    def __init__(self) -> None:
        super().__init__()
        self._img: QImage | None = None
        self._msg = "Looking for the capture window..."
        self._img_t = 0.0
        self.setMinimumSize(400, 225)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)

    def set_image(self, img: QImage) -> None:
        self._img, self._img_t = img, time.monotonic()
        self.update()

    def set_message(self, msg: str) -> None:
        self._msg = msg
        self._img = None
        self.update()

    def paintEvent(self, _e) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        r = QRectF(self.rect()).adjusted(0.5, 0.5, -0.5, -0.5)
        clip = QPainterPath()
        clip.addRoundedRect(r, 14, 14)
        p.fillPath(clip, QColor("#05070a"))
        if self._img is not None and not self._img.isNull():
            iw, ih = self._img.width(), self._img.height()
            s = min(r.width() / iw, r.height() / ih)
            dw, dh = iw * s, ih * s
            target = QRectF(r.x() + (r.width() - dw) / 2, r.y() + (r.height() - dh) / 2, dw, dh)
            p.save()
            p.setClipPath(clip)
            p.drawImage(target, self._img)
            p.restore()
        else:
            p.setPen(QColor(MUTED))
            f = p.font()
            f.setPointSizeF(11)
            p.setFont(f)
            p.drawText(r, Qt.AlignmentFlag.AlignCenter | Qt.TextFlag.TextWordWrap, self._msg)
        p.setPen(QPen(QColor(BORDER), 1))
        p.drawPath(clip)


class PadView(QWidget):
    """Live drawing of the virtual controller: sticks, triggers, active buttons."""

    BUTTON_ORDER = ("A", "B", "X", "Y", "LB", "RB", "DPAD_UP", "DPAD_DOWN", "DPAD_LEFT", "DPAD_RIGHT",
                    "BACK", "START")
    BUTTON_LABEL = {"DPAD_UP": "↑", "DPAD_DOWN": "↓", "DPAD_LEFT": "←", "DPAD_RIGHT": "→"}

    def __init__(self) -> None:
        super().__init__()
        self.lx = self.ly = self.rx = self.ry = self.lt = self.rt = 0.0
        self.buttons: set[str] = set()
        self.live = False
        self.setFixedSize(420, 88)

    def set_state(self, pad, live: bool) -> None:
        self.lx, self.ly, self.rx, self.ry, self.lt, self.rt = pad.lx, pad.ly, pad.rx, pad.ry, pad.lt, pad.rt
        self.buttons, self.live = set(pad.buttons), live
        self.update()

    def paintEvent(self, _e) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        active = QColor(ACCENT if self.live else MUTED)
        rad = 30.0
        cy = 4 + rad
        for i, (sx, sy, label) in enumerate(((self.lx, self.ly, "L"), (self.rx, self.ry, "R"))):
            cx = 12 + rad + i * (2 * rad + 22)
            p.setPen(QPen(QColor(BORDER), 1.5))
            p.setBrush(QColor(SURFACE_2))
            p.drawEllipse(QPointF(cx, cy), rad, rad)
            p.setPen(QPen(QColor(SURFACE_3), 1))
            p.drawLine(QPointF(cx - rad + 6, cy), QPointF(cx + rad - 6, cy))
            p.drawLine(QPointF(cx, cy - rad + 6), QPointF(cx, cy + rad - 6))
            dot = QPointF(cx + sx * (rad - 8), cy - sy * (rad - 8))
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(active)
            p.drawEllipse(dot, 7, 7)
            p.setPen(QColor(MUTED))
            p.drawText(QRectF(cx - 20, cy + rad + 2, 40, 16), Qt.AlignmentFlag.AlignCenter, label)
        tx0 = 12 + 4 * rad + 22 + 20
        for i, (val, label) in enumerate(((self.lt, "LT"), (self.rt, "RT"))):
            x = tx0 + i * 30
            bar = QRectF(x, 4, 12, 2 * rad)
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(QColor(SURFACE_2))
            p.drawRoundedRect(bar, 6, 6)
            fill = QRectF(x, 4 + 2 * rad * (1 - val), 12, 2 * rad * val)
            p.setBrush(QColor(WARN if label == "LT" else SUCCESS) if self.live else QColor(MUTED))
            if val > 0.01:
                p.drawRoundedRect(fill, 6, 6)
            p.setPen(QColor(MUTED))
            p.drawText(QRectF(x - 10, cy + rad + 2, 32, 16), Qt.AlignmentFlag.AlignCenter, label)
        # active buttons as small keycaps
        bx = tx0 + 62
        col, row = 0, 0
        f = p.font()
        f.setPointSizeF(8)
        f.setBold(True)
        p.setFont(f)
        for name in self.BUTTON_ORDER:
            on = name in self.buttons
            r = QRectF(bx + col * 42, 4 + row * 26, 36, 20)
            p.setPen(QPen(QColor(ACCENT if on else BORDER), 1))
            p.setBrush(QColor("#0f3b36") if on else QColor(SURFACE_2))
            p.drawRoundedRect(r, 6, 6)
            p.setPen(QColor(ACCENT if on else FAINT))
            p.drawText(r, Qt.AlignmentFlag.AlignCenter, self.BUTTON_LABEL.get(name, name))
            col += 1
            if col == 4:
                col, row = 0, row + 1


class LogView(QPlainTextEdit):
    """Read-only, colour-coded event log."""

    def __init__(self) -> None:
        super().__init__()
        self.setObjectName("log")
        self.setReadOnly(True)
        self.setMaximumBlockCount(4000)
        self.setTabChangesFocus(True)  # the keyboard must get out of it again
        self.setLineWrapMode(QPlainTextEdit.LineWrapMode.WidgetWidth)

    def add(self, text: str) -> None:
        ts = f'<span style="color:{QUIET}">{time.strftime("%H:%M:%S")}</span>&nbsp;&nbsp;'
        first, *rest = text.split("\n")
        low = first.lower()
        color = TEXT
        if first.startswith("[Claude"):
            color = ACCENT
        elif "emergency" in low or "error" in low or "crash" in low:
            color = DANGER
        elif "warning" in low or "stuck" in low or "failed" in low or "no decision" in low:
            color = WARN
        elif first.startswith(("START", "Resumed", "Capturing", "Preview", "Guide loaded", "Controller")):
            color = INFO
        out = [f'{ts}<span style="color:{color}">{html.escape(first)}</span>']
        for line in rest:
            line = line.strip()
            label, _, body = line.partition(":")
            if label.isupper() and body:
                lc = {"OBSERVE": MUTED, "REASON": MUTED, "ACTION": VIOLET, "NOTE": MUTED}.get(label, MUTED)
                out.append(f'<span style="color:{lc}; font-weight:600">&nbsp;&nbsp;&nbsp;&nbsp;{label:<8}</span>'
                           f'<span style="color:{TEXT}">{html.escape(body.strip())}</span>')
            else:
                out.append(f'<span style="color:{MUTED}">&nbsp;&nbsp;&nbsp;&nbsp;{html.escape(line)}</span>')
        self.appendHtml("<br>".join(out))
        sb = self.verticalScrollBar()
        sb.setValue(sb.maximum())


def mono_font(size: float = 9.0) -> QFont:
    f = QFont(_first_font("Cascadia Mono", "Consolas"))
    f.setPointSizeF(size)
    return f
