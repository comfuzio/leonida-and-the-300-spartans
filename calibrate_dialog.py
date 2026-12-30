"""Calibration assistant: point at the screen instead of typing HUD numbers.

Drag the minimap box on a captured frame, click the player arrow, click the route line to sample
its colour. The route tracker runs on every change, so you see at once whether it finds the route.
"""

from __future__ import annotations

from collections.abc import Callable

import cv2
import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt, QTimer, Signal
from PySide6.QtGui import QColor, QImage, QPainter, QPainterPath, QPen
from PySide6.QtWidgets import (QButtonGroup, QCheckBox, QDialog, QDoubleSpinBox, QFormLayout, QFrame, QGridLayout, QHBoxLayout,
                               QLabel, QPushButton, QRadioButton, QSizePolicy, QVBoxLayout, QWidget)

import ui
from calibration import (MAX_CUSTOM_COLORS, CustomColor, HudOverrides, check, frame_to_box, normalize_box,
                         sample_color)
from vision_gps import ROUTE_COLORS, draw_overlay

MODE_BOX, MODE_ARROW, MODE_COLOR = "box", "arrow", "color"


def _qimage(bgr: np.ndarray) -> QImage:
    rgb = np.ascontiguousarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
    h, w = rgb.shape[:2]
    return QImage(rgb.data, w, h, 3 * w, QImage.Format.Format_RGB888).copy()


class FrameCanvas(QWidget):
    """Letterboxed image that reports mouse positions in image pixels.

    By keyboard: the arrows move a cross (with Shift ten times as far), Space presses the button and Space again lets it go."""

    pressed = Signal(float, float)
    moved = Signal(float, float)
    released = Signal(float, float)

    def __init__(self, min_w: int, min_h: int) -> None:
        super().__init__()
        self._img: QImage | None = None
        self.drag_rect: QRectF | None = None  # in image pixels
        self.setMinimumSize(min_w, min_h)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.setMouseTracking(False)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self._at: list[float] | None = None  # the cross, as fractions of the image
        self._held = False
        self.setCursor(Qt.CursorShape.CrossCursor)

    def set_image(self, img: QImage) -> None:
        self._img = img
        self.update()

    def _target(self) -> QRectF | None:
        if self._img is None or self._img.isNull():
            return None
        r = QRectF(self.rect())
        iw, ih = self._img.width(), self._img.height()
        s = min(r.width() / iw, r.height() / ih)
        return QRectF(r.x() + (r.width() - iw * s) / 2, r.y() + (r.height() - ih * s) / 2, iw * s, ih * s)

    def to_image(self, pos: QPointF) -> tuple[float, float] | None:
        t = self._target()
        if t is None or t.width() <= 0:
            return None
        x = (pos.x() - t.x()) / t.width() * self._img.width()
        y = (pos.y() - t.y()) / t.height() * self._img.height()
        return max(0.0, min(self._img.width() - 1.0, x)), max(0.0, min(self._img.height() - 1.0, y))

    def mousePressEvent(self, e) -> None:
        if e.button() == Qt.MouseButton.LeftButton and (p := self.to_image(e.position())):
            self.pressed.emit(*p)

    def mouseMoveEvent(self, e) -> None:
        if e.buttons() & Qt.MouseButton.LeftButton and (p := self.to_image(e.position())):
            self.moved.emit(*p)

    def mouseReleaseEvent(self, e) -> None:
        if e.button() == Qt.MouseButton.LeftButton and (p := self.to_image(e.position())):
            self.released.emit(*p)

    ARROWS = {Qt.Key.Key_Left: (-1, 0), Qt.Key.Key_Right: (1, 0), Qt.Key.Key_Up: (0, -1), Qt.Key.Key_Down: (0, 1)}

    def keyPressEvent(self, e) -> None:
        if self._img is None or self._img.isNull() or e.key() not in (*self.ARROWS, Qt.Key.Key_Space):
            super().keyPressEvent(e)
            return
        w, h = self._img.width() - 1, self._img.height() - 1
        self._at = self._at or [0.5, 0.5]
        if e.key() == Qt.Key.Key_Space:
            if not e.isAutoRepeat():
                self._held = not self._held
                (self.pressed if self._held else self.released).emit(self._at[0] * w, self._at[1] * h)
        else:
            step = 0.03 if e.modifiers() & Qt.KeyboardModifier.ShiftModifier else 0.003
            for i, way in enumerate(self.ARROWS[e.key()]):
                self._at[i] = max(0.0, min(1.0, self._at[i] + way * step))
            if self._held:
                self.moved.emit(self._at[0] * w, self._at[1] * h)
        self.update()

    def focusOutEvent(self, e) -> None:
        if self._held and self._at is not None:
            self._held = False
            self.released.emit(self._at[0] * (self._img.width() - 1), self._at[1] * (self._img.height() - 1))
        super().focusOutEvent(e)

    def paintEvent(self, _e) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        r = QRectF(self.rect()).adjusted(0.5, 0.5, -0.5, -0.5)
        clip = QPainterPath()
        clip.addRoundedRect(r, 10, 10)
        p.fillPath(clip, QColor("#05070a"))
        t = self._target()
        if t is not None:
            p.save()
            p.setClipPath(clip)
            p.drawImage(t, self._img)
            if self.drag_rect is not None:
                s = t.width() / self._img.width()
                d = self.drag_rect
                p.setPen(QPen(QColor(ui.ACCENT), 2, Qt.PenStyle.DashLine))
                p.drawRect(QRectF(t.x() + d.x() * s, t.y() + d.y() * s, d.width() * s, d.height() * s))
            if self.hasFocus() and self._at is not None:
                x, y = t.x() + self._at[0] * t.width(), t.y() + self._at[1] * t.height()
                for colour, wide in ((ui.BG, 5), (ui.TEXT, 2)):  # seen on any picture
                    p.setPen(QPen(QColor(colour), wide))
                    p.drawLine(QPointF(x - 12, y), QPointF(x + 12, y))
                    p.drawLine(QPointF(x, y - 12), QPointF(x, y + 12))
            p.restore()
        else:
            p.setPen(QColor(ui.MUTED))
            p.drawText(r, Qt.AlignmentFlag.AlignCenter, "No frame")
        p.setPen(QPen(QColor(ui.ACCENT if self.hasFocus() else ui.BORDER), 2 if self.hasFocus() else 1))
        p.drawPath(clip)


class CalibrationDialog(QDialog):
    """Edits a game's minimap box and ``HudOverrides`` on a captured frame.

    ``frame_source`` (optional) returns the newest captured frame, for live updates; without it the
    dialog works on ``frame`` only (e.g. a recorded Lab frame). After ``exec()`` returns Accepted,
    read ``roi`` and ``hud``.
    """

    def __init__(self, game, frame: np.ndarray, roi: tuple[float, float, float, float], hud: HudOverrides,
                 frame_source: Callable[[], np.ndarray | None] | None = None, parent=None) -> None:
        super().__init__(parent)
        self.setWindowTitle(f"Calibrate HUD · {game.name}")
        self.game, self.frame, self.roi = game, frame, tuple(roi)
        self.hud = HudOverrides.from_json(hud.to_json())  # edit a copy
        self.frame_source = frame_source
        self.mode = MODE_BOX
        self._drag_start: tuple[float, float] | None = None
        self._zoom_origin = (0, 0)

        root = QHBoxLayout(self)
        root.setContentsMargins(16, 16, 16, 16)
        root.setSpacing(14)
        self.canvas = FrameCanvas(720, 405)
        root.addWidget(self.canvas, 1)

        side = QVBoxLayout()
        side.setSpacing(10)
        root.addLayout(side)
        side_w = 330

        title = QLabel("POINT AT THE HUD")
        title.setObjectName("cardTitle")
        side.addWidget(title)
        self.modes = QButtonGroup(self)
        for key, text in ((MODE_BOX, "1 · Drag a box around the minimap"),
                          (MODE_ARROW, "2 · Click the player arrow"),
                          (MODE_COLOR, "3 · Click the route line to sample its colour")):
            rb = QRadioButton(text)
            rb.setProperty("mode", key)
            rb.setChecked(key == self.mode)
            self.modes.addButton(rb)
            side.addWidget(rb)
        self.modes.buttonClicked.connect(lambda b: self._set_mode(b.property("mode")))

        self.zoom = FrameCanvas(side_w, 220)
        self.zoom.setFixedWidth(side_w)
        ui.say({self.canvas: "Picture: arrows move the cross, Space presses and lets go",
                self.zoom: "Minimap, enlarged: arrows move the cross, Space presses and lets go"})
        self.zoom.setToolTip("The minimap box, enlarged: click here for precise arrow and colour picks")
        side.addWidget(self.zoom)

        self.status = QLabel()
        self.status.setWordWrap(True)
        self.status.setFixedWidth(side_w)
        side.addWidget(self.status)

        line = QFrame()
        line.setFrameShape(QFrame.Shape.HLine)
        line.setStyleSheet(f"color: {ui.BORDER};")
        side.addWidget(line)

        colors_title = QLabel("ROUTE COLOURS")
        colors_title.setObjectName("cardTitle")
        side.addWidget(colors_title)
        builtin = QGridLayout()
        builtin.setHorizontalSpacing(12)
        self.builtin: dict[str, QCheckBox] = {}
        for i, name in enumerate((*ROUTE_COLORS, *(e[0] for e in game.extra_colors))):  # built-in, then the game's
            cb = QCheckBox(name)
            cb.toggled.connect(self._on_builtin_toggled)
            self.builtin[name] = cb
            builtin.addWidget(cb, i // 3, i % 3)
        side.addLayout(builtin)
        self.custom_box = QVBoxLayout()
        self.custom_box.setSpacing(4)
        side.addLayout(self.custom_box)

        form = QFormLayout()
        self.outer = QDoubleSpinBox()
        self.outer.setRange(0.3, 2.0)
        self.outer.setSingleStep(0.05)
        self.outer.setToolTip("How far from the arrow route pixels count, in halves of the box size. "
                              "Larger looks further ahead; smaller ignores clutter at the edges.")
        self.outer.valueChanged.connect(self._on_outer)
        form.addRow("Look-ahead", self.outer)
        side.addLayout(form)

        self.live = QCheckBox("Live picture")
        self.live.setToolTip("Keep updating from the capture. Untick to freeze the current frame.")
        self.live.setChecked(frame_source is not None)
        self.live.setEnabled(frame_source is not None)
        side.addWidget(self.live)

        side.addStretch(1)
        reset = QPushButton("Reset to game defaults")
        reset.clicked.connect(self._reset)
        side.addWidget(reset)
        buttons = QHBoxLayout()
        cancel = QPushButton("Cancel")
        cancel.clicked.connect(self.reject)
        save = QPushButton("Save")
        save.setObjectName("primary")
        save.clicked.connect(self.accept)
        buttons.addWidget(cancel)
        buttons.addWidget(save, 1)
        side.addLayout(buttons)

        for c in (self.canvas, self.zoom):
            c.pressed.connect(lambda x, y, c=c: self._press(c, x, y))
            c.moved.connect(lambda x, y, c=c: self._move(c, x, y))
            c.released.connect(lambda x, y, c=c: self._release(c, x, y))

        self._sync_controls()
        self._timer = QTimer(self)
        self._timer.timeout.connect(self._tick)
        self._timer.start(250)
        self.resize(1260, 680)
        self._render()

    # ------------------------------------------------------------ state
    def _profile_center(self) -> tuple[float, float]:
        return self.hud.center if self.hud.center is not None else self.game.minimap_center

    def _sync_controls(self) -> None:
        active = self.hud.colors if self.hud.colors is not None else list(self.game.color_names)
        for name, cb in self.builtin.items():
            cb.blockSignals(True)
            cb.setChecked(name in active)
            cb.blockSignals(False)
        self.outer.blockSignals(True)
        self.outer.setValue(self.hud.outer if self.hud.outer is not None else self.game.minimap_outer)
        self.outer.blockSignals(False)
        while self.custom_box.count():
            item = self.custom_box.takeAt(0)
            if item.widget():
                item.widget().deleteLater()
        for c in self.hud.custom:
            row = QWidget()
            lay = QHBoxLayout(row)
            lay.setContentsMargins(0, 0, 0, 0)
            sw = QLabel()
            sw.setFixedSize(18, 18)
            sw.setStyleSheet(f"background: rgb{tuple(c.rgb)}; border-radius: 5px; border: 1px solid {ui.BORDER};")
            lay.addWidget(sw)
            lay.addWidget(QLabel(c.name), 1)
            rm = QPushButton("Remove")
            rm.setStyleSheet("padding: 3px 10px; font-weight: 500;")
            rm.clicked.connect(lambda _=False, n=c.name: self._remove_custom(n))
            lay.addWidget(rm)
            self.custom_box.addWidget(row)

    def _set_mode(self, mode: str) -> None:
        self.mode = mode
        self.canvas.drag_rect = None
        self._drag_start = None

    def _on_builtin_toggled(self) -> None:
        self.hud.colors = [n for n, cb in self.builtin.items() if cb.isChecked()]
        self._render()

    def _on_outer(self, v: float) -> None:
        self.hud.outer = round(float(v), 3)
        self._render()

    def _remove_custom(self, name: str) -> None:
        self.hud.custom = [c for c in self.hud.custom if c.name != name]
        self._sync_controls()
        self._render()

    def _reset(self) -> None:
        self.roi = tuple(self.game.minimap_roi)
        self.hud = HudOverrides()
        self._sync_controls()
        self._render()

    # ------------------------------------------------------------ mouse
    def _frame_px(self, canvas: FrameCanvas, x: float, y: float) -> tuple[float, float]:
        if canvas is self.zoom:
            ox, oy, sx, sy = self._zoom_origin
            return ox + x / sx, oy + y / sy
        return x, y

    def _press(self, canvas: FrameCanvas, x: float, y: float) -> None:
        fx, fy = self._frame_px(canvas, x, y)
        fh, fw = self.frame.shape[:2]
        if self.mode == MODE_BOX:
            if canvas is self.canvas:
                self._drag_start = (fx, fy)
            return
        if self.mode == MODE_ARROW:
            self.hud.center = tuple(round(v, 4) for v in frame_to_box(fx, fy, (fw, fh), self.roi))
            self._render()
            return
        # MODE_COLOR
        ranges, rgb = sample_color(self.frame, int(fx), int(fy))
        if len(self.hud.custom) >= MAX_CUSTOM_COLORS:
            self.hud.custom.pop(0)
        self.hud.custom.append(CustomColor(self.hud.next_custom_name(), ranges, rgb))
        self._sync_controls()
        self._render()

    def _move(self, canvas: FrameCanvas, x: float, y: float) -> None:
        if self.mode == MODE_BOX and canvas is self.canvas and self._drag_start is not None:
            sx, sy = self._drag_start
            self.canvas.drag_rect = QRectF(min(sx, x), min(sy, y), abs(x - sx), abs(y - sy))
            self.canvas.update()

    def _release(self, canvas: FrameCanvas, x: float, y: float) -> None:
        if self.mode != MODE_BOX or canvas is not self.canvas or self._drag_start is None:
            return
        fh, fw = self.frame.shape[:2]
        sx, sy = self._drag_start
        self._drag_start, self.canvas.drag_rect = None, None
        box = normalize_box(sx / fw, sy / fh, x / fw, y / fh)
        if box is not None:
            self.roi = box
        self._render()

    # ------------------------------------------------------------ drawing
    def _tick(self) -> None:
        if self.live.isChecked() and self.frame_source is not None and self._drag_start is None:
            f = self.frame_source()
            if f is not None:
                self.frame = f
                self._render()

    def _render(self) -> None:
        minimap, _ = self.game.vision(self.roi, self.hud)
        result = check(self.frame, minimap)
        out = draw_overlay(self.frame, result.reading)
        self.canvas.set_image(_qimage(out))
        x0, y0, x1, y1 = result.reading.roi_px
        crop = out[y0:y1, x0:x1]
        if crop.size:
            ch, cw = crop.shape[:2]
            s = min(self.zoom.width() / cw, self.zoom.height() / ch)
            big = cv2.resize(crop, (max(1, int(cw * s)), max(1, int(ch * s))), interpolation=cv2.INTER_NEAREST)
            self._zoom_origin = (x0, y0, big.shape[1] / cw, big.shape[0] / ch)
            self.zoom.set_image(_qimage(big))
        color = ui.SUCCESS if result.ok else ui.WARN
        self.status.setText(f"<span style='color:{color}; font-weight:700'>"
                            f"{'●' if result.ok else '○'}</span> {result.message}")

    def done(self, r: int) -> None:
        self._timer.stop()
        super().done(r)
