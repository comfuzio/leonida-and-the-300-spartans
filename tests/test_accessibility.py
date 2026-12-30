"""The whole app by keyboard, a name for every control, and colours that can be told apart (WCAG 2.2: 4.5 : 1 for text, 3 : 1 for edges)."""

import re

import numpy as np
import pytest
from PySide6.QtCore import QEvent, Qt
from PySide6.QtGui import QAccessible, QImage, QKeyEvent
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QAbstractSpinBox, QApplication, QComboBox, QWidget

import about
import criminal_profile
import game_editor
import lab
import night
import notes_dialog
import profile_dialog
import reports
import setup_dialog
import ui
from calibrate_dialog import MODE_BOX, CalibrationDialog, FrameCanvas
from calibration import HudOverrides
from learned import LearnedSteps
from profiles import GAME_PROFILES
from test_first_use import window  # noqa: F401 - a fixture


# ------------------------------------------------------------------ contrast
def light(colour):
    v = [int(colour[i:i + 2], 16) / 255 for i in (1, 3, 5)]
    v = [x / 12.92 if x <= 0.03928 else ((x + 0.055) / 1.055) ** 2.4 for x in v]
    return 0.2126 * v[0] + 0.7152 * v[1] + 0.0722 * v[2]


def contrast(a, b):
    a, b = sorted((light(a), light(b)), reverse=True)
    return (a + 0.05) / (b + 0.05)


def over(colour, share, ground):
    return "#" + "".join(f"{round(int(colour[i:i + 2], 16) * share + int(ground[i:i + 2], 16) * (1 - share)):02x}" for i in (1, 3, 5))


@pytest.mark.parametrize("name", ("TEXT", "MUTED", "QUIET", "ACCENT", "WARN", "SUCCESS", "INFO", "VIOLET"))
def test_text_can_be_read_on_every_surface(name):
    assert min(contrast(getattr(ui, name), g) for g in (ui.BG, ui.SURFACE, ui.SURFACE_2, ui.SURFACE_3)) >= 4.5


def test_the_other_colours():
    assert min(contrast(ui.DANGER, g) for g in (ui.BG, ui.SURFACE, ui.SURFACE_2)) >= 4.5
    assert min(contrast(ui.EDGE, g) for g in (ui.BG, ui.SURFACE, ui.SURFACE_2)) >= 3.0  # check boxes, fields
    assert contrast("#ffffff", "#dc2626") >= 4.5 and contrast("#04211d", ui.ACCENT) >= 4.5
    pills = re.findall(r'pill\[kind="\w+"\]\s*{{ background: rgba\((\d+),(\d+),(\d+),([\d.]+)\);\s*color: ({\w+}|#\w+)', ui.QSS)
    assert len(pills) == 5
    for r, g, b, share, colour in pills:
        colour = getattr(ui, colour[1:-1]) if colour[0] == "{" else colour
        assert contrast(colour, over(f"#{int(r):02x}{int(g):02x}{int(b):02x}", float(share), ui.BG)) >= 4.5


def test_what_is_too_weak_to_read_is_only_used_for_what_is_off():
    for line in ui.QSS.splitlines():
        if re.search(r"[{; ]color: {FAINT}", line):
            assert ":disabled" in line, line


def test_the_pages_that_open_in_the_browser():
    """The morning report has a light and a dark theme; the others are dark."""
    text = open(night.__file__, encoding="utf-8").read().replace(":#fff;", ":#ffffff;")
    themes = [dict(re.findall(r"--(\w+):\s*(#[0-9a-fA-F]{6})", block)) for block in re.findall(r":root\s*{{(.*?)}}", text, re.S)]
    assert len(themes) == 2
    for t in themes:
        for name in ("fg", "dim", "ok", "no", "link"):
            assert contrast(t[name], t["bg"]) >= 4.5, (name, t)
    for m in (reports, lab):
        for colour in re.findall(r"[^-]color:(#[0-9a-f]{6})", open(m.__file__, encoding="utf-8").read()):
            assert contrast(colour, "#0b0d12") >= 4.5, (m.__name__, colour)


# ------------------------------------------------------------------ names and keyboard
def named(top):
    """Everything in it that takes the keyboard and has no name."""
    out = []
    for x in top.findChildren(QWidget):
        inside = isinstance(x.parentWidget(), (QAbstractSpinBox, QComboBox))  # the field in a spin box: the box has the name
        if x.focusPolicy() & Qt.FocusPolicy.TabFocus and x.isVisibleTo(top) and not inside:
            i = QAccessible.queryAccessibleInterface(x)
            if not i.text(QAccessible.Text.Name).strip():
                out.append((type(x).__name__, x.objectName(), x.toolTip()[:40]))
    return out


def test_every_control_has_a_name(window):  # noqa: F811
    w = window()
    w.show()
    for i in range(w.tabs.count()):
        w.tabs.setCurrentIndex(i)
        window.qt.processEvents()
        assert named(w) == [], w.tabs.tabText(i)


@pytest.mark.parametrize("tab", range(7))
def test_tab_reaches_everything_and_never_gets_stuck(window, tab):  # noqa: F811
    w = window()
    w.show()
    w.activateWindow()
    w.tabs.setCurrentIndex(tab)
    window.qt.processEvents()
    bar = w.tabs.tabBar()
    bar.setFocus()
    seen = set()
    for _ in range(150):
        QTest.keyClick(QApplication.focusWidget(), Qt.Key.Key_Tab)
        now = QApplication.focusWidget()
        seen.add(now)
        if now is bar:
            break
    else:
        pytest.fail(f"stuck at {now}")
    want = {x for x in w.findChildren(QWidget) if x.focusPolicy() & Qt.FocusPolicy.TabFocus and x.isVisible() and x.isEnabled()
            and x.focusProxy() is None and not isinstance(x.parentWidget(), (QAbstractSpinBox, QComboBox))}
    assert want - seen == set() and {w.start_btn, w.estop_btn, w.log_view} <= seen


def dialogs(tmp_path):
    game = GAME_PROFILES["gta_vi"]
    db = LearnedSteps(tmp_path / "l.db")
    yield about.AboutDialog(None, True, False)
    yield game_editor.GameEditor(None, set())
    yield notes_dialog.NotesDialog(db, "G", "Game")
    yield profile_dialog.ProfileDialog(book=criminal_profile.Book.load(tmp_path / "p.json"))
    yield CalibrationDialog(game, np.zeros((576, 1024, 3), np.uint8), game.minimap_roi, HudOverrides())
    d = setup_dialog.SetupDialog(None, lambda: None, lambda: None)
    d._show([setup_dialog.Row("pad", "Controller", "bad", "Install it", "winget install x")], 0)
    yield d


def test_the_other_windows(tmp_path):
    qt = QApplication.instance() or QApplication([])
    ui.apply_theme(qt)
    for d in dialogs(tmp_path):
        d.show()
        qt.processEvents()
        name = type(d).__name__
        assert named(d) == [], name
        need = d.minimumSizeHint()
        assert need.height() <= 640 and need.width() <= 1280, (name, need)
        d.activateWindow()
        d.setFocus()
        d.focusNextChild()
        first, n = d.focusWidget(), 0
        while n < 100 and (n == 0 or d.focusWidget() is not first):
            QTest.keyClick(d.focusWidget(), Qt.Key.Key_Tab)
            n += 1
        assert n < 100, name
        d.close()
        d.deleteLater()


def key(widget, code, mods=Qt.KeyboardModifier.NoModifier):
    widget.keyPressEvent(QKeyEvent(QEvent.Type.KeyPress, code, mods))


def test_the_minimap_box_is_drawn_with_the_keyboard():
    qt = QApplication.instance() or QApplication([])
    game = GAME_PROFILES["gta_vi"]
    d = CalibrationDialog(game, np.zeros((576, 1024, 3), np.uint8), game.minimap_roi, HudOverrides())
    d._set_mode(MODE_BOX)
    before = d.roi
    shift = Qt.KeyboardModifier.ShiftModifier
    for _ in range(10):
        key(d.canvas, Qt.Key.Key_Left, shift)
    key(d.canvas, Qt.Key.Key_Space)
    for _ in range(8):
        key(d.canvas, Qt.Key.Key_Right, shift)
        key(d.canvas, Qt.Key.Key_Down, shift)
    key(d.canvas, Qt.Key.Key_Space)
    assert d.roi != before and d.roi == pytest.approx((0.2, 0.5, 0.44, 0.74), abs=0.01)
    d.close()
    qt.processEvents()


def test_the_cross_stays_in_the_picture_and_lets_go_when_the_focus_leaves():
    qt = QApplication.instance() or QApplication([])
    c, got = FrameCanvas(100, 100), []
    c.set_image(QImage(200, 100, QImage.Format.Format_RGB888))
    c.released.connect(lambda *p: got.append(p))
    for _ in range(40):
        key(c, Qt.Key.Key_Right, Qt.KeyboardModifier.ShiftModifier)
    key(c, Qt.Key.Key_Space)
    from PySide6.QtGui import QFocusEvent
    c.focusOutEvent(QFocusEvent(QEvent.Type.FocusOut))
    assert got == [(199.0, 49.5)]
    qt.processEvents()
