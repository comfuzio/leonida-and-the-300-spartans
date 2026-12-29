"""The widgets of ui.py, drawn without a screen."""

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from types import SimpleNamespace as NS

import pytest
from PySide6.QtGui import QColor, QImage
from PySide6.QtWidgets import QApplication

import ui


@pytest.fixture(scope="module", autouse=True)
def app():
    a = QApplication.instance() or QApplication([])
    yield a


def colour(widget, x, y):
    return widget.grab().toImage().pixelColor(x, y).getRgb()[:3]


def test_the_picture_keeps_its_shape_and_a_message_replaces_it():
    v = ui.VideoView()
    v.resize(800, 800)
    img = QImage(160, 90, QImage.Format.Format_RGB888)
    img.fill(QColor(200, 30, 30))
    v.set_image(img)
    assert colour(v, 400, 400) == (200, 30, 30)
    assert colour(v, 400, 100) == QColor("#05070a").getRgb()[:3]  # bars above and below
    v.set_message("No window")
    assert v._img is None and colour(v, 100, 400) == QColor("#05070a").getRgb()[:3]
    v.set_image(QImage())  # an empty picture is no reason to crash
    v.grab()


@pytest.mark.parametrize("live", (True, False))
def test_the_controller_shows_what_is_pressed(live):
    p = ui.PadView()
    rest = NS(lx=0.0, ly=0.0, rx=0.0, ry=0.0, lt=0.0, rt=0.0, buttons=[])
    p.set_state(rest, live)
    before = p.grab().toImage()
    p.set_state(NS(**{**vars(rest), "lx": 1.0, "rt": 1.0, "buttons": ["A", "DPAD_UP", "L3"]}), live)
    after = p.grab().toImage()
    assert before != after and p.buttons == {"A", "DPAD_UP", "L3"}
    p.set_state(rest, live)
    assert p.grab().toImage() == before


def test_the_log_escapes_text_and_stays_short():
    log = ui.LogView()
    log.add("ERROR <b>bold</b>\nREASON: a < b\nplain <i>")
    text = log.toPlainText()
    assert "<b>bold</b>" in text and "a < b" in text and "plain <i>" in text
    assert log.isReadOnly() and log.maximumBlockCount() == 4000


def test_pill_tile_card_and_theme(app):
    pill, tile = ui.Pill("ok", "ok"), ui.StatTile("Speed")
    pill.set("lost", "danger")
    tile.set("12", "ms", "#ff0000")
    assert pill.text() == "LOST" and pill.property("kind") == "danger"
    assert tile.value.text() == "12" and tile.sub.text() == "ms" and "#ff0000" in tile.value.styleSheet()
    assert ui.Card("Title").body.count() == 1 and ui.Card().body.count() == 0
    assert ui.mono_font(10).pointSizeF() == 10
    before = app.styleSheet()
    ui.apply_theme(app)
    assert "{" in app.styleSheet()
    ui.style_title_bar(tile)
    app.setStyleSheet(before)
