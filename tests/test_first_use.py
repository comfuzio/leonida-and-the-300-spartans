"""What people touch first: no key, no controller, a wrong capture device, other languages, enlarged screens, odd folders."""

import shutil
import threading
import time
from types import SimpleNamespace as NS

import numpy as np
import pytest
from PySide6.QtCore import QSettings
from PySide6.QtWidgets import QApplication

import app
import capture
import secrets_store
import traffic
import ui


@pytest.fixture
def window(tmp_path, monkeypatch):
    qt = QApplication.instance() or QApplication([])
    ui.apply_theme(qt)
    ini = str(tmp_path / "s.ini")
    monkeypatch.setattr(app, "QSettings", lambda *_: QSettings(ini, QSettings.Format.IniFormat))
    monkeypatch.setattr(app.MainWindow, "check_for_updates", lambda *_a, **_k: None)
    monkeypatch.setattr(app, "GlobalHotkey", lambda _f: NS(start=lambda: True, stop=lambda: None))
    monkeypatch.setattr(secrets_store, "load_key", lambda *_: None)
    made = []

    def make(**saved):
        s = QSettings(ini, QSettings.Format.IniFormat)
        for k, v in saved.items():
            s.setValue(k, v)
        s.sync()
        w = app.MainWindow()
        w._stop_preview()
        made.append(w)
        return w
    make.qt = qt
    yield make
    for w in made:
        w.close()


# ------------------------------------------------------------------ enlarged screens
@pytest.mark.parametrize("size", ((1536, 800), (1280, 640), (1097, 560)), ids=("125 %", "150 %", "175 %"))
def test_everything_is_on_a_laptop_screen_that_is_enlarged(window, size):
    w = window()
    w.resize(*size)
    w.show()
    window.qt.processEvents()
    assert (w.width(), w.height()) == size
    for b in (w.start_btn, w.pause_btn, w.stop_btn, w.estop_btn, w.dry_run, w.tabs):
        at = b.mapTo(w, b.rect().bottomRight())
        assert at.x() < size[0] and at.y() < size[1], b.objectName()
    for i in range(w.tabs.count()):
        w.tabs.setCurrentIndex(i)
        window.qt.processEvents()
        page = w.tabs.currentWidget()
        assert page.width() <= page.parentWidget().width(), w.tabs.tabText(i)  # nothing is cut off at the side


def test_the_tabs_are_found_by_what_is_on_them(window):
    w = window()
    for page, name in ((w.claude_tab, "AI"), (w.behaviour_tab, "Behaviour"), (w.lab_tab, "Lab")):
        w.tabs.setCurrentWidget(page)
        assert w.tabs.currentWidget() is page and w.tabs.tabText(w.tabs.currentIndex()) == name
    assert w.tabs.tabText(w.tabs.indexOf(w.combo.parentWidget())) == "Controls"
    assert w.tabs.indexOf(w.start_btn) == -1


# ------------------------------------------------------------------ the capture card
def test_a_card_that_cannot_be_opened_does_not_stop_the_window(monkeypatch):
    who = []

    def slow(self):
        who.append(threading.current_thread().name)
        self.error = "taken by another program"
        self._stop.wait(1.0)
        return False
    monkeypatch.setattr(capture.CardCapture, "_open", slow)
    c, t = capture.CardCapture("Card"), time.perf_counter()
    for _ in range(20):
        assert c.grab() is None
    assert time.perf_counter() - t < 0.5
    time.sleep(0.1)
    c.close()
    assert c.error and set(who) == {"CardCapture"} and c.grab() is None


def test_an_unplugged_card_stays_chosen_and_a_new_one_appears(window, monkeypatch):
    import window_build
    there = []
    monkeypatch.setattr(window_build, "list_capture_devices", lambda: list(there))
    w = window(source="card:HD60 X")
    assert w._source() == "card:HD60 X"
    there += ["HD60 X", "Other"]
    w.source.look()
    assert [w.source.itemData(i) for i in range(w.source.count())] == ["window", "card:HD60 X", "card:Other"]


# ------------------------------------------------------------------ folders and languages
def test_the_car_recognition_loads_from_any_folder(tmp_path):
    folder = tmp_path / "Παναγιώτης Müller 1"
    folder.mkdir()
    file = shutil.copy(traffic.MODEL_FILE, folder / "model.onnx")
    assert traffic.Detector(folder / "model.onnx")(np.zeros((360, 640, 3), np.uint8)) == [] and file


@pytest.mark.parametrize("bad", ("sk-ant-api03-" + "a" * 40 + "Α", "sk-ant-api03 " + "a" * 40, "my key: sk-ant-" + "a" * 40, "sk-ant-" + "a" * 20 + "\n" + "a" * 30))
def test_a_key_with_foreign_letters_or_text_is_refused(bad):
    assert not secrets_store.looks_like_key(bad) and not secrets_store.looks_like_key(bad.replace("sk-ant-", "sk-"), "openai")
    assert secrets_store.looks_like_key("  sk-ant-api03-" + "a" * 40 + "\n")


# ------------------------------------------------------------------ no key, no controller
class Box:
    """Message boxes that note what they say, and press the button with this text."""

    said, press = [], ""

    def __init__(self, *args, **_kw):
        self.buttons, self.text = [], " ".join(str(a) for a in args[1:])
        Box.said.append(self.text)

    def setInformativeText(self, text):
        Box.said.append(text)

    def addButton(self, text, _role):
        self.buttons.append(NS(text=text))
        return self.buttons[-1]

    def exec(self):
        pass

    def clickedButton(self):
        return next(b for b in self.buttons if b.text == Box.press)


@pytest.fixture
def boxes(monkeypatch):
    from PySide6.QtWidgets import QMessageBox
    import window_ai
    import window_pad
    Box.said, Box.press = [], ""
    for name in ("Icon", "ButtonRole", "StandardButton"):
        monkeypatch.setattr(Box, name, getattr(QMessageBox, name), raising=False)
    for name in ("warning", "information", "critical"):
        monkeypatch.setattr(Box, name, staticmethod(lambda _p, *text: Box.said.append(" ".join(map(str, text)))), raising=False)
    monkeypatch.setattr(Box, "question", staticmethod(lambda *_: QMessageBox.StandardButton.Yes), raising=False)
    for m in (app, window_ai, window_pad):
        monkeypatch.setattr(m, "QMessageBox", Box)
    return Box


def test_start_without_a_key_says_what_to_do(window, boxes, monkeypatch):
    monkeypatch.setattr(secrets_store, "env_key_present", lambda *_: False)
    w = window()
    w.on_start()
    assert "Enter an objective" in boxes.said[-1] and w.agent is None
    w.objective.setText("Find the hidden boat")
    boxes.press = "Add key"
    w.on_start()
    assert any("No Claude API key" in t for t in boxes.said) and w.agent is None
    assert w.tabs.currentWidget() is w.claude_tab


def test_start_without_the_controller_program_sends_nothing(window, boxes, monkeypatch):
    import window_pad

    class NoPad:
        """What controller.py gives when neither VIIPER nor its driver is there."""
        dry_run, lost, error, hint, pad_type = True, False, "VIIPER is not running", "Install VIIPER", "viiper:dualsense"

        def __init__(self, **_kw):
            pass

        def close(self):
            pass

        release_all = close
    monkeypatch.setattr(window_pad, "Controller", NoPad)
    monkeypatch.setattr(app.MainWindow, "_watch_player", lambda *_: None)
    w = window()
    w.objective.setText("Go to the nearest gym")
    w.dry_run.setChecked(False)
    boxes.press = "Cancel"
    w.on_start()
    assert w.agent is None and any("Install VIIPER" in t for t in boxes.said)


def test_a_black_picture_is_no_green_sign(window, monkeypatch):
    w = window()
    dark = np.zeros((576, 1024, 3), np.uint8)
    shown = NS(frame=dark)
    w._preview_cap = NS(grab=lambda: shown.frame, crop=(0, 0, 1, 1), crop_detected=False, source_name="Asobi",
                        backend="test", close=lambda: None)
    w._preview_logged, w._preview_dark, w._preview_black = None, False, capture.BlackWatch(0.0)
    w._preview_tick()
    assert w.capture_pill.text() == "BLACK PICTURE"
    shown.frame = dark + 90
    w._preview_tick()
    assert w.capture_pill.text() == "ASOBI" and w.capture_pill.property("kind") == "ok"


def test_lists_have_an_arrow_and_long_names_end_in_dots(window):
    for name in ("arrow_down.png", "arrow_down_off.png", "leonida.ico"):
        assert (ui.ASSETS / name).is_file()
    w = window()
    box = w.model
    box.resize(220, 36)
    box.clear()
    box.addItem("claude-sonnet-5-6   ·   balanced · recommended   ·   a price")
    seen = []
    metrics = box.fontMetrics()
    box.fontMetrics = lambda: NS(elidedText=lambda *a: seen.append(metrics.elidedText(*a)) or seen[-1])
    box.grab()
    assert seen and seen[-1].endswith("…") and box.currentText().endswith("a price")
