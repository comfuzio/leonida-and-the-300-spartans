"""Check my setup: every row good and bad, and a new user's way from the first start to the controller test. Nothing
here looks at the real PC: all answers are made up."""

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import time
from types import SimpleNamespace as NS

import numpy as np
import pytest
from PySide6.QtCore import QSettings
from PySide6.QtGui import QGuiApplication
from PySide6.QtWidgets import QApplication, QLabel, QPushButton

import capture
import setup_check as sc
import viiper_pad
from setup_check import BAD, GOOD, LOOK, Facts
from setup_dialog import SetupDialog

PICTURE = np.full((90, 160, 3), 90, np.uint8)
FINE = dict(platform="win32", titles=("PS Remote Play",), frame=PICTURE, minimap=True, viiper="0.10.1",
            viiper_exe="C:/V/viiper.exe", driver_installed=True, driver_ready=True, window="PS Remote Play",
            client="PS Remote Play", pads=(), key=True)
LINUX = dict(platform="linux", viiper_exe="", driver_installed=False, driver_ready=False)


@pytest.fixture(scope="module", autouse=True)
def app():
    yield QApplication.instance() or QApplication([])


def row(which, /, **kw):
    return next(r for r in sc.rows(Facts(**{**FINE, **kw})) if r.key == which)


def test_all_good():
    rs = sc.rows(Facts(**FINE))
    assert [r.level for r in rs] == [GOOD] * 6 and sc.ready(rs) and not any(r.command for r in rs)


@pytest.mark.parametrize("change, level, says, command", (
    (dict(viiper=None, viiper_exe="", driver_installed=False, driver_ready=False), BAD, "not installed",
     "winget install Alia5.VIIPER"),
    (dict(viiper=None, driver_ready=False), BAD, "Restart Windows", ""),
    (dict(driver_ready=False), BAD, "Restart Windows", ""),
    (dict(driver_installed=False, driver_ready=False), BAD, "driver it needs is missing", '& "C:/V/viiper.exe" install'),
    (dict(viiper=None), BAD, "not running", ""),
    (dict(viiper=None, viiper_error="VIIPER sent an unexpected reply"), BAD, "start it again", ""),
    (dict(viiper="0.9.8"), LOOK, "old", sc.UPDATE_CMD),
    (dict(viiper="v0.10.0-rc1"), GOOD, "running", ""),
    (dict(viiper="dev"), GOOD, "running", ""),
    (dict(pad_type="ds4", viiper=None), LOOK, "ViGEmBus", ""),
    (dict(LINUX), GOOD, "running", ""),
    (dict(LINUX, viiper=None), BAD, viiper_pad.LINUX_START_CMD, viiper_pad.LINUX_INSTALL_CMD),
    (dict(LINUX, linux_fix=("The kernel module is not loaded.", "sudo modprobe x")), BAD, "kernel module", "sudo modprobe x"),
    (dict(LINUX, pad_type="xbox", uinput=True), GOOD, "Linux lets", ""),
    (dict(LINUX, pad_type="xbox"), BAD, "terminal", sc.UINPUT_CMD),
))
def test_the_controller_program(change, level, says, command):
    r = row("pad", **change)
    assert (r.level, r.command) == (level, command) and says in r.text


@pytest.mark.parametrize("change, level, says", (
    ({}, GOOD, "PS Remote Play"),
    (dict(client=""), BAD, "PS Remote Play"),
    (dict(client="", platform="linux"), BAD, "chiaki-ng"),
    (dict(client="", card=True), BAD, "only brings the picture"),
))
def test_the_way_to_the_console(change, level, says):
    r = row("client", **change)
    assert r.level == level and says in r.text


def test_a_game_on_this_pc_needs_no_remote_play():
    assert "client" not in [r.key for r in sc.rows(Facts(**{**FINE, "pc_game": True, "client": ""}))]


@pytest.mark.parametrize("change, level, says", (
    ({}, GOOD, "arrives"),
    (dict(card=True, window=""), GOOD, "capture card"),
    (dict(frame=None, window=""), BAD, "Remote Play"),
    (dict(frame=None, window="", pc_game=True), BAD, "Start the game"),
    (dict(frame=None), BAD, "minimised"),
    (dict(frame=None, card=True, capture_error="In use."), BAD, "In use."),
    (dict(frame=np.zeros((90, 160, 3), np.uint8)), BAD, "black"),
    (dict(window=""), LOOK, "browser"),
))
def test_the_picture(change, level, says):
    r = row("picture", **change)
    assert r.level == level and says in r.text


def test_the_minimap():
    assert row("minimap").level == GOOD
    r = row("minimap", minimap=False)
    assert r.level == LOOK and "no game is running" in r.text


@pytest.mark.parametrize("change, level", (
    ({}, GOOD), (dict(pads=("DualSense",)), LOOK), (dict(pads=None), LOOK),
    (dict(pads=("DualSense",), own_pad_plugged=True), GOOD),  # that one is Leonida's
    (dict(pads=("DualSense", "Xbox"), own_pad_plugged=True), LOOK),
    (dict(pads=("DualSense",), copilot=True), GOOD), (dict(pads=(), copilot=True), GOOD),
))
def test_a_second_controller(change, level):
    assert row("pads", **change).level == level


@pytest.mark.parametrize("change, level, says", (
    ({}, GOOD, "saved"),
    (dict(key=False), LOOK, "does not play"),
    (dict(key=False, provider="custom", base_url="http://pc:1/v1"), LOOK, "own server"),
    (dict(local_ai=True, models=("qwen",)), GOOD, "free"),
    (dict(local_ai=True, models=()), LOOK, "no model"),
    (dict(local_ai=True), LOOK, "does not play"),
))
def test_the_ai(change, level, says):
    r = row("ai", **change)
    assert r.level == level and says in r.text


# ------------------------------------------------------------------ looking
@pytest.fixture
def pc(monkeypatch):
    """A PC where everything is there. No real registry, socket, controller or key."""
    import local_ai
    import secrets_store
    for name, answer in dict(installed_viiper="C:/V/viiper.exe", usbip_installed=True, usbip_ready=True,
                             controllers=("DualSense",)).items():
        monkeypatch.setattr(sc, name, lambda answer=answer: answer)
    monkeypatch.setattr(sc.os, "access", lambda *_: True)  # /dev/uinput, the usual way on Linux
    monkeypatch.setattr(sc, "find_app", lambda titles: next(iter(titles), ""))
    monkeypatch.setattr(viiper_pad, "version", lambda: "0.10.1")
    monkeypatch.setattr(viiper_pad, "attach_problem", lambda: ("no module", "modprobe"))
    monkeypatch.setattr(secrets_store, "resolve_key", lambda p: "key")
    monkeypatch.setattr(local_ai, "list_local_models", lambda url, kind, timeout: ["m"])
    return monkeypatch


def broken(*_a, **_k):
    raise OSError("broken")


def test_collect_asks_only_what_matters(pc):
    f = sc.collect(Facts(platform="win32", titles=("Viewer",)))
    assert (f.viiper, f.viiper_exe, f.driver_installed, f.driver_ready) == ("0.10.1", "C:/V/viiper.exe", True, True)
    assert (f.window, f.client, f.pads, f.key) == ("Viewer", capture.INPUT_CLIENT_TITLES[0], ("DualSense",), True)
    f = sc.collect(Facts(platform="linux", card=True, pc_game=True, local_ai=True, copilot=True, copilot_pads=("Mine",)))
    assert f.linux_fix == ("no module", "modprobe") and (f.window, f.client) == ("", "")
    assert f.pads == ("Mine",) and f.models == ("m",) and not f.key


def test_collect_survives_everything(pc):
    import local_ai
    import secrets_store
    for where, name in ((sc, "installed_viiper"), (sc, "usbip_installed"), (sc, "usbip_ready"), (sc, "controllers"),
                        (sc, "find_app"), (secrets_store, "resolve_key"), (local_ai, "list_local_models")):
        pc.setattr(where, name, broken)

    def off():
        raise viiper_pad.ViiperError(viiper_pad.INSTALL_HINT)
    pc.setattr(viiper_pad, "version", off)
    f = sc.collect(Facts(platform="win32"))
    assert f.viiper is None and not f.viiper_error and f.pads is None and not f.key
    assert [r.level for r in sc.rows(f)] == [BAD, BAD, BAD, LOOK, LOOK, LOOK]
    assert sc.collect(Facts(platform="linux", local_ai=True, provider="ollama")).models is None

    def odd():
        raise viiper_pad.ViiperError("Could not talk to VIIPER: timed out")
    pc.setattr(viiper_pad, "version", odd)
    assert "timed out" in sc.collect(Facts(platform="win32")).viiper_error


def test_a_browser_with_the_download_page_is_no_remote_play_app(monkeypatch):
    windows = {1: ("Download PS Remote Play", 5, "chrome"), 2: ("PS Remote Play check", os.getpid(), "leonida")}
    monkeypatch.setattr(capture, "list_windows", lambda: [capture.WindowInfo(k, v[0]) for k, v in windows.items()])
    monkeypatch.setattr(capture, "_plat", NS(window_process=lambda h: windows[h][1:]))
    assert sc.find_app(("PS Remote Play",)) == ""
    windows[3] = ("PS Remote Play", 7, "remoteplay")
    assert sc.find_app(("Asobi", " PS Remote Play ")) == "PS Remote Play"
    assert sc.find_app(("", " ")) == ""


# ------------------------------------------------------------------ the window
def wait_for(cond):
    end = time.monotonic() + 5
    while not cond() and time.monotonic() < end:
        QApplication.processEvents()
        time.sleep(0.005)
    assert cond()


def test_the_list_the_copy_button_and_checking_again():
    state, tested = dict(FINE, viiper=None, viiper_exe="", driver_installed=False, driver_ready=False,
                         window="<b>PS</b>"), []
    d = SetupDialog(None, lambda: Facts(**state), lambda: tested.append(1), collect=lambda f: f)
    d.check()
    assert not d.test_btn.isEnabled()
    wait_for(d.again_btn.isEnabled)
    assert not d.test_btn.isEnabled() and len(d.rows) == 6
    assert any("<b>PS</b>" in w.text() for w in d.findChildren(QLabel))  # shown as it is, not as HTML
    copy = [b for b in d.findChildren(QPushButton) if b.text() == "Copy"]
    assert len(copy) == 1
    kept = []
    QGuiApplication.clipboard().clear()
    copy[0].click()
    kept.append(QGuiApplication.clipboard().text())
    assert kept == [viiper_pad.INSTALL_CMD] and copy[0].text() == "Copied"
    state.update(FINE)  # installed in the meantime
    d.again_btn.click()
    wait_for(d.again_btn.isEnabled)
    assert d.test_btn.isEnabled() and all(r.level == GOOD for r in d.rows)
    d.test_btn.click()
    assert tested == [1] and d.isHidden()


def test_the_first_start_is_only_once(tmp_path):
    new = QSettings(str(tmp_path / "new.ini"), QSettings.Format.IniFormat)
    sc.note_first_start(new)
    assert sc.first_start(new) and not sc.first_start(new)
    sc.note_first_start(new)
    assert not sc.first_start(new)
    old = QSettings(str(tmp_path / "old.ini"), QSettings.Format.IniFormat)
    old.setValue("objective", "Go")
    sc.note_first_start(old)
    assert not sc.first_start(old)


def test_a_new_user_gets_to_the_controller_test(tmp_path, pc):
    import app as app_mod
    import capture
    import window_build
    import window_pad
    pressed = []

    class Pad:
        def __init__(self, dry_run=False, pad_type=""):
            self.dry_run, self.pad_type, self.lost, self.hint, self.error = dry_run, pad_type, False, "", None

        def hold(self, name):
            pressed.append(name)

        def release_all(self):
            pass

        close = release_all

    cap = NS(grab=lambda: PICTURE, set_fps=lambda f: None, close=lambda: None, crop=None, error=None, source_name="PS")
    ini = str(tmp_path / "new.ini")
    pc.setattr(app_mod, "QSettings", lambda *a: QSettings(ini, QSettings.Format.IniFormat))
    pc.setattr(app_mod, "make_capture", lambda *a, **k: cap)
    pc.setattr(window_build, "list_capture_devices", lambda: [])
    pc.setattr(app_mod, "GlobalHotkey", lambda cb: NS(start=lambda: True, stop=lambda: None))
    pc.setattr(window_pad, "Controller", Pad)
    pc.setattr(app_mod, "LOG_DIR", tmp_path)
    pc.setattr(window_build, "LOG_DIR", tmp_path)
    pc.setattr(capture, "focus_window", lambda *a, **k: "PS Remote Play")
    pc.setattr(app_mod.QMessageBox, "question", staticmethod(lambda *a, **k: app_mod.QMessageBox.StandardButton.Yes))
    pc.setattr(app_mod.MainWindow, "check_for_updates", lambda *a, **k: None)
    pc.setattr(sc, "controllers", lambda: ())
    pc.setattr(sc.sys, "platform", "win32")
    w = app_mod.MainWindow()
    try:
        w.first_start()
        wait_for(lambda: w._setup is not None and w._setup.test_btn.isEnabled())
        assert not pressed and w.controller is None  # the check itself plugs in nothing
        w._setup.test_btn.click()
        assert w.tabs.tabText(w.tabs.currentIndex()) == "Controls"
        w.dry_run.setChecked(False)
        w.test_press_btn.click()
        wait_for(lambda: pressed)
        assert pressed == ["START"]
    finally:
        w.close()
