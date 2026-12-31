"""The Linux side of the capture, with a pretended X server."""

import sys
import time
from types import ModuleType
from types import SimpleNamespace as NS

import numpy as np
import pytest

import capture
import capture_x11 as x11

VIEWABLE = 2


class Window:
    def __init__(self, server, wid):
        self.server, self.id = server, wid

    @property
    def data(self):
        return self.server.windows[self.id]  # KeyError: like the X server's BadWindow

    def get_full_property(self, atom, _type):
        value = self.data.get(atom)
        return None if value is None else NS(value=value)

    def get_wm_name(self):
        return self.data.get("old name")

    def get_attributes(self):
        return NS(map_state=self.data.get("map", VIEWABLE))

    def get_geometry(self):
        return NS(width=self.data["size"][0], height=self.data["size"][1])


class Root(Window):
    def translate_coords(self, win, _x, _y):
        return NS(x=win.data["at"][0], y=win.data["at"][1])

    def query_tree(self):
        return NS(children=[NS(id=w, query_tree=lambda: NS(children=[])) for w in self.server.windows if w != 0])

    def send_event(self, event, event_mask):
        self.server.sent.append(event)


@pytest.fixture
def server(monkeypatch):
    s = NS(sent=[], windows={
        0: {"_NET_CLIENT_LIST": [1, 2, 3], "_NET_ACTIVE_WINDOW": [2]},
        1: {"_NET_WM_NAME": "Chiaki ü".encode(), "size": (1280, 720), "at": (-1920, 10), "_NET_WM_PID": [999999]},
        2: {"old name": b"OBS", "size": (0, 0), "at": (0, 0)},
        3: {"_NET_WM_NAME": b"small", "size": (9, 9), "at": (0, 0), "_NET_WM_STATE": ["_NET_WM_STATE_HIDDEN"]}})
    display = NS(intern_atom=lambda n: n, screen=lambda: NS(root=Root(s, 0)), flush=lambda: None,
                 create_resource_object=lambda _k, wid: Window(s, wid))
    lib, protocol = ModuleType("Xlib"), ModuleType("Xlib.protocol")
    lib.X = NS(IsViewable=VIEWABLE, AnyPropertyType=0, CurrentTime=0, SubstructureRedirectMask=1, SubstructureNotifyMask=2)
    protocol.event = NS(ClientMessage=lambda **kw: kw)
    for name, module in (("Xlib", lib), ("Xlib.protocol", protocol)):
        monkeypatch.setitem(sys.modules, name, module)
    monkeypatch.setattr(x11, "_display", display)
    monkeypatch.setattr(x11, "_atoms", {})
    monkeypatch.setattr(x11, "_warned", False)
    return s


def test_the_windows(server):
    assert x11.list_windows() == [(1, "Chiaki ü"), (2, "OBS")]  # not the minimised one
    del server.windows[0]["_NET_CLIENT_LIST"]  # no window manager that keeps a list
    assert x11.list_windows() == [(1, "Chiaki ü"), (2, "OBS")]


def test_where_a_window_is(server):
    assert x11.client_rect_on_screen(1) == (-1920, 10, 1280, 720)
    assert x11.client_rect_on_screen(2) is None  # no size
    server.windows[1]["at"], server.windows[1]["size"] = (0, 0), (800, 600)
    assert x11.client_rect_on_screen(1) == (0, 0, 800, 600)


def test_minimised_and_closed(server):
    assert x11.window_minimised(3) and not x11.window_minimised(1)
    server.windows[1]["map"] = 0
    assert x11.window_minimised(1) and x11.window_alive(1)
    del server.windows[1]
    assert not x11.window_alive(1) and x11.window_minimised(1) and x11.client_rect_on_screen(1) is None


def test_the_active_window_and_its_program(server):
    assert x11.foreground_window() == 2
    assert x11.window_process(2) == (0, "") and x11.window_process(1) == (999999, "")
    assert x11.focus_window(1) and server.sent[0]["client_type"] == "_NET_ACTIVE_WINDOW"
    del server.windows[0]["_NET_ACTIVE_WINDOW"]
    assert x11.foreground_window() is None


def test_without_an_x_server_it_says_so_once(monkeypatch, server, caplog):
    monkeypatch.setattr(x11, "_display", None)
    monkeypatch.delenv("DISPLAY", raising=False)
    assert x11.list_windows() == [] == x11.list_windows() and len(caplog.records) == 1
    assert x11.window_minimised(1) and not x11.window_alive(1) and not x11.GlobalHotkey(print).start()


# ------------------------------------------------------------- the picture of one window
BLUE = (200, 100, 20)


@pytest.fixture
def reader(monkeypatch, server):
    """Reads the pretended window 1, which is one colour."""
    r = NS(closed=False, fail=None, grabs=0)

    def grab(area):
        r.grabs += 1
        if r.fail:
            raise r.fail
        return bytearray(bytes((*BLUE, 0)) * (area["width"] * area["height"]))
    r.grab, r.close = grab, lambda: setattr(r, "closed", True)
    kept = r.kept = []
    monkeypatch.setattr(x11, "_window_reader", lambda _wid: r)
    monkeypatch.setattr(x11, "_keep_picture", lambda _wid, on: kept.append(on) or True)
    return r


def _until(true, seconds=5.0):
    end = time.monotonic() + seconds
    while not true() and time.monotonic() < end:
        time.sleep(0.005)
    return true()


def test_a_window_is_read_until_it_is_closed(reader, server):
    s = x11.open_stream(1, 640, capture.crop_frac, capture.resize_max_width)
    frame = s.latest()
    assert frame.shape == (360, 640, 3) and tuple(frame[5, 5]) == BLUE  # there at once
    assert frame.detail.shape[2] == frame.corner.shape[2] == frame.phone.shape[2] == 3  # the sharp parts too
    assert s.newest.wait(s.frame_t, 5)
    del server.windows[1]
    reader.fail = OSError("no such window")
    assert _until(lambda: s.closed and reader.closed) and reader.kept == [True, False]
    s.stop()


def test_a_window_that_gets_another_size(reader, server):
    s = x11.open_stream(1, 640, capture.crop_frac, capture.resize_max_width)
    s.auto_crop, s.crop = True, (0.0, 0.0, 0.5, 1.0)
    assert _until(lambda: s.latest().shape == (720, 640, 3))
    server.windows[1]["size"] = (320, 200)
    assert _until(lambda: s.resized == 1 and s.latest().shape == (200, 320, 3)) and s.crop is None
    s.stop()
    assert reader.closed and not s._thread.is_alive()


def test_a_minimised_window_comes_back(reader, server, caplog):
    s = x11.open_stream(1, 640, capture.crop_frac, capture.resize_max_width)
    server.windows[1]["map"] = 0
    reader.fail = OSError("not on the screen")
    n = reader.grabs
    assert _until(lambda: reader.grabs > n + 1) and not s.closed and not caplog.records
    server.windows[1]["map"], reader.fail = VIEWABLE, None
    s.latest()
    assert s.newest.wait(s.frame_t, 5)
    s.stop()


def test_what_cannot_be_read_is_copied_from_the_screen(reader, monkeypatch):
    reader.fail = OSError("refused")
    monkeypatch.setattr(capture, "_plat", x11)
    monkeypatch.setattr(capture.mss, "MSS", lambda: NS(close=lambda: None))
    cap = capture.WindowCapture(("Chiaki",))
    assert cap._open() and cap.backend.startswith("screen copy") and reader.closed and reader.kept == [True, False]


def test_a_desktop_that_keeps_the_pictures_is_not_asked(server, monkeypatch):
    monkeypatch.setenv("XDG_SESSION_TYPE", "wayland")
    monkeypatch.setattr(x11, "_d", lambda: pytest.fail("asked"))
    assert not x11._keep_picture(1, True)


def test_asobi_is_looked_for():
    assert "Asobi" in x11.DEFAULT_WINDOW_TITLES


def test_black_for_a_while_is_said_but_not_a_loading_screen():
    watch, black = capture.BlackWatch(8), np.zeros((90, 160, 3), np.uint8)
    picture = black.copy()
    picture[40:60, 40:90] = 90
    assert [watch.black(black, t) for t in (0, 7.9, 8.0)] == [False, False, True]
    assert not watch.black(picture, 9) and not watch.black(black, 10) and watch.black(black, 18)
