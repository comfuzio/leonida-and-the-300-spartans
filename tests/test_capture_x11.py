"""The Linux side of the capture, with a pretended X server."""

import sys
from types import ModuleType
from types import SimpleNamespace as NS

import pytest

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
