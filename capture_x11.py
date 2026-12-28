"""Linux side of capture: window list and geometry via X11 (python-xlib), F12 via pynput.

Works in an X11 session, and for X11 (XWayland) windows under Wayland. Native Wayland windows
can't be listed or copied by any app without the desktop's screencast portal, so on Wayland run
the viewer under XWayland (e.g. ``QT_QPA_PLATFORM=xcb chiaki-ng``) or read the capture card
directly, which works everywhere.
"""

from __future__ import annotations

import logging
import os
import threading
from collections.abc import Callable

import cv2

log = logging.getLogger(__name__)

DEFAULT_WINDOW_TITLES = ("chiaki-ng", "Chiaki", "Projector", "OBS", "Steam Link")
CARD_BACKEND = cv2.CAP_V4L2
CARD_BACKEND_NAME = "V4L2"
KEY_STORE_NAME = "your system keyring (Secret Service)"

_lock = threading.RLock()
_display = None
_atoms: dict[str, int] = {}
_warned = False


def wayland_session() -> bool:
    return os.environ.get("XDG_SESSION_TYPE", "").lower() == "wayland" or bool(os.environ.get("WAYLAND_DISPLAY"))


def _d():
    """Shared X display (python-xlib is not thread-safe, so every call holds ``_lock``)."""
    global _display
    if _display is None:
        if not os.environ.get("DISPLAY"):
            raise RuntimeError("No X11 display (DISPLAY is not set)")
        from Xlib import display
        _display = display.Display()
    return _display


def _atom(name: str) -> int:
    if name not in _atoms:
        _atoms[name] = _d().intern_atom(name)
    return _atoms[name]


def _title(win) -> str:
    try:
        p = win.get_full_property(_atom("_NET_WM_NAME"), _atom("UTF8_STRING"))
        if p is not None and p.value:
            return p.value.decode("utf-8", "replace") if isinstance(p.value, bytes) else str(p.value)
        name = win.get_wm_name()
        return name.decode("latin-1") if isinstance(name, bytes) else (name or "")
    except Exception:
        return ""


def _hidden(win) -> bool:
    from Xlib import X
    try:
        if win.get_attributes().map_state != X.IsViewable:
            return True
        st = win.get_full_property(_atom("_NET_WM_STATE"), X.AnyPropertyType)
        return st is not None and _atom("_NET_WM_STATE_HIDDEN") in list(st.value)
    except Exception:
        return True


def list_windows() -> list[tuple[int, str]]:
    """(window id, title) of visible, non-minimised top-level windows."""
    from Xlib import X
    with _lock:
        try:
            d = _d()
            root = d.screen().root
            prop = root.get_full_property(_atom("_NET_CLIENT_LIST"), X.AnyPropertyType)
            if prop is not None:
                ids = list(prop.value)
            else:  # no EWMH window manager: walk the top two levels of the window tree
                ids = []
                for child in root.query_tree().children:
                    ids.append(child.id)
                    ids.extend(c.id for c in child.query_tree().children)
            out = []
            for wid in ids:
                win = d.create_resource_object("window", wid)
                title = _title(win)
                if title and not _hidden(win):
                    out.append((int(wid), title))
            return out
        except Exception as exc:
            global _warned
            if not _warned:  # the preview polls every 50 ms: say it once
                _warned = True
                log.warning("Could not list X11 windows: %s", exc)
            return []


def client_rect_on_screen(wid: int) -> tuple[int, int, int, int] | None:
    with _lock:
        try:
            d = _d()
            win = d.create_resource_object("window", wid)
            g = win.get_geometry()
            pos = d.screen().root.translate_coords(win, 0, 0)
            if g.width <= 0 or g.height <= 0:
                return None
            return int(pos.x), int(pos.y), int(g.width), int(g.height)
        except Exception:
            return None


def focus_window(wid: int) -> bool:
    """Ask the window manager to activate a window (_NET_ACTIVE_WINDOW), so it receives input."""
    try:
        from Xlib import X
        from Xlib.protocol import event
        with _lock:
            d = _d()
            root = d.screen().root
            win = d.create_resource_object("window", wid)
            ev = event.ClientMessage(window=win, client_type=_atom("_NET_ACTIVE_WINDOW"),
                                     data=(32, [1, X.CurrentTime, 0, 0, 0]))
            root.send_event(ev, event_mask=X.SubstructureRedirectMask | X.SubstructureNotifyMask)
            d.flush()
        return True
    except Exception:  # noqa: BLE001 - no window manager support: the user brings it forward
        return False


def window_process(wid: int) -> tuple[int, str]:
    """(process id, program name, lower case) of a window; (0, "") if it does not say."""
    from Xlib import X
    with _lock:
        try:
            p = _d().create_resource_object("window", wid).get_full_property(
                _atom("_NET_WM_PID"), X.AnyPropertyType)
            pid = int(p.value[0])
        except Exception:
            return 0, ""
    try:
        with open(f"/proc/{pid}/comm", encoding="utf-8", errors="replace") as f:
            return pid, f.read().strip().lower().removesuffix(".exe")
    except OSError:
        return pid, ""


def foreground_window() -> int | None:
    """The active window (None: the window manager does not say)."""
    from Xlib import X
    with _lock:
        try:
            p = _d().screen().root.get_full_property(_atom("_NET_ACTIVE_WINDOW"), X.AnyPropertyType)
            return int(p.value[0]) or None
        except Exception:
            return None


def client_crop(wid: int) -> tuple[float, float, float, float] | None:
    """X11 captures copy the client area already."""
    return None


def window_alive(wid: int) -> bool:
    with _lock:
        try:
            _d().create_resource_object("window", wid).get_geometry()
            return True
        except Exception:
            return False


def window_minimised(wid: int) -> bool:
    with _lock:
        try:
            return _hidden(_d().create_resource_object("window", wid))
        except Exception:
            return True


def open_stream(handle: int, max_width: int, crop_frac, resize_max_width, fps: float = 60):
    """No background window stream on Linux: frames are copied from the screen (mss)."""
    return None


class GlobalHotkey:
    """F12 anywhere in the X session (pynput's X11 listener only observes keys, they still reach
    the focused app). Not available on native Wayland - the in-app F12 shortcut still works."""

    def __init__(self, callback: Callable[[], None]) -> None:
        self._callback = callback
        self._listener = None
        self._down = False
        self.registered = False

    def start(self) -> bool:
        if not os.environ.get("DISPLAY"):
            return False
        try:
            from pynput import keyboard

            def on_press(key):
                if key == keyboard.Key.f12 and not self._down:
                    self._down = True
                    try:
                        self._callback()
                    except Exception:
                        log.exception("Hotkey callback failed")

            def on_release(key):
                if key == keyboard.Key.f12:
                    self._down = False

            self._listener = keyboard.Listener(on_press=on_press, on_release=on_release)
            self._listener.daemon = True
            self._listener.start()
            self._listener.wait()
            self.registered = self._listener.running
        except Exception as exc:
            log.warning("Global F12 hotkey unavailable: %s", exc)
            self.registered = False
        return self.registered

    def stop(self) -> None:
        if self._listener is not None:
            try:
                self._listener.stop()
            except Exception:
                pass  # it has stopped already, e.g. with the X session
