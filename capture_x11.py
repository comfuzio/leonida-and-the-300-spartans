"""Linux side of capture: window list and geometry via X11 (python-xlib), F12 via pynput.

Works in an X11 session, and for X11 (XWayland) windows under Wayland. The picture is read from the
window itself, so other windows may cover it. Native Wayland windows
can't be listed or copied by any app without the desktop's screencast portal, so on Wayland run
the viewer under XWayland (e.g. ``QT_QPA_PLATFORM=xcb chiaki-ng``) or read the capture card
directly, which works everywhere.
"""

from __future__ import annotations

import logging
import os
import threading
import time
from collections.abc import Callable

import cv2
import numpy as np

from newest import Newest

log = logging.getLogger(__name__)

DEFAULT_WINDOW_TITLES = ("chiaki-ng", "Chiaki", "Asobi", "Projector", "OBS", "Steam Link")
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


def _window_reader(wid: int):
    """mss's copy through shared memory, turned from the screen to one window, with a connection of its own.

    On a Wayland desktop the X screen is black where the windows are; only the windows have their pictures.
    """
    from mss.linux.xshmgetimage import MSSImplXShmGetImage
    with _lock:
        win = _d().create_resource_object("window", wid)
        depth, visual = win.get_geometry().depth, win.get_attributes().visual
    reader = MSSImplXShmGetImage()
    reader.drawable = type(reader.drawable)(wid)
    reader.drawable_depth, reader.drawable_visual_id = depth, type(reader.drawable_visual_id)(visual)
    return reader


def _keep_picture(wid: int, on: bool) -> bool:
    """Without a compositor the X server forgets what is covered. Ask it to keep this window's picture."""
    if wayland_session():
        return False  # the desktop does it already
    try:
        with _lock:
            d = _d()
            if on and d.get_selection_owner(_atom(f"_NET_WM_CM_S{d.get_default_screen()}")):
                return False  # so does a compositor
            from Xlib import error
            from Xlib.ext import composite
            win = d.create_resource_object("window", wid)
            refused = error.CatchError()  # e.g. the window is closed: nothing to put back
            (win.composite_redirect_window if on else win.composite_unredirect_window)(
                composite.RedirectAutomatic, onerror=refused)
            d.sync()
        return refused.get_error() is None
    except Exception as exc:  # noqa: BLE001 - only covered windows need it
        log.debug("The X server does not keep the picture of a covered window: %s", exc)
        return False


class WindowStream:
    """Pictures of one X11 window, read by a thread of its own, also while other windows cover it."""

    name = "X11 window"

    def __init__(self, wid: int, max_width: int, crop_frac, resize_max_width, fps: float = 60) -> None:
        self.newest = Newest(fps)
        self.frame_t = 0.0  # when the picture that ``latest`` gave out last was taken
        self.closed = False
        self.crop = None  # applied at full resolution, before resizing
        self.auto_crop = False  # the video area was looked for, and has to be again when the window changes
        self.resized = 0  # how often the window has got another size
        self._wid, self._max_width = wid, max_width
        self._crop_frac, self._resize = crop_frac, resize_max_width
        self._size: tuple[int, int] | None = None
        self._end = threading.Event()
        self._reader = _window_reader(wid)
        self._kept = _keep_picture(wid, True)
        try:
            self._read()  # raises when this window cannot be read: then the screen is copied
        except Exception:
            self._clean_up()
            raise
        self._thread = threading.Thread(target=self._run, name="x11-window", daemon=True)
        self._thread.start()

    def _read(self) -> None:
        rect = client_rect_on_screen(self._wid)
        if rect is None:
            raise RuntimeError("the window has no size")
        width, height = rect[2:]
        taken = time.monotonic()
        data = self._reader.grab({"left": 0, "top": 0, "width": width, "height": height})
        picture = np.frombuffer(data, dtype=np.uint8).reshape(height, width, 4)
        resized = self._size not in (None, (height, width))
        self._size = height, width
        self.resized += resized
        again = resized and self.auto_crop
        bgr = cv2.cvtColor(np.ascontiguousarray(self._crop_frac(picture, None if again else self.crop)),
                           cv2.COLOR_BGRA2BGR)
        self.newest.put(self._resize(bgr, self._max_width), taken)
        if again:
            self.crop = None

    def _run(self) -> None:
        failed = False
        due = time.monotonic()
        while not self._end.wait(max(0.0, due - time.monotonic())):
            due = max(due + 1.0 / self.newest.fps, time.monotonic())
            try:
                self._read()
                failed = False
            except Exception as exc:  # e.g. minimised, or it got another size just now
                if not window_alive(self._wid):
                    self.closed = True
                    self.newest.wake()
                    break
                if not failed and not window_minimised(self._wid):
                    log.warning("A picture of the window could not be read: %s", exc)
                failed = True
                due = time.monotonic() + 0.1
        self._clean_up()

    def _clean_up(self) -> None:
        if self._kept:
            _keep_picture(self._wid, False)
        self._reader.close()

    def latest(self) -> np.ndarray | None:
        frame, self.frame_t = self.newest.get()
        return frame

    def stop(self) -> None:
        self._end.set()
        self._thread.join(2)


def open_stream(handle: int, max_width: int, crop_frac, resize_max_width, fps: float = 60):
    """Reads the window itself. Raises when that does not work: then the screen is copied."""
    return WindowStream(handle, max_width, crop_frac, resize_max_width, fps)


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
