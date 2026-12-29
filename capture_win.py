"""Windows side of capture: window list (Win32), Windows Graphics Capture, global F12 hook."""

from __future__ import annotations

import ctypes
import logging
import threading
import time
from collections.abc import Callable
from ctypes import wintypes

import cv2
import numpy as np

from newest import Newest

log = logging.getLogger(__name__)

user32 = ctypes.WinDLL("user32", use_last_error=True)
kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)

# Per-monitor DPI awareness v2 so window rects are in physical pixels (matches mss).
try:
    user32.SetProcessDpiAwarenessContext(ctypes.c_void_p(-4))
except Exception:  # pragma: no cover - older Windows: positions are only wrong with scaled screens
    log.info("Screen scaling cannot be asked for", exc_info=True)

DEFAULT_WINDOW_TITLES = ("Elgato Studio", "4K Capture Utility", "PS Remote Play", "Asobi")
CARD_BACKEND = cv2.CAP_MSMF
CARD_BACKEND_NAME = "Media Foundation"
KEY_STORE_NAME = "Windows Credential Manager"


def list_windows() -> list[tuple[int, str]]:
    """(handle, title) of visible, non-minimised top-level windows."""
    out: list[tuple[int, str]] = []

    @ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)
    def _cb(hwnd, _lparam):
        if user32.IsWindowVisible(hwnd) and not user32.IsIconic(hwnd):
            n = user32.GetWindowTextLengthW(hwnd)
            if n:
                buf = ctypes.create_unicode_buffer(n + 1)
                user32.GetWindowTextW(hwnd, buf, n + 1)
                out.append((int(hwnd), buf.value))
        return True

    user32.EnumWindows(_cb, 0)
    return out


def client_rect_on_screen(hwnd: int) -> tuple[int, int, int, int] | None:
    """(left, top, width, height) of the window's client area in screen pixels."""
    rc = wintypes.RECT()
    if not user32.GetClientRect(hwnd, ctypes.byref(rc)):
        return None
    pt = wintypes.POINT(0, 0)
    if not user32.ClientToScreen(hwnd, ctypes.byref(pt)):
        return None
    w, h = rc.right - rc.left, rc.bottom - rc.top
    if w <= 0 or h <= 0:
        return None
    return pt.x, pt.y, w, h


def focus_window(hwnd: int) -> bool:
    """Bring a window to the front (restoring it if minimised) so it receives controller input.
    Windows allows this while Leonida itself is the foreground app, e.g. right after a button click."""
    if not user32.IsWindow(hwnd):
        return False
    if user32.IsIconic(hwnd):
        user32.ShowWindow(hwnd, 9)  # SW_RESTORE
    return bool(user32.SetForegroundWindow(hwnd))


def window_process(hwnd: int) -> tuple[int, str]:
    """(process id, program name without .exe, lower case) of a window; the name is "" if unknown."""
    pid = wintypes.DWORD()
    user32.GetWindowThreadProcessId(wintypes.HWND(hwnd), ctypes.byref(pid))
    handle = kernel32.OpenProcess(0x1000, False, pid.value)  # PROCESS_QUERY_LIMITED_INFORMATION
    if not handle:
        return pid.value, ""
    try:
        buf, size = ctypes.create_unicode_buffer(1024), wintypes.DWORD(1024)
        ok = kernel32.QueryFullProcessImageNameW(wintypes.HANDLE(handle), 0, buf, ctypes.byref(size))
        name = buf.value.rsplit("\\", 1)[-1].lower() if ok else ""
    finally:
        kernel32.CloseHandle(wintypes.HANDLE(handle))
    return pid.value, name.removesuffix(".exe")


def foreground_window() -> int | None:
    """The window that gets keyboard and controller input now (None: unknown)."""
    return user32.GetForegroundWindow() or None


def client_crop(hwnd: int) -> tuple[float, float, float, float] | None:
    """The client area as fractions of the captured window, which includes the title bar and border."""
    client = client_rect_on_screen(hwnd)
    rc = wintypes.RECT()
    if client is None or ctypes.windll.dwmapi.DwmGetWindowAttribute(  # 9: DWMWA_EXTENDED_FRAME_BOUNDS
            wintypes.HWND(hwnd), 9, ctypes.byref(rc), ctypes.sizeof(rc)) != 0:
        return None
    w, h = rc.right - rc.left, rc.bottom - rc.top
    if w <= 0 or h <= 0:
        return None
    left, top, cw, ch = client
    x0, y0 = max(0.0, (left - rc.left) / w), max(0.0, (top - rc.top) / h)
    return x0, y0, min(1.0, (left - rc.left + cw) / w), min(1.0, (top - rc.top + ch) / h)


def window_alive(hwnd: int) -> bool:
    return bool(user32.IsWindow(hwnd))


def window_minimised(hwnd: int) -> bool:
    return bool(user32.IsIconic(hwnd))


# ------------------------------------------------------- Windows Graphics Capture
try:
    from windows_capture import WindowsCapture as _WGC
except Exception:  # pragma: no cover
    _WGC = None


class WgcStream:
    """Windows Graphics Capture of one window: works while the window is covered by
    other windows (not while minimised). Frames arrive on a native thread; we keep
    only the latest, already resized."""

    name = "Windows Graphics Capture"

    def __init__(self, hwnd: int, max_width: int, crop_frac, resize_max_width, fps: float = 60) -> None:
        self.newest = Newest(fps)
        self.frame_t = 0.0  # when the picture that ``latest`` gave out last arrived
        self.closed = False
        self.crop = None  # applied at full resolution, before resizing
        self.auto_crop = False  # the video area was looked for, and has to be again when the window changes
        self.resized = 0  # how often the window has got another size
        self._size: tuple[int, int] | None = None
        self._failed = False
        cap = _WGC(cursor_capture=False, draw_border=False, window_hwnd=hwnd,
                   # 2 ms less: at exactly the picture's own rhythm every other one would come too early
                   minimum_update_interval=max(1, int(1000 / fps) - 2))

        @cap.event
        def on_frame_arrived(frame, control):  # buffer is only valid inside this callback
            arrived = time.monotonic()
            if not self.newest.due(arrived):
                return
            try:
                picture = frame.frame_buffer
                resized = self._size not in (None, picture.shape[:2])
                self._size = picture.shape[:2]
                self.resized += resized
                again = resized and self.auto_crop
                bgr = cv2.cvtColor(crop_frac(picture, None if again else self.crop), cv2.COLOR_BGRA2BGR)
                self.newest.put(resize_max_width(bgr, max_width), arrived)
                if again:
                    self.crop = None
            except Exception:  # e.g. a window that is one pixel high for a moment: the next picture is better
                if not self._failed:
                    self._failed = True
                    log.warning("A picture of the window could not be used", exc_info=True)

        @cap.event
        def on_closed():
            self.closed = True

        self._control = cap.start_free_threaded()

    def latest(self) -> np.ndarray | None:
        frame, self.frame_t = self.newest.get()
        return frame

    def stop(self) -> None:
        try:
            self._control.stop()
        except Exception:
            pass  # it has stopped already, e.g. because the window was closed


def open_stream(hwnd: int, max_width: int, crop_frac, resize_max_width, fps: float = 60):
    """A background capture stream for the window, or None to fall back to screen copies."""
    if _WGC is None:
        return None
    return WgcStream(hwnd, max_width, crop_frac, resize_max_width, fps)


# ---------------------------------------------------------------------- hotkey
VK_F12 = 0x7B
WH_KEYBOARD_LL = 13
WM_KEYDOWN = 0x0100
WM_SYSKEYDOWN = 0x0104
WM_QUIT = 0x0012
LRESULT = ctypes.c_ssize_t


class KBDLLHOOKSTRUCT(ctypes.Structure):
    _fields_ = [("vkCode", wintypes.DWORD), ("scanCode", wintypes.DWORD), ("flags", wintypes.DWORD),
                ("time", wintypes.DWORD), ("dwExtraInfo", ctypes.c_size_t)]


_HOOKPROC = ctypes.WINFUNCTYPE(LRESULT, ctypes.c_int, wintypes.WPARAM, wintypes.LPARAM)
user32.SetWindowsHookExW.argtypes = (ctypes.c_int, _HOOKPROC, wintypes.HINSTANCE, wintypes.DWORD)
user32.SetWindowsHookExW.restype = wintypes.HHOOK
user32.CallNextHookEx.argtypes = (wintypes.HHOOK, ctypes.c_int, wintypes.WPARAM, wintypes.LPARAM)
user32.CallNextHookEx.restype = LRESULT
user32.UnhookWindowsHookEx.argtypes = (wintypes.HHOOK,)
kernel32.GetModuleHandleW.restype = wintypes.HMODULE


class GlobalHotkey:
    """System-wide key watcher via a low-level keyboard hook.

    RegisterHotKey cannot be used: Windows reserves F12 for the debugger. The hook
    only observes the key (the event is passed on) and works while the capture or
    game window has focus.
    """

    def __init__(self, callback: Callable[[], None], vk: int = VK_F12) -> None:
        self._callback = callback
        self._vk = vk
        self._thread_id = 0
        self._ready = threading.Event()
        self._down = False
        self.registered = False
        self._proc = _HOOKPROC(self._hook)  # keep a reference: GC would crash the hook
        self._thread = threading.Thread(target=self._run, name="GlobalHotkey", daemon=True)

    def start(self) -> bool:
        self._thread.start()
        self._ready.wait(2.0)
        return self.registered

    def _hook(self, n_code: int, w_param: int, l_param: int) -> int:
        if n_code == 0:
            kb = ctypes.cast(l_param, ctypes.POINTER(KBDLLHOOKSTRUCT)).contents
            if kb.vkCode == self._vk:
                if w_param in (WM_KEYDOWN, WM_SYSKEYDOWN):
                    if not self._down:  # ignore auto-repeat
                        self._down = True
                        try:
                            self._callback()
                        except Exception:
                            log.exception("Hotkey callback failed")
                else:
                    self._down = False
        return user32.CallNextHookEx(None, n_code, w_param, l_param)

    def _run(self) -> None:
        self._thread_id = kernel32.GetCurrentThreadId()
        hook = user32.SetWindowsHookExW(WH_KEYBOARD_LL, self._proc, kernel32.GetModuleHandleW(None), 0)
        self.registered = bool(hook)
        if not self.registered:
            log.error("SetWindowsHookExW failed (WinError %d)", ctypes.get_last_error())
        self._ready.set()
        if not self.registered:
            return
        msg = wintypes.MSG()
        try:
            while user32.GetMessageW(ctypes.byref(msg), None, 0, 0) > 0:
                pass  # the hook runs inside GetMessageW
        finally:
            user32.UnhookWindowsHookEx(hook)

    def stop(self) -> None:
        if self._thread_id:
            user32.PostThreadMessageW(self._thread_id, WM_QUIT, 0, 0)
