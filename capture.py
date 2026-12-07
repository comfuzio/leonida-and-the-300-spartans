"""Window capture from the Windows desktop framebuffer + a global F12 hotkey.

We never open the Elgato UVC device ourselves: Elgato Studio / 4K Capture Utility
(or the PS Remote Play window) already renders the feed, and we just copy that
window's client area with ``mss`` at a capped rate.
"""

from __future__ import annotations

import ctypes
import logging
import threading
from collections.abc import Callable, Iterable
from ctypes import wintypes
from dataclasses import dataclass

import cv2
import mss
import numpy as np

log = logging.getLogger(__name__)

user32 = ctypes.WinDLL("user32", use_last_error=True)
kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)

# Per-monitor DPI awareness v2 so window rects are in physical pixels (matches mss).
try:
    user32.SetProcessDpiAwarenessContext(ctypes.c_void_p(-4))
except Exception:  # pragma: no cover
    pass

DEFAULT_WINDOW_TITLES = ("Elgato Studio", "4K Capture Utility", "PS Remote Play", "Asobi")
MAX_WIDTH = 1024


# --------------------------------------------------------------------- windows
@dataclass(frozen=True)
class WindowInfo:
    hwnd: int
    title: str


def list_windows() -> list[WindowInfo]:
    out: list[WindowInfo] = []

    @ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)
    def _cb(hwnd, _lparam):
        if user32.IsWindowVisible(hwnd) and not user32.IsIconic(hwnd):
            n = user32.GetWindowTextLengthW(hwnd)
            if n:
                buf = ctypes.create_unicode_buffer(n + 1)
                user32.GetWindowTextW(hwnd, buf, n + 1)
                out.append(WindowInfo(int(hwnd), buf.value))
        return True

    user32.EnumWindows(_cb, 0)
    return out


def find_window(title_substrings: Iterable[str]) -> WindowInfo | None:
    """First visible window whose title contains one of the substrings (in priority order)."""
    wins = list_windows()
    for sub in title_substrings:
        sub_l = sub.strip().lower()
        if not sub_l:
            continue
        for w in wins:
            if sub_l in w.title.lower():
                return w
    return None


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


# --------------------------------------------------------------------- capture
def resize_max_width(frame: np.ndarray, max_width: int = MAX_WIDTH) -> np.ndarray:
    h, w = frame.shape[:2]
    if w <= max_width:
        return frame
    scale = max_width / w
    return cv2.resize(frame, (max_width, round(h * scale)), interpolation=cv2.INTER_AREA)


Rect = tuple[float, float, float, float]  # x0, y0, x1, y1 as fractions of the window


def detect_video_rect(frame_bgr: np.ndarray, aspect: float = 16 / 9) -> Rect | None:
    """Find the game video inside a viewer window (e.g. Elgato Studio's preview pane).

    Viewer chrome is a flat colour: columns that mostly differ from it bound the video
    horizontally; the vertical position is the best-scoring ``aspect`` box, so a dark
    band at the top/bottom of the game image does not shrink it.
    """
    g = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY).astype(np.int16)
    h, w = g.shape
    edge = max(2, w // 100)
    bg = int(np.median(np.concatenate([g[:, :edge].ravel(), g[:, -edge:].ravel()])))
    diff = np.abs(g - bg) > 12
    cols = np.nonzero(diff.mean(0) > 0.35)[0]
    if cols.size == 0:
        return None
    x0, x1 = int(cols[0]), int(cols[-1]) + 1
    vw = x1 - x0
    if vw >= 0.94 * w:
        # Video fills the window (viewer in fullscreen). Dark game edges can fool the
        # border test, so take the whole window, letterboxed to the aspect if needed.
        vh = min(h, round(w / aspect))
        top = (h - vh) // 2
        return 0.0, top / h, 1.0, (top + vh) / h
    vh = min(h, round(vw / aspect))
    if vw < 0.4 * w:
        return None
    row_score = diff[:, x0:x1].mean(1)
    csum = np.concatenate([[0.0], np.cumsum(row_score)])
    window = csum[vh:] - csum[: h - vh + 1]
    y0 = int(np.argmax(window))
    return x0 / w, y0 / h, x1 / w, (y0 + vh) / h


def crop_frac(frame: np.ndarray, rect: Rect | None) -> np.ndarray:
    if rect is None:
        return frame
    h, w = frame.shape[:2]
    x0, y0, x1, y1 = rect
    return frame[int(y0 * h): int(y1 * h), int(x0 * w): int(x1 * w)]


def encode_jpeg(frame_bgr: np.ndarray, quality: int = 75) -> bytes:
    ok, buf = cv2.imencode(".jpg", frame_bgr, [cv2.IMWRITE_JPEG_QUALITY, int(quality)])
    if not ok:
        raise RuntimeError("JPEG encoding failed")
    return buf.tobytes()


try:
    from windows_capture import WindowsCapture as _WGC
except Exception:  # pragma: no cover
    _WGC = None


class _WgcStream:
    """Windows Graphics Capture of one window: works while the window is covered by
    other windows (not while minimised). Frames arrive on a native thread; we keep
    only the latest, already resized."""

    def __init__(self, hwnd: int, max_width: int, fps: int = 30) -> None:
        self._lock = threading.Lock()
        self._latest: np.ndarray | None = None
        self.closed = False
        self.crop: Rect | None = None  # applied at full resolution, before resizing
        cap = _WGC(cursor_capture=False, draw_border=False, window_hwnd=hwnd,
                   minimum_update_interval=max(1, 1000 // fps))

        @cap.event
        def on_frame_arrived(frame, control):  # buffer is only valid inside this callback
            bgr = cv2.cvtColor(crop_frac(frame.frame_buffer, self.crop), cv2.COLOR_BGRA2BGR)
            bgr = resize_max_width(bgr, max_width)
            with self._lock:
                self._latest = bgr

        @cap.event
        def on_closed():
            self.closed = True

        self._control = cap.start_free_threaded()

    def latest(self) -> np.ndarray | None:
        with self._lock:
            return self._latest

    def stop(self) -> None:
        try:
            self._control.stop()
        except Exception:
            pass


class WindowCapture:
    """Grabs a target window's pixels without touching the capture device.

    Prefers Windows Graphics Capture (window may be behind other windows); falls back
    to copying the visible screen area with mss (window must be uncovered).
    """

    def __init__(self, title_substrings: Iterable[str], max_width: int = MAX_WIDTH,
                 crop: Rect | None = None, auto_crop: bool = True) -> None:
        """``crop``: fixed video area (fractions of the window). With ``auto_crop`` and no
        fixed crop, the video area is detected from the first frame."""
        self.title_substrings = tuple(title_substrings)
        self.max_width = max_width
        self.window: WindowInfo | None = None
        self.backend = "none"
        self.fixed_crop = crop
        self.auto_crop = auto_crop and crop is None
        self.crop: Rect | None = crop
        self.crop_detected = crop is not None
        self._detect_failures = 0
        self._wgc: _WgcStream | None = None
        self._sct = None

    @property
    def source_name(self) -> str:
        return self.window.title if self.window else ", ".join(self.title_substrings)

    def _open(self) -> bool:
        self.close()
        self.window = find_window(self.title_substrings)
        if self.window is None:
            return False
        if _WGC is not None:
            try:
                self._wgc = _WgcStream(self.window.hwnd, self.max_width)
                self.crop = self.fixed_crop  # re-detect after the window changed
                self.crop_detected = self.fixed_crop is not None
                self._detect_failures = 0
                self._wgc.crop = self.crop
                self.backend = "Windows Graphics Capture"
            except Exception as exc:
                log.warning("Windows Graphics Capture failed (%s); using screen copy", exc)
        if self._wgc is None:
            self._sct = mss.MSS()
            self.backend = "screen copy (keep the window uncovered)"
        log.info("Capturing window %r via %s", self.window.title, self.backend)
        return True

    def grab(self) -> np.ndarray | None:
        """Latest BGR frame resized to ``max_width``; None if the window is gone/minimised."""
        if (self.window is None or not user32.IsWindow(self.window.hwnd)
                or (self._wgc is not None and self._wgc.closed)):
            if not self._open():
                return None
        if user32.IsIconic(self.window.hwnd):
            return None
        if self._wgc is not None:
            frame = self._wgc.latest()
            if frame is not None and self.auto_crop and self._wgc.crop is None:
                self._apply_detected(frame)
                # Later frames arrive cropped at full resolution; this one is cropped post-resize.
                frame = resize_max_width(np.ascontiguousarray(crop_frac(frame, self.crop)), self.max_width)
            return frame
        rect = client_rect_on_screen(self.window.hwnd)
        if rect is None:
            return None
        left, top, width, height = rect
        shot = self._sct.grab({"left": left, "top": top, "width": width, "height": height})
        frame = np.asarray(shot, dtype=np.uint8)[:, :, :3]  # BGRA -> BGR (view)
        if self.auto_crop and self.crop is None:
            self._apply_detected(frame)
        return resize_max_width(np.ascontiguousarray(crop_frac(frame, self.crop)), self.max_width)

    DETECT_ATTEMPTS = 60  # ~2-3 s of frames before settling for the full window

    def _apply_detected(self, frame: np.ndarray) -> None:
        # A blank/black frame (viewer still starting, loading screen) can't be measured: retry.
        rect = detect_video_rect(frame) if float(frame.mean()) > 6.0 else None
        if rect is None:
            self._detect_failures += 1
            if self._detect_failures < self.DETECT_ATTEMPTS:
                return
        self.crop = rect or (0.0, 0.0, 1.0, 1.0)
        self.crop_detected = rect is not None
        if self._wgc is not None:
            self._wgc.crop = self.crop
        log.info("Video area %s: %s", "detected" if rect else "not found, using full window",
                 ", ".join(f"{v:.3f}" for v in self.crop))

    def close(self) -> None:
        if self._wgc is not None:
            self._wgc.stop()
            self._wgc = None
        if self._sct is not None:
            try:
                self._sct.close()
            except Exception:
                pass
            self._sct = None


# ------------------------------------------------------------- capture card
def list_capture_devices() -> list[str]:
    """Names of video capture devices (Media Foundation). Does not open any device."""
    try:
        from cv2_enumerate_cameras import enumerate_cameras

        return [c.name for c in enumerate_cameras(cv2.CAP_MSMF)]
    except Exception as exc:  # pragma: no cover
        log.warning("Could not list capture devices: %s", exc)
        return []


class CardCapture:
    """Reads the capture card directly (no Elgato Studio / viewer needed - and nothing
    can pop up over the picture). Only one program can use the card at a time, so the
    viewer app must be closed. Opened at 1080p, which is plenty for vision and light
    on USB bandwidth."""

    def __init__(self, device_name: str, max_width: int = MAX_WIDTH, width: int = 1920,
                 height: int = 1080, fps: int = 60) -> None:
        self.device_name = device_name
        self.max_width = max_width
        self.size = (width, height, fps)
        self.backend = "capture card (Media Foundation)"
        self.crop: Rect | None = (0.0, 0.0, 1.0, 1.0)  # the card delivers only the game picture
        self.crop_detected = True
        self.error: str | None = None
        self._lock = threading.Lock()
        self._latest: np.ndarray | None = None
        self._stop = threading.Event()
        self._cap = None
        self._thread: threading.Thread | None = None

    @property
    def source_name(self) -> str:
        return self.device_name

    def _open(self) -> bool:
        from cv2_enumerate_cameras import enumerate_cameras

        dev = next((c for c in enumerate_cameras(cv2.CAP_MSMF) if c.name == self.device_name), None)
        if dev is None:
            self.error = f"Capture device '{self.device_name}' not found"
            return False
        w, h, fps = self.size
        for _ in range(5):  # the previous user (preview) may still be releasing it
            cap = cv2.VideoCapture(dev.index, dev.backend,
                                   [cv2.CAP_PROP_FRAME_WIDTH, w, cv2.CAP_PROP_FRAME_HEIGHT, h, cv2.CAP_PROP_FPS, fps])
            if cap.isOpened():
                ok, _ = cap.read()
                if ok:
                    self._cap = cap
                    self.error = None
                    return True
            cap.release()
            self._stop.wait(0.4)
        self.error = (f"Could not open '{self.device_name}'. Close Elgato Studio (or any app using the card) "
                      "- only one program can read it at a time.")
        return False

    def _reader(self) -> None:
        while not self._stop.is_set():
            ok, frame = self._cap.read()
            if not ok:
                self.error = "Capture card stopped delivering frames (unplugged or taken by another app?)"
                self._stop.wait(0.5)
                continue
            small = resize_max_width(frame, self.max_width)
            with self._lock:
                self._latest = small

    def grab(self) -> np.ndarray | None:
        if self._thread is None:
            if not self._open():
                return None
            self._thread = threading.Thread(target=self._reader, name="CardCapture", daemon=True)
            self._thread.start()
        with self._lock:
            return self._latest

    def close(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None
        if self._cap is not None:
            self._cap.release()
            self._cap = None


CARD_PREFIX = "card:"


def make_capture(source: str, window_titles: Iterable[str], crop: Rect | None = None):
    """source = 'window' (viewer / game window) or 'card:<device name>'."""
    if source.startswith(CARD_PREFIX):
        return CardCapture(source[len(CARD_PREFIX):])
    return WindowCapture(window_titles, crop=crop)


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
